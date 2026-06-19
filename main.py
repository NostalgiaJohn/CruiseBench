from argparse import ArgumentParser, Namespace
from pathlib import Path

import accelerate
import numpy as np
import torch
from tqdm import tqdm

from data_load import Data_Loader
from models import GRU, LSTM, TCN, TSMixer, MODEL_CHOICES, PARAM_INIT_CHOICES
from tracker import MyCustomTracker


DATASET_LIST = [
    "N-CMAPSS_DS01-005",
    "N-CMAPSS_DS02-006",
    "N-CMAPSS_DS03-012",
    "N-CMAPSS_DS04",
    "N-CMAPSS_DS05",
    "N-CMAPSS_DS06",
    "N-CMAPSS_DS07",
    "N-CMAPSS_DS08a-009",
    "N-CMAPSS_DS08c-008",
]


def build_model(args: Namespace) -> torch.nn.Module:
    """Create one of the paper-facing CruiseBench baseline models."""

    factories = {
        "LSTM": lambda: LSTM(
            args.all_channels,
            args.rnn_hidden_dim,
            args.rnn_layers,
            args.pred_len,
            args.rnn_dropout,
        ),
        "GRU": lambda: GRU(
            args.all_channels,
            args.rnn_hidden_dim,
            args.rnn_layers,
            args.pred_len,
            args.rnn_dropout,
        ),
        "TCN": lambda: TCN(
            args.all_channels,
            args.tcn_hidden_dim,
            args.tcn_layers,
            args.tcn_kernel_size,
            args.pred_len,
            args.tcn_dropout,
        ),
        "TSMixer": lambda: TSMixer(
            args.all_channels,
            args.tsmixer_layers,
            args.tsmixer_embed_dim,
            args.window_size,
            args.pred_len,
            args.tsmixer_dropout,
        ),
    }
    model = factories[args.model_name]()
    if args.param_init_method != "default":
        if not hasattr(model, "initialize_parameters"):
            raise ValueError(f"{args.model_name} does not expose initialize_parameters().")
        model.initialize_parameters(args.param_init_method)
    return model


def build_optimizer(args: Namespace) -> torch.optim.Optimizer:
    if args.optimizer_name == "Adam":
        # The paper baseline uses Adam with effective weight decay 0.
        return torch.optim.Adam(args.model.parameters(), lr=args.learning_rate)
    if args.optimizer_name == "AdamW":
        return torch.optim.AdamW(
            args.model.parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )
    raise ValueError(f"Unsupported optimizer: {args.optimizer_name}")


def build_scheduler(args: Namespace):
    if args.scheduler_name == "None":
        return torch.optim.lr_scheduler.LambdaLR(args.optimizer, lr_lambda=lambda _: 1.0)
    if args.scheduler_name == "CosineAnnealing":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            args.optimizer,
            T_max=args.num_epochs,
            eta_min=args.min_lr,
        )
    if args.scheduler_name == "CosineAnnealingWarmup":
        warmup = torch.optim.lr_scheduler.LinearLR(
            args.optimizer,
            start_factor=0.01,
            end_factor=1.0,
            total_iters=args.warmup_epochs,
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            args.optimizer,
            T_max=max(1, args.num_epochs - args.warmup_epochs),
            eta_min=args.min_lr,
        )
        return torch.optim.lr_scheduler.SequentialLR(
            args.optimizer,
            schedulers=[warmup, cosine],
            milestones=[args.warmup_epochs],
        )
    raise ValueError(f"Unsupported scheduler: {args.scheduler_name}")


def saxena_asymmetric_score(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Return the C-MAPSS asymmetric RUL score from Saxena et al. (2008)."""

    delta = targets - predictions
    alpha = torch.where(delta > 0, torch.full_like(delta, 1.0 / 13.0), torch.full_like(delta, 1.0 / 10.0))
    return torch.sum(torch.exp(alpha * torch.abs(delta)) - 1.0)


class Processor:
    """Owns one dataset/model training run using Accelerate."""

    def __init__(self, args: Namespace) -> None:
        self.args = args
        self.accelerator = args.accelerator
        self.tracker = args.tracker
        self.criterion = args.criterion
        self.dataset_name = args.dataset_name

        data = Data_Loader(
            data_path=args.data_path,
            window_size=args.window_size,
            stride=args.stride,
            max_rul=args.max_rul,
            cruise_mask_path=args.cruise_mask_path,
            num_workers=args.num_workers,
        )

        self.model, self.optimizer, self.train_dataloader, self.test_dataloader, self.scheduler = (
            self.accelerator.prepare(
                args.model,
                args.optimizer,
                data.getTrainDataloader(
                    batch_size=args.train_batch_size,
                    shuffled=True,
                    memory_pinned=True,
                ),
                data.getTestDataloader(
                    batch_size=args.test_batch_size,
                    shuffled=False,
                    memory_pinned=True,
                ),
                args.scheduler,
            )
        )

    def train(self) -> None:
        epoch_bar = tqdm(
            range(self.args.num_epochs),
            desc="Epochs",
            disable=not self.accelerator.is_main_process,
            ncols=90,
        )
        for epoch in epoch_bar:
            self.model.train()
            total_loss = 0.0

            batch_bar = tqdm(
                self.train_dataloader,
                desc="  Training",
                disable=not self.accelerator.is_main_process,
                ncols=90,
                leave=False,
            )
            for samples, labels in batch_bar:
                outputs = self.model(samples)
                loss = self.criterion(outputs, labels)
                total_loss += loss.detach().float()

                self.accelerator.backward(loss)
                self.optimizer.step()
                self.optimizer.zero_grad()

                if self.accelerator.is_main_process:
                    batch_bar.set_postfix(loss=f"{loss.item():.4f}")

            self.scheduler.step()
            avg_train_loss = total_loss / len(self.train_dataloader)
            self.tracker.log({f"{self.dataset_name}_train_loss": avg_train_loss.item()}, step=epoch + 1)
            if self.accelerator.is_main_process:
                epoch_bar.set_postfix(avg_train_loss=f"{avg_train_loss:.4f}")

            self.evaluate(epoch)

    def evaluate(self, epoch: int) -> None:
        self.model.eval()
        total_squared_error = 0.0
        total_saxena_score = 0.0
        total_numel = 0

        eval_bar = tqdm(
            self.test_dataloader,
            desc="  Evaluating",
            leave=False,
            disable=not self.accelerator.is_main_process,
            ncols=90,
        )
        with torch.no_grad():
            for samples, labels in eval_bar:
                outputs = self.model(samples)
                outputs, labels = self.accelerator.gather_for_metrics((outputs, labels))

                mse = self.criterion(outputs, labels)
                batch_saxena_score = saxena_asymmetric_score(outputs, labels)
                numel = labels.numel()
                total_squared_error += mse.detach().float().item() * numel
                total_saxena_score += batch_saxena_score.detach().float().item()
                total_numel += numel

                if self.accelerator.is_main_process:
                    eval_bar.set_postfix(rmse=f"{np.sqrt(mse.item()):.4f}")

        rmse = float(np.sqrt(total_squared_error / total_numel))
        saxena_score = float(total_saxena_score)
        self.tracker.log(
            {
                f"{self.dataset_name}_test_rmse": rmse,
                f"{self.dataset_name}_test_saxena_score": saxena_score,
            },
            step=epoch + 1,
        )
        if self.accelerator.is_main_process:
            tqdm.write(f"Epoch {epoch + 1} | Test RMSE: {rmse:.4f} | Saxena score: {saxena_score:.4f}")


def main(args: Namespace) -> None:
    ddp_kwargs = accelerate.utils.DistributedDataParallelKwargs(find_unused_parameters=False)
    args.tracker = MyCustomTracker(run_name=args.run_name, logging_dir=args.logging_dir)
    args.accelerator = accelerate.Accelerator(log_with=args.tracker, kwargs_handlers=[ddp_kwargs])

    if args.seed == -1 and args.accelerator.is_main_process:
        args.seed = int(np.random.randint(0, 10000))
        print(f"No seed provided (-1). Using seed={args.seed}")

    seed_box = [args.seed]
    accelerate.utils.broadcast_object_list(seed_box, from_process=0)
    args.seed = seed_box[0]
    accelerate.utils.set_seed(args.seed)

    args.dataset_name = DATASET_LIST[args.dataset_choice]
    args.data_path = Path(args.data_folder) / f"{args.dataset_name}.h5"
    if not args.data_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {args.data_path}")
    args.cruise_mask_path = Path(args.cruise_mask_path) if args.cruise_mask_path else None

    args.model = build_model(args)
    args.optimizer = build_optimizer(args)
    args.scheduler = build_scheduler(args)
    args.criterion = torch.nn.MSELoss()

    args.tracker.log({"Model Architecture": args.model}, step=0)
    args.tracker.log({"Arguments": args}, step=0)

    processor = Processor(args)
    processor.train()

    args.accelerator.wait_for_everyone()
    args.accelerator.free_memory()
    args.accelerator.end_training()
    if args.accelerator.is_main_process:
        args.tracker.close()
        print("Training complete. TensorBoard logs saved to:", args.tracker.logging_dir)


def parse_args() -> Namespace:
    parser = ArgumentParser(
        description="Train CruiseBench-eta5-W256-S10 baselines on CPM-N-CMAPSS with Accelerate."
    )

    parser.add_argument("--data_folder", type=str, required=True, help="Directory containing official N-CMAPSS HDF5 files.")
    parser.add_argument("--dataset_choice", type=int, required=True, choices=range(len(DATASET_LIST)))
    parser.add_argument("--cruise_mask_path", type=str, default=None, help="Exported CPM-N-CMAPSS HDF5 mask.")
    parser.add_argument("--window_size", type=int, default=256)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--max_rul", type=int, required=True, help="Dataset-wise RUL cap for the selected eta setting.")

    parser.add_argument("--model_name", type=str, default="LSTM", choices=MODEL_CHOICES)
    parser.add_argument("--all_channels", type=int, default=18, help="Main benchmark setting uses W + X_s only.")
    parser.add_argument("--pred_len", type=int, default=1)
    parser.add_argument("--param_init_method", type=str, default="default", choices=PARAM_INIT_CHOICES)

    parser.add_argument("--rnn_hidden_dim", type=int, default=32)
    parser.add_argument("--rnn_layers", type=int, default=2)
    parser.add_argument("--rnn_dropout", type=float, default=0.1)
    parser.add_argument("--tcn_hidden_dim", type=int, default=32)
    parser.add_argument("--tcn_layers", type=int, default=2)
    parser.add_argument("--tcn_kernel_size", type=int, default=3)
    parser.add_argument("--tcn_dropout", type=float, default=0.1)
    parser.add_argument("--tsmixer_layers", type=int, default=2)
    parser.add_argument("--tsmixer_embed_dim", type=int, default=36)
    parser.add_argument("--tsmixer_dropout", type=float, default=0.1)

    parser.add_argument("--num_epochs", type=int, default=50)
    parser.add_argument("--train_batch_size", type=int, default=512)
    parser.add_argument("--test_batch_size", type=int, default=512)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=-1, help="Random seed. Use -1 to sample a random seed at runtime.")

    parser.add_argument("--optimizer_name", type=str, default="Adam", choices=["Adam", "AdamW"])
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Used only when --optimizer_name AdamW.")
    parser.add_argument(
        "--scheduler_name",
        type=str,
        default="None",
        choices=["CosineAnnealingWarmup", "CosineAnnealing", "None"],
    )
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--min_lr", type=float, default=1e-5)

    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--run_name", type=str, required=True)
    parser.add_argument("--logging_dir", type=str, default="./logs")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
