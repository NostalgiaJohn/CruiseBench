from __future__ import annotations

from argparse import ArgumentParser, Namespace
import csv
import json
from pathlib import Path
import random

import numpy as np
import torch
from tqdm import tqdm

from data_load import DEFAULT_CRUISE_MASK_PATH, Data_Loader
from models import GRU, LSTM, TCN, TSMixer, MODEL_CHOICES, PARAM_INIT_CHOICES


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


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false.")
    return device


def serializable_args(args: Namespace) -> dict:
    result = {}
    for key, value in vars(args).items():
        if isinstance(value, Path):
            result[key] = str(value)
        elif isinstance(value, torch.device):
            result[key] = str(value)
        elif isinstance(value, (str, int, float, bool)) or value is None:
            result[key] = value
        else:
            result[key] = str(value)
    return result


class CsvRunLogger:
    """Write simple reusable run artifacts without TensorBoard."""

    def __init__(self, run_name: str, logging_dir: str | Path) -> None:
        self.run_dir = Path(logging_dir) / run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.run_dir / "metrics.csv"
        self._header_written = self.metrics_path.exists() and self.metrics_path.stat().st_size > 0

    def save_arguments(self, args: Namespace) -> None:
        with (self.run_dir / "arguments.json").open("w", encoding="utf-8") as file:
            json.dump(serializable_args(args), file, indent=2, sort_keys=True)

    def save_model_summary(self, model: torch.nn.Module) -> None:
        total_params = sum(parameter.numel() for parameter in model.parameters())
        trainable_params = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        summary = [
            str(model),
            "",
            f"Total parameters: {total_params}",
            f"Trainable parameters: {trainable_params}",
        ]
        (self.run_dir / "model.txt").write_text("\n".join(summary), encoding="utf-8")

    def log_metrics(self, metrics: dict) -> None:
        fieldnames = ["epoch", "train_loss", "test_rmse", "test_saxena_score"]
        with self.metrics_path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            if not self._header_written:
                writer.writeheader()
                self._header_written = True
            writer.writerow({name: metrics.get(name, "") for name in fieldnames})


class Processor:
    """Owns one dataset/model training run."""

    def __init__(self, args: Namespace) -> None:
        self.args = args
        self.device = args.device
        self.criterion = torch.nn.MSELoss()
        self.dataset_name = args.dataset_name

        data = Data_Loader(
            data_path=args.data_path,
            window_size=args.window_size,
            stride=args.stride,
            max_rul=args.max_rul,
            cruise_mask_path=args.cruise_mask_path,
            num_workers=args.num_workers,
        )

        pin_memory = self.device.type == "cuda"
        self.train_dataloader = data.getTrainDataloader(
            batch_size=args.train_batch_size,
            shuffled=True,
            memory_pinned=pin_memory,
        )
        self.test_dataloader = data.getTestDataloader(
            batch_size=args.test_batch_size,
            shuffled=False,
            memory_pinned=pin_memory,
        )
        self.model = args.model.to(self.device)
        self.optimizer = args.optimizer
        self.scheduler = args.scheduler
        self.logger = args.logger

    def train(self) -> None:
        epoch_bar = tqdm(range(self.args.num_epochs), desc="Epochs", ncols=90)
        for epoch in epoch_bar:
            self.model.train()
            total_loss = 0.0

            batch_bar = tqdm(self.train_dataloader, desc="  Training", ncols=90, leave=False)
            for samples, labels in batch_bar:
                samples = samples.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)

                outputs = self.model(samples)
                loss = self.criterion(outputs, labels)
                total_loss += loss.detach().float().item()

                loss.backward()
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                batch_bar.set_postfix(loss=f"{loss.item():.4f}")

            self.scheduler.step()
            avg_train_loss = total_loss / len(self.train_dataloader)
            test_rmse, test_saxena_score = self.evaluate()
            self.logger.log_metrics(
                {
                    "epoch": epoch + 1,
                    "train_loss": avg_train_loss,
                    "test_rmse": test_rmse,
                    "test_saxena_score": test_saxena_score,
                }
            )
            epoch_bar.set_postfix(train_loss=f"{avg_train_loss:.4f}", test_rmse=f"{test_rmse:.4f}")
            tqdm.write(
                f"Epoch {epoch + 1} | Train loss: {avg_train_loss:.4f} | "
                f"Test RMSE: {test_rmse:.4f} | Saxena score: {test_saxena_score:.4f}"
            )

    def evaluate(self) -> tuple[float, float]:
        self.model.eval()
        total_squared_error = 0.0
        total_saxena_score = 0.0
        total_numel = 0

        eval_bar = tqdm(self.test_dataloader, desc="  Evaluating", leave=False, ncols=90)
        with torch.no_grad():
            for samples, labels in eval_bar:
                samples = samples.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                outputs = self.model(samples)

                mse = self.criterion(outputs, labels)
                batch_saxena_score = saxena_asymmetric_score(outputs, labels)
                numel = labels.numel()
                total_squared_error += mse.detach().float().item() * numel
                total_saxena_score += batch_saxena_score.detach().float().item()
                total_numel += numel
                eval_bar.set_postfix(rmse=f"{np.sqrt(mse.item()):.4f}")

        return float(np.sqrt(total_squared_error / total_numel)), float(total_saxena_score)


def main(args: Namespace) -> None:
    if args.seed == -1:
        args.seed = int(np.random.randint(0, 10000))
        print(f"No seed provided (-1). Using seed={args.seed}")
    set_seed(args.seed)

    args.dataset_name = DATASET_LIST[args.dataset_choice]
    args.data_path = Path(args.data_folder) / f"{args.dataset_name}.h5"
    if not args.data_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {args.data_path}")

    args.cruise_mask_path = Path(args.cruise_mask_path) if args.cruise_mask_path else DEFAULT_CRUISE_MASK_PATH
    args.device = choose_device(args.device)
    args.model = build_model(args)
    args.optimizer = build_optimizer(args)
    args.scheduler = build_scheduler(args)
    args.logger = CsvRunLogger(run_name=args.run_name, logging_dir=args.logging_dir)
    args.logger.save_arguments(args)
    args.logger.save_model_summary(args.model)

    print(f"Dataset: {args.dataset_name}")
    print(f"Device: {args.device}")
    print(f"Logging to: {args.logger.run_dir}")

    processor = Processor(args)
    processor.train()


def parse_args() -> Namespace:
    parser = ArgumentParser(
        description="Train CruiseBench-eta5-W256-S10 baselines on CPM-N-CMAPSS cruise-stage windows."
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

    parser.add_argument("--device", type=str, default="auto", help="auto, cpu, cuda, or a torch device such as cuda:0.")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--run_name", type=str, required=True)
    parser.add_argument("--logging_dir", type=str, default="./logs")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
