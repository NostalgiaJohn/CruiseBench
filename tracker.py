import argparse
import os
from typing import Union

import matplotlib.pyplot as plt
import torch.nn
from accelerate.tracking import GeneralTracker, on_main_process
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm


class MyCustomTracker(GeneralTracker):
    """Small TensorBoard tracker used by the Accelerate training loop."""

    name = "tensorboard"
    requires_logging_directory = True

    @on_main_process
    def __init__(self, run_name: str, logging_dir: Union[str, os.PathLike], **kwargs) -> None:
        super().__init__()
        self.run_name = run_name
        self.logging_dir = os.path.join(logging_dir, run_name)
        self.writer = SummaryWriter(self.logging_dir, **kwargs)
        tqdm.write(f"TensorBoard logging to: {self.logging_dir}")

    @property
    def tracker(self):
        return self.writer

    @on_main_process
    def log(self, values, step, *, path=None, **kwargs) -> None:
        for key, value in values.items():
            if isinstance(value, (int, float)):
                self.writer.add_scalar(key, value, step, **kwargs)
            elif isinstance(value, str):
                self.writer.add_text(key, value, step, **kwargs)
            elif isinstance(value, plt.Figure):
                self.writer.add_figure(key, value, step, **kwargs)
            elif isinstance(value, argparse.Namespace):
                self.log_args(key, value, step, **kwargs)
            elif isinstance(value, torch.nn.Module):
                self.log_model(key, value, step, **kwargs)
            else:
                tqdm.write(f"Warning: unsupported TensorBoard value for '{key}' ({type(value)}).")

    @on_main_process
    def log_args(self, tag: str, args_input: argparse.Namespace, step: int, **kwargs) -> None:
        """Log run arguments as a compact Markdown table."""

        config = vars(args_input) if hasattr(args_input, "__dict__") else dict(args_input)
        excluded = {"accelerator", "tracker", "criterion", "model"}
        table_rows = "| Key | Value |\n| :--- | :--- |\n"
        blocks = {}

        for key, value in sorted(config.items()):
            if key in excluded:
                continue
            if hasattr(value, "state_dict") or key == "optimizer":
                blocks[key] = str(value)
            else:
                table_rows += f"| **{key}** | `{value}` |\n"

        self.writer.add_text(tag, table_rows, step)
        for name, content in blocks.items():
            self.writer.add_text(f"{tag}/{name.capitalize()}", f"```text\n{content}\n```", step)

    @on_main_process
    def log_model(self, tag: str, model: torch.nn.Module, step: int, **kwargs) -> None:
        """Log top-level model modules and parameter counts."""

        total_params = sum(parameter.numel() for parameter in model.parameters())
        trainable_params = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

        rows = "| Layer Name | Type | Parameters |\n| :--- | :--- | :--- |\n"
        for name, module in model.named_children():
            module_params = sum(parameter.numel() for parameter in module.parameters())
            rows += f"| **{name}** | `{module.__class__.__name__}` | {module_params:,} |\n"
        rows += "| --- | --- | --- |\n"
        rows += f"| **Total Params** | | **{total_params:,}** |\n"
        rows += f"| *Trainable* | | *{trainable_params:,}* |\n"
        rows += f"```text\n{model}\n```"
        self.writer.add_text(tag, rows, step)

    @on_main_process
    def close(self) -> None:
        self.writer.close()
