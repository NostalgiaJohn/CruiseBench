import numpy as np
import torch
from torch.utils.data import Dataset


class WindowDataset(Dataset):
    """Torch dataset for pre-built fixed-length RUL windows."""

    def __init__(self, samples: np.ndarray, labels: np.ndarray) -> None:
        if samples.shape[0] != labels.shape[0]:
            raise ValueError("Every sample window must have exactly one RUL label.")

        self.samples = torch.as_tensor(samples, dtype=torch.float32)
        self.labels = torch.as_tensor(labels, dtype=torch.float32).reshape(-1, 1)

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, item: int):
        return self.samples[item], self.labels[item]
