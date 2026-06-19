from __future__ import annotations

import pathlib
import random

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn import preprocessing
from torch.utils.data import DataLoader

from data_set import WindowDataset


CRUISE_MASK_FILE = "common_altitude_cruise_mask.h5"
DEFAULT_CRUISE_MASK_PATH = pathlib.Path(__file__).resolve().parent / "dataset" / "cruise_mask" / CRUISE_MASK_FILE


def _decode_name(raw_value) -> str:
    if isinstance(raw_value, bytes):
        return raw_value.decode("utf-8")
    return str(raw_value)


def _dataset_name_from_path(data_path: pathlib.Path) -> str:
    """Return the DSxx-style dataset name stored in the CPM-N-CMAPSS HDF5 table."""
    dataset_name = data_path.stem
    prefix = "N-CMAPSS_"
    if dataset_name.startswith(prefix):
        dataset_name = dataset_name[len(prefix):]
    return dataset_name


def _fixed_width_bytes(value: str, dtype: np.dtype) -> bytes:
    """Encode a string so it compares correctly with fixed-width HDF5 byte columns."""
    return str(value).encode("utf-8")[: dtype.itemsize]


class CruiseMaskIndex:
    """Lookup table for exported common-altitude cruising-period intervals.

    The mask file stores one accepted interval per ``(dataset, split, unit,
    cycle)``. Interval boundaries are cycle-local sample indices, and the end
    index is inclusive. Keeping the lookup explicit makes the training data flow
    easy to audit: raw rows are loaded first, then only rows inside the exported
    cruising period survive.
    """

    def __init__(self, hdf5_path: pathlib.Path, dataset: str, split: str) -> None:
        self.hdf5_path = pathlib.Path(hdf5_path)
        self.dataset = dataset
        self.split = split
        self.intervals = self._read_intervals()

    def _read_intervals(self) -> dict[tuple[int, int], tuple[int, int]]:
        if not self.hdf5_path.exists():
            raise FileNotFoundError(
                f"Cruise-mask file not found: {self.hdf5_path}. "
                "Generate it with tools/cruise_mask/export_mask.py."
            )

        with h5py.File(self.hdf5_path, "r") as hdf:
            if "cycles" not in hdf:
                raise KeyError(f"{self.hdf5_path} does not contain the required /cycles table.")

            method = _decode_name(hdf.attrs.get("method", ""))
            if method and method != "common_altitude":
                raise ValueError(
                    f"{self.hdf5_path} was produced by method={method!r}; "
                    "this release expects the common_altitude CPM-N-CMAPSS mask."
                )

            rows = hdf["cycles"][()]

        dataset_key = _fixed_width_bytes(self.dataset, rows.dtype.fields["dataset"][0])
        split_key = _fixed_width_bytes(self.split, rows.dtype.fields["split"][0])
        matched = rows[(rows["dataset"] == dataset_key) & (rows["split"] == split_key)]

        intervals: dict[tuple[int, int], tuple[int, int]] = {}
        for row in matched:
            if not bool(row["detected"]):
                continue
            intervals[(int(row["unit"]), int(row["cycle"]))] = (
                int(row["start_sample"]),
                int(row["end_sample"]),
            )
        return intervals

    def get(self, unit: int, cycle: int) -> tuple[int, int] | None:
        return self.intervals.get((int(unit), int(cycle)))


class Data_Loader:
    """Load N-CMAPSS data, apply CPM-N-CMAPSS, and build cruise-stage windows."""

    def __init__(
        self,
        data_path: pathlib.Path,
        window_size: int,
        stride: int,
        max_rul: int,
        cruise_mask_path: pathlib.Path | None = None,
        num_workers: int = 2,
    ) -> None:
        self.data_path = pathlib.Path(data_path)
        self.dataset_name = _dataset_name_from_path(self.data_path)
        self.cruise_mask_path = pathlib.Path(cruise_mask_path) if cruise_mask_path else DEFAULT_CRUISE_MASK_PATH
        self.global_scaler = preprocessing.MinMaxScaler()
        self.num_workers = num_workers

        self.train_sample, self.train_label = self._load_split(
            split="dev",
            window_size=window_size,
            stride=stride,
            max_rul=max_rul,
            fit_scaler=True,
        )
        self.test_sample, self.test_label = self._load_split(
            split="test",
            window_size=window_size,
            stride=stride,
            max_rul=max_rul,
            fit_scaler=False,
        )

    def _read_raw_split(self, split: str) -> tuple[pd.DataFrame, list[str]]:
        """Read only the arrays used by the benchmark setting: W, X_s, Y, and A."""
        with h5py.File(self.data_path, "r") as hdf:
            W = hdf[f"W_{split}"][()]
            X_s = hdf[f"X_s_{split}"][()]
            Y = hdf[f"Y_{split}"][()].reshape(-1)
            A = hdf[f"A_{split}"][()]

            W_var = [_decode_name(var) for var in hdf["W_var"][()]]
            X_s_var = [_decode_name(var) for var in hdf["X_s_var"][()]]
            A_var = [_decode_name(var) for var in hdf["A_var"][()]]

        W_df = pd.DataFrame(W, columns=W_var)
        X_s_df = pd.DataFrame(X_s, columns=X_s_var)
        Y_df = pd.DataFrame({"RUL": Y})
        A_df = pd.DataFrame(A, columns=A_var)

        # ``hs`` is health state metadata, not an input feature. ``Fc`` stays in
        # the frame only as grouping/filtering metadata and is excluded later.
        if "hs" in A_df.columns:
            A_df = A_df.drop(columns=["hs"])

        data_df = pd.concat([A_df, W_df, X_s_df, Y_df], axis=1)
        for column in ("unit", "cycle", "Fc"):
            if column in data_df.columns:
                data_df[column] = data_df[column].astype(np.int32)
        data_df["sample"] = data_df.groupby(["unit", "cycle"], sort=False).cumcount().astype(np.int32)
        return data_df, [*W_var, *X_s_var]

    def _filter_to_cruise_mask(self, data_df: pd.DataFrame, split: str) -> pd.DataFrame:
        mask_index = CruiseMaskIndex(self.cruise_mask_path, dataset=self.dataset_name, split=split)
        cruise_groups = []

        for (unit, cycle), group in data_df.groupby(["unit", "cycle"], sort=False):
            interval = mask_index.get(unit, cycle)
            if interval is None:
                continue

            start_sample, end_sample = interval
            cruise_group = group[(group["sample"] >= start_sample) & (group["sample"] <= end_sample)]
            if not cruise_group.empty:
                cruise_groups.append(cruise_group)

        if not cruise_groups:
            return data_df.iloc[0:0].copy()
        return pd.concat(cruise_groups, axis=0, ignore_index=True)

    def _load_split(
        self,
        split: str,
        window_size: int,
        stride: int,
        max_rul: int,
        fit_scaler: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        data_df, feature_cols = self._read_raw_split(split)

        data_df = self._filter_to_cruise_mask(data_df, split=split)
        if data_df.empty:
            raise ValueError(f"No common-altitude cruising-period samples for {self.dataset_name} {split} split.")

        if fit_scaler:
            data_df.loc[:, feature_cols] = self.global_scaler.fit_transform(data_df[feature_cols])
        else:
            data_df.loc[:, feature_cols] = self.global_scaler.transform(data_df[feature_cols])

        data_df.loc[:, "RUL"] = data_df["RUL"].clip(upper=max_rul)
        return self._make_windows(data_df, feature_cols, window_size, stride, split)

    def _make_windows(
        self,
        data_df: pd.DataFrame,
        feature_cols: list[str],
        window_size: int,
        stride: int,
        split: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        samples: list[np.ndarray] = []
        labels: list[float] = []

        for (_, _), group in data_df.groupby(["unit", "cycle"], sort=False):
            if len(group) < window_size:
                continue

            features = group[feature_cols].to_numpy(dtype=np.float32)
            rul = group["RUL"].to_numpy(dtype=np.float32)

            # Windows never cross cycle boundaries; the target is the RUL at the
            # last time step of each window.
            for start in range(0, len(group) - window_size + 1, stride):
                end = start + window_size
                samples.append(features[start:end])
                labels.append(float(rul[end - 1]))

        if not samples:
            raise ValueError(
                f"No {split} windows for {self.dataset_name}; "
                "reduce --window_size or regenerate the CPM-N-CMAPSS mask."
            )

        return np.stack(samples).astype(np.float32), np.asarray(labels, dtype=np.float32)

    @staticmethod
    def seed_worker(worker_id: int) -> None:
        worker_seed = torch.initial_seed() % 2**32
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    def _build_dataloader(
        self,
        samples: np.ndarray,
        labels: np.ndarray,
        batch_size: int,
        shuffled: bool,
        memory_pinned: bool,
    ) -> DataLoader:
        loader_kwargs = {
            "dataset": WindowDataset(samples=samples, labels=labels),
            "batch_size": batch_size,
            "shuffle": shuffled,
            "drop_last": False,
            "num_workers": self.num_workers,
            "pin_memory": memory_pinned,
        }
        if self.num_workers > 0:
            loader_kwargs.update(
                {
                    "prefetch_factor": 2,
                    "persistent_workers": True,
                    "worker_init_fn": self.seed_worker,
                }
            )
        return DataLoader(**loader_kwargs)

    def getTrainDataloader(self, batch_size: int, shuffled: bool, memory_pinned: bool) -> DataLoader:
        return self._build_dataloader(self.train_sample, self.train_label, batch_size, shuffled, memory_pinned)

    def getTestDataloader(self, batch_size: int, shuffled: bool, memory_pinned: bool) -> DataLoader:
        return self._build_dataloader(self.test_sample, self.test_label, batch_size, shuffled, memory_pinned)
