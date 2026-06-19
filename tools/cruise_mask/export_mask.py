"""Export CPM-N-CMAPSS common-altitude cruising-period intervals to HDF5."""

import argparse
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np

try:
    from .common_altitude import (
        DEFAULT_PROFILE,
        detect_common_altitude_mask,
        dataset_label,
        interval_from_mask,
        load_altitude_frame,
        profile_to_hdf5_attrs,
        selected_dataset_paths,
        split_names,
    )
except ImportError:
    from common_altitude import (
        DEFAULT_PROFILE,
        detect_common_altitude_mask,
        dataset_label,
        interval_from_mask,
        load_altitude_frame,
        profile_to_hdf5_attrs,
        selected_dataset_paths,
        split_names,
    )


DEFAULT_OUTPUT = "dataset/cruise_mask/common_altitude_cruise_mask.h5"


CYCLE_DTYPE = np.dtype(
    [
        ("dataset", "S24"),
        ("split", "S8"),
        ("unit", "i4"),
        ("cycle", "i4"),
        ("flight_class", "i2"),
        ("total_samples", "i4"),
        ("detected", "i1"),
        ("start_sample", "i4"),
        ("end_sample", "i4"),
        ("cruise_samples", "i4"),
        ("detected_sample_ratio", "f8"),
        ("start_ratio", "f8"),
        ("end_ratio", "f8"),
        ("altitude_mean", "f8"),
        ("altitude_std", "f8"),
        ("altitude_min", "f8"),
        ("altitude_max", "f8"),
        ("altitude_range", "f8"),
    ]
)

SKIPPED_DTYPE = np.dtype([("dataset", "S24"), ("split", "S8"), ("reason", "S512")])


def as_bytes(value, width: int) -> bytes:
    return str(value).encode("utf-8")[:width]


def summarize_cycle(dataset_name: str, split: str, cycle_df) -> np.ndarray:
    """Build one export row for one unit/cycle."""

    row = np.zeros((), dtype=CYCLE_DTYPE)
    row["dataset"] = as_bytes(dataset_name, 24)
    row["split"] = as_bytes(split, 8)
    row["unit"] = int(cycle_df["unit"].iloc[0])
    row["cycle"] = int(cycle_df["cycle"].iloc[0])
    row["flight_class"] = int(cycle_df["Fc"].iloc[0])
    row["total_samples"] = int(len(cycle_df))
    row["start_sample"] = -1
    row["end_sample"] = -1
    row["start_ratio"] = np.nan
    row["end_ratio"] = np.nan
    row["altitude_mean"] = np.nan
    row["altitude_std"] = np.nan
    row["altitude_min"] = np.nan
    row["altitude_max"] = np.nan
    row["altitude_range"] = np.nan

    mask = detect_common_altitude_mask(cycle_df)
    row["cruise_samples"] = int(mask.sum())
    row["detected_sample_ratio"] = float(mask.sum() / len(cycle_df))
    start_sample, end_sample = interval_from_mask(cycle_df, mask)
    if start_sample is None:
        return row

    cruise_df = cycle_df.loc[mask]
    row["detected"] = 1
    row["start_sample"] = start_sample
    row["end_sample"] = end_sample
    row["start_ratio"] = float(start_sample / max(len(cycle_df) - 1, 1))
    row["end_ratio"] = float(end_sample / max(len(cycle_df) - 1, 1))
    row["altitude_mean"] = float(cruise_df["alt"].mean())
    row["altitude_std"] = float(cruise_df["alt"].std(ddof=0))
    row["altitude_min"] = float(cruise_df["alt"].min())
    row["altitude_max"] = float(cruise_df["alt"].max())
    row["altitude_range"] = float(cruise_df["alt"].max() - cruise_df["alt"].min())
    return row


def summarize_frame(dataset_name: str, split: str, df) -> list[np.ndarray]:
    rows = []
    for _, cycle_df in df.groupby(["unit", "cycle"], sort=False):
        rows.append(summarize_cycle(dataset_name, split, cycle_df))
    return rows


def write_hdf5(output_path: Path, cycle_rows, skipped_rows, dataset_dir) -> None:
    """Write mask intervals and common-altitude method metadata."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cycles = np.asarray(cycle_rows, dtype=CYCLE_DTYPE)
    skipped = np.asarray(skipped_rows, dtype=SKIPPED_DTYPE)
    profile_attrs = profile_to_hdf5_attrs(DEFAULT_PROFILE)

    with h5py.File(output_path, "w") as hdf:
        hdf.attrs["profile"] = DEFAULT_PROFILE.profile_name
        hdf.attrs["method"] = DEFAULT_PROFILE.method
        hdf.attrs["source_dataset_dir"] = str(dataset_dir)
        hdf.attrs["created_at"] = datetime.now().isoformat(timespec="seconds")
        hdf.attrs["interval_unit"] = "cycle_local_sample_index"
        hdf.attrs["interval_end"] = "inclusive"

        params = hdf.create_group("detector_parameters")
        for key, value in profile_attrs.items():
            params.attrs[key] = value

        cycle_dset = hdf.create_dataset("cycles", data=cycles, compression="gzip", shuffle=True)
        cycle_dset.attrs["description"] = (
            "One row per dataset/split/unit/cycle with the accepted cruising-period interval."
        )
        hdf.create_dataset("cycle_columns", data=np.asarray(CYCLE_DTYPE.names, dtype="S64"))
        hdf.create_dataset("skipped", data=skipped, compression="gzip", shuffle=True)


def export_mask(dataset_dir, output_path, selected, split) -> Path:
    """Export the CPM-N-CMAPSS mask for selected datasets and splits."""

    cycle_rows = []
    skipped_rows = []

    for filepath in selected_dataset_paths(dataset_dir, selected):
        name = dataset_label(filepath)
        for split_name in split_names(split):
            print(f"Loading {name} {split_name}...")
            try:
                df = load_altitude_frame(filepath, split_name)
            except (OSError, KeyError, ValueError) as exc:
                print(f"  Skipping {name} {split_name}: {exc}")
                skipped_rows.append((as_bytes(name, 24), as_bytes(split_name, 8), as_bytes(exc, 512)))
                continue

            rows = summarize_frame(name, split_name, df)
            accepted = sum(int(row["detected"]) for row in rows)
            print(f"  Accepted {accepted}/{len(rows)} cycles.")
            cycle_rows.extend(rows)

    write_hdf5(Path(output_path), cycle_rows, skipped_rows, dataset_dir)
    return Path(output_path)


def parse_args():
    parser = argparse.ArgumentParser(description="Export the CPM-N-CMAPSS common-altitude mask.")
    parser.add_argument("--dataset-dir", default="database")
    parser.add_argument("--dataset", action="append", help="Dataset label, stem, or filename. Repeat as needed.")
    parser.add_argument("--split", choices=["dev", "test", "both"], default="both")
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = export_mask(
        dataset_dir=args.dataset_dir,
        output_path=args.output,
        selected=args.dataset,
        split=args.split,
    )
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
