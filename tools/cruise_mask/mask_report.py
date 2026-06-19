"""Write CSV summaries for the common-altitude cruising-period method."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .common_altitude import (
        detect_common_altitude_mask,
        dataset_label,
        interval_from_mask,
        load_altitude_frame,
        selected_dataset_paths,
        split_names,
    )
except ImportError:
    from common_altitude import (
        detect_common_altitude_mask,
        dataset_label,
        interval_from_mask,
        load_altitude_frame,
        selected_dataset_paths,
        split_names,
    )


def summarize_cycle(cycle_df, split: str) -> dict:
    mask = detect_common_altitude_mask(cycle_df)
    cruise_df = cycle_df.loc[mask]
    start_sample, end_sample = interval_from_mask(cycle_df, mask)

    row = {
        "method": "common_altitude",
        "split": split,
        "unit": int(cycle_df["unit"].iloc[0]),
        "cycle": int(cycle_df["cycle"].iloc[0]),
        "flight_class": int(cycle_df["Fc"].iloc[0]),
        "total_samples": int(len(cycle_df)),
        "detected_cruise_samples": int(mask.sum()),
        "detected_sample_ratio": float(mask.sum() / len(cycle_df)),
    }

    if start_sample is None:
        row.update(
            {
                "detector_status": "not_detected",
                "cruise_start_sample": np.nan,
                "cruise_end_sample": np.nan,
                "cruise_start_ratio": np.nan,
                "cruise_end_ratio": np.nan,
                "cruise_altitude_mean": np.nan,
                "cruise_altitude_std": np.nan,
                "cruise_altitude_min": np.nan,
                "cruise_altitude_max": np.nan,
                "cruise_altitude_range": np.nan,
            }
        )
        return row

    row.update(
        {
            "detector_status": "detected",
            "cruise_start_sample": start_sample,
            "cruise_end_sample": end_sample,
            "cruise_start_ratio": float(start_sample / max(len(cycle_df) - 1, 1)),
            "cruise_end_ratio": float(end_sample / max(len(cycle_df) - 1, 1)),
            "cruise_altitude_mean": float(cruise_df["alt"].mean()),
            "cruise_altitude_std": float(cruise_df["alt"].std(ddof=0)),
            "cruise_altitude_min": float(cruise_df["alt"].min()),
            "cruise_altitude_max": float(cruise_df["alt"].max()),
            "cruise_altitude_range": float(cruise_df["alt"].max() - cruise_df["alt"].min()),
        }
    )
    return row


def summarize_frame(df, split: str) -> pd.DataFrame:
    rows = []
    for _, cycle_df in df.groupby(["unit", "cycle"], sort=False):
        rows.append(summarize_cycle(cycle_df, split=split))
    return pd.DataFrame(rows)


def summarize_dataset(filepath, splits) -> tuple[str, pd.DataFrame, pd.DataFrame]:
    dataset_name = dataset_label(filepath)
    frames = []
    skipped = []

    for split in splits:
        print(f"Loading {dataset_name} {split}...")
        try:
            df = load_altitude_frame(filepath, split)
        except (OSError, KeyError, ValueError) as exc:
            print(f"  Skipping {dataset_name} {split}: {exc}")
            skipped.append({"dataset": dataset_name, "split": split, "reason": str(exc)})
            continue
        frames.append(summarize_frame(df, split))

    if not frames:
        return dataset_name, pd.DataFrame(), pd.DataFrame(skipped)

    result = pd.concat(frames, ignore_index=True)
    result.insert(0, "dataset", dataset_name)
    return dataset_name, result, pd.DataFrame(skipped)


def parse_args():
    parser = argparse.ArgumentParser(description="Summarize common-altitude cruising-period acceptance by cycle.")
    parser.add_argument("--dataset-dir", default="database")
    parser.add_argument("--dataset", action="append")
    parser.add_argument("--split", choices=["dev", "test", "both"], default="both")
    parser.add_argument("--output-dir", default="reports/cruise_mask_common_altitude")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    splits = split_names(args.split)

    all_rows = []
    all_skipped = []
    for filepath in selected_dataset_paths(args.dataset_dir, args.dataset):
        dataset_name, dataset_report, skipped = summarize_dataset(filepath, splits)
        if not dataset_report.empty:
            output_path = output_dir / f"{dataset_name}_cruise_mask_report.csv"
            dataset_report.to_csv(output_path, index=False)
            print(f"  Saved {output_path}")
            all_rows.append(dataset_report)
        if not skipped.empty:
            all_skipped.append(skipped)

    if all_rows:
        combined = pd.concat(all_rows, ignore_index=True)
        combined.to_csv(output_dir / "all_cycles_cruise_mask_report.csv", index=False)
        summary = (
            combined.groupby(["dataset", "split", "flight_class"])
            .agg(
                cycles=("cycle", "count"),
                detected_cycles=("detector_status", lambda values: (values == "detected").sum()),
                mean_detected_sample_ratio=("detected_sample_ratio", "mean"),
                median_detected_sample_ratio=("detected_sample_ratio", "median"),
                total_samples=("total_samples", "sum"),
                detected_cruise_samples=("detected_cruise_samples", "sum"),
            )
            .reset_index()
        )
        summary["overall_detected_sample_ratio"] = (
            summary["detected_cruise_samples"] / summary["total_samples"]
        )
        summary.to_csv(output_dir / "cruise_mask_summary_by_class.csv", index=False)

    if all_skipped:
        pd.concat(all_skipped, ignore_index=True).to_csv(output_dir / "skipped_datasets.csv", index=False)

    print("Done.")


if __name__ == "__main__":
    main()
