"""Common-altitude cruising-period method for CPM-N-CMAPSS.

The method is intentionally narrow: CruiseBench open-sources only the
``common_altitude`` mask-generation method used by the released mask.  It reads
cycle-local altitude traces, finds long high-altitude plateaus that repeatedly
occupy the same altitude bin, and returns a boolean sample mask for each cycle.

All interval coordinates are sample indices inside one N-CMAPSS unit/cycle.
They are never global HDF5 row offsets.
"""

from dataclasses import asdict, dataclass
from glob import glob
from pathlib import Path
import os

import h5py
import numpy as np
import pandas as pd


DATASET_NAMES = {
    "N-CMAPSS_DS01-005.h5": "DS01-005",
    "N-CMAPSS_DS02-006.h5": "DS02-006",
    "N-CMAPSS_DS03-012.h5": "DS03-012",
    "N-CMAPSS_DS04.h5": "DS04",
    "N-CMAPSS_DS05.h5": "DS05",
    "N-CMAPSS_DS06.h5": "DS06",
    "N-CMAPSS_DS07.h5": "DS07",
    "N-CMAPSS_DS08a-009.h5": "DS08a-009",
    "N-CMAPSS_DS08c-008.h5": "DS08c-008",
}


@dataclass(frozen=True)
class CommonAltitudeProfile:
    """Fixed common-altitude settings for the released CPM-N-CMAPSS mask."""

    profile_name: str = "common_altitude"
    method: str = "common_altitude"
    rolling_window: int = 31
    altitude_quantile: float = 0.50
    min_cycle_altitude_span: float = 500.0
    altitude_bin_width: float = 50.0
    bin_shifts: int = 50
    altitude_tolerance: float = 50.0
    top_levels: int = 3
    min_cruise_samples: int = 512
    max_cruise_altitude_std: float = 50.0
    min_altitude_span_fraction: float = 0.35
    max_gap_samples: int = 80


DEFAULT_PROFILE = CommonAltitudeProfile()


def profile_to_hdf5_attrs(profile: CommonAltitudeProfile = DEFAULT_PROFILE) -> dict:
    """Return method settings as flat attributes for the exported HDF5 file."""

    return asdict(profile)


def decode_var_names(values) -> list[str]:
    """Decode N-CMAPSS variable-name datasets into ordinary Python strings."""

    return list(np.asarray(values, dtype="U50"))


def dataset_label(filepath) -> str:
    """Return the short dataset id used by the mask, for example ``DS01-005``."""

    filename = os.path.basename(filepath)
    return DATASET_NAMES.get(filename, Path(filename).stem.replace("N-CMAPSS_", ""))


def selected_dataset_paths(dataset_dir, selected: list[str] | None) -> list[str]:
    """Resolve dataset selections against filenames, stems, and short labels."""

    paths = sorted(glob(str(Path(dataset_dir) / "*.h5")))
    if not selected:
        return [path for path in paths if Path(path).name in DATASET_NAMES]

    selected_names = {name.lower() for name in selected}
    matched = []
    for path in paths:
        filename = Path(path).name.lower()
        stem = Path(path).stem.lower()
        label = dataset_label(path).lower()
        if filename in selected_names or stem in selected_names or label in selected_names:
            matched.append(path)

    found_names = {
        item
        for path in matched
        for item in {Path(path).name.lower(), Path(path).stem.lower(), dataset_label(path).lower()}
    }
    missing = selected_names - found_names
    if missing:
        raise FileNotFoundError(f"Dataset selection did not match: {sorted(missing)}")
    return matched


def split_names(split: str) -> list[str]:
    """Expand ``both`` into the two N-CMAPSS split names."""

    return ["dev", "test"] if split == "both" else [split]


def load_altitude_frame(filepath, split: str) -> pd.DataFrame:
    """Load only the columns required by the common-altitude method.

    The method needs unit, cycle, flight class, and altitude.  ``sample`` is
    reconstructed as a cycle-local counter because CPM-N-CMAPSS stores local
    sample indices rather than raw HDF5 row positions.
    """

    with h5py.File(filepath, "r") as hdf:
        a_var = decode_var_names(hdf["A_var"][()])
        w_var = decode_var_names(hdf["W_var"][()])

        unit_idx = a_var.index("unit")
        cycle_idx = a_var.index("cycle")
        fc_idx = a_var.index("Fc")
        alt_idx = w_var.index("alt")

        a = hdf[f"A_{split}"][:]
        altitude = hdf[f"W_{split}"][:, alt_idx]

    df = pd.DataFrame(
        {
            "unit": a[:, unit_idx].astype(np.int16),
            "cycle": a[:, cycle_idx].astype(np.int16),
            "Fc": a[:, fc_idx].astype(np.int8),
            "alt": altitude.astype(np.float32),
        }
    )
    df["sample"] = df.groupby(["unit", "cycle"], sort=False).cumcount().astype(np.int32)
    return df


def true_runs(mask) -> list[tuple[int, int]]:
    """Return half-open ``[start, stop)`` runs from a boolean mask."""

    values = np.asarray(mask, dtype=bool)
    if values.size == 0:
        return []

    padded = np.r_[False, values, False]
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    return list(zip(changes[0::2], changes[1::2]))


def merge_short_same_level_gaps(
    mask,
    smooth_altitude,
    max_gap_samples: int,
    max_level_jump: float,
    max_segment_range: float,
) -> np.ndarray:
    """Merge short gaps between two plateau fragments at the same altitude level.

    This allows brief quantization or sensor wiggles without joining climb or
    descent segments.  A gap is filled only when the two neighboring plateau
    edges are close and the combined smoothed-altitude range remains narrow.
    """

    merged = np.asarray(mask, dtype=bool).copy()
    smooth_altitude = np.asarray(smooth_altitude)

    changed = True
    while changed:
        changed = False
        runs = true_runs(merged)
        for (left_start, left_stop), (right_start, right_stop) in zip(runs, runs[1:]):
            gap = right_start - left_stop
            if gap > max_gap_samples:
                continue

            left_level = smooth_altitude[left_stop - 1]
            right_level = smooth_altitude[right_start]
            combined = smooth_altitude[left_start:right_stop]
            combined_range = combined.max() - combined.min()
            if abs(left_level - right_level) <= max_level_jump and combined_range <= max_segment_range:
                merged[left_stop:right_start] = True
                changed = True
                break

    return merged


def detect_common_altitude_mask(
    cycle_df: pd.DataFrame,
    profile: CommonAltitudeProfile = DEFAULT_PROFILE,
) -> pd.Series:
    """Return the accepted cruising-period mask for one cycle.

    The method follows the released mask profile:

    1. Smooth altitude with a centered rolling median.
    2. Reject cycles whose smoothed altitude span is too small.
    3. Build several shifted altitude-bin views.
    4. Test the most frequent high-altitude bin centers as candidate cruise
       plateaus.
    5. Keep the longest run that is long enough and sufficiently altitude-stable.
    """

    altitude = cycle_df["alt"].reset_index(drop=True)
    smooth_altitude = altitude.rolling(
        window=profile.rolling_window,
        center=True,
        min_periods=1,
    ).median()
    smooth_values = smooth_altitude.to_numpy()

    altitude_span = smooth_values.max() - smooth_values.min()
    if altitude_span < profile.min_cycle_altitude_span:
        return pd.Series(False, index=cycle_df.index)

    altitude_floor = max(
        smooth_altitude.quantile(profile.altitude_quantile),
        smooth_values.min() + profile.min_altitude_span_fraction * altitude_span,
    )

    valid_runs: list[tuple[int, int]] = []
    offsets = np.linspace(0, profile.altitude_bin_width, max(1, profile.bin_shifts), endpoint=False)
    for offset in offsets:
        level_bins = (
            np.floor((smooth_values - offset) / profile.altitude_bin_width)
            * profile.altitude_bin_width
            + offset
            + profile.altitude_bin_width / 2
        )
        high_levels = level_bins[level_bins >= altitude_floor]
        if high_levels.size == 0:
            continue

        levels, counts = np.unique(high_levels, return_counts=True)
        top_levels = levels[np.argsort(counts)[::-1][: profile.top_levels]]

        for level in top_levels:
            candidate = np.abs(smooth_values - level) <= profile.altitude_tolerance
            candidate = merge_short_same_level_gaps(
                candidate,
                smooth_values,
                max_gap_samples=profile.max_gap_samples,
                max_level_jump=profile.altitude_tolerance,
                max_segment_range=2 * profile.altitude_tolerance,
            )

            for start, stop in true_runs(candidate):
                if stop - start < profile.min_cruise_samples:
                    continue
                segment = altitude.iloc[start:stop]
                if segment.std(ddof=0) > profile.max_cruise_altitude_std:
                    continue
                valid_runs.append((start, stop))

    if not valid_runs:
        return pd.Series(False, index=cycle_df.index)

    start, stop = max(valid_runs, key=lambda run: run[1] - run[0])
    mask = np.zeros(len(cycle_df), dtype=bool)
    mask[start:stop] = True
    return pd.Series(mask, index=cycle_df.index)


def interval_from_mask(cycle_df: pd.DataFrame, mask: pd.Series) -> tuple[int | None, int | None]:
    """Convert a per-sample mask into inclusive cycle-local interval endpoints."""

    if not mask.any():
        return None, None
    cruise_df = cycle_df.loc[mask]
    return int(cruise_df["sample"].min()), int(cruise_df["sample"].max())


def filter_to_common_altitude_cruise(
    df: pd.DataFrame,
    profile: CommonAltitudeProfile = DEFAULT_PROFILE,
) -> pd.DataFrame:
    """Return rows inside the accepted common-altitude cruising period."""

    cruise_mask = pd.Series(False, index=df.index)
    for _, cycle_df in df.groupby(["unit", "cycle"], sort=False):
        cruise_mask.loc[cycle_df.index] = detect_common_altitude_mask(cycle_df, profile=profile)
    return df[cruise_mask].copy()
