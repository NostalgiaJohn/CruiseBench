# Common-Altitude Cruising-Period Tools

This directory contains the CPM-N-CMAPSS cruising-period mask workflow used by
the public CruiseBench release. Only the `common_altitude` method is included.

## Files

```text
common_altitude.py     # Method and N-CMAPSS altitude-loading helpers
export_mask.py         # Export cycle-local cruising-period intervals to HDF5
mask_report.py         # Write per-cycle CSV summaries for inspection
inspect_mask_gui.py    # CustomTkinter GUI for visual cycle inspection
```

## Generate the Mask

Run from the `opensource/` directory after placing official N-CMAPSS files in
`database/`:

```bash
python tools/cruise_mask/export_mask.py \
  --dataset-dir database \
  --split both \
  --output dataset/cruise_mask/common_altitude_cruise_mask.h5
```

The exported HDF5 stores only derived interval metadata. Raw N-CMAPSS samples
are not copied into the mask file.

By default, the exporter processes DS01--DS07, DS08a, and DS08c when their
official HDF5 files are present. DS08d-010 is excluded from this
nine-subdataset CruiseBench release.

## Inspect the Method

```bash
python tools/cruise_mask/inspect_mask_gui.py --dataset-dir database
```

The GUI recomputes `common_altitude` for the selected unit/cycle, overlays the
accepted cruising period on altitude, and can save the current view as a PNG.

## Write CSV Reports

```bash
python tools/cruise_mask/mask_report.py \
  --dataset-dir database \
  --split both \
  --output-dir reports/cruise_mask_common_altitude
```

Reports are useful for checking accepted cycle counts, accepted sample ratios,
and flight-class coverage before training models.
