# CruiseBench and CPM-N-CMAPSS Full Accelerate/TensorBoard Package

This branch contains the full CruiseBench training stack for CruiseBench and
CPM-N-CMAPSS (Cruising-Period Mask for N-CMAPSS). It targets the main benchmark
setting:

```text
CruiseBench-eta5-W256-S10
```

Compared with `main`, this branch adds:

- Hugging Face Accelerate launch support;
- TensorBoard run logging;
- generated Accelerate config files for grid runs.

Use `main` when you want the minimum plain-PyTorch deployment without
Accelerate or TensorBoard. Use this branch when you want the paper-facing
TensorBoard workflow or multi-process/multi-GPU execution.

Raw N-CMAPSS HDF5 files are not redistributed. Users must obtain the official
N-CMAPSS files separately and place them in the local `database/` directory.

## Repository Contents

```text
.
|-- main.py                         # Accelerate training and evaluation entry point
|-- tracker.py                      # TensorBoard tracker used by Accelerate
|-- data_load.py                    # Mask-aware N-CMAPSS window loader
|-- data_set.py                     # Torch dataset for pre-built windows
|-- models/                         # LSTM, GRU, TCN, and TSMixer baselines
|-- scripts/                        # Accelerate launchers for W256-S10 eta grids
|-- tools/cruise_mask/              # common_altitude method, exporter, and inspector
|-- dataset/cruise_mask/            # Released CPM-N-CMAPSS mask HDF5
|-- reports/cruise_mask_common_altitude/
`-- requirements.txt
```

The release keeps the common-altitude method used to generate CPM-N-CMAPSS and
the four baseline models used by the benchmark. It does not redistribute raw
N-CMAPSS arrays, training logs, checkpoints, or generated report CSV files.

## Environment

Conda is the recommended environment manager.

```bash
conda create -n cruisebench-full python=3.10
conda activate cruisebench-full
python -m pip install -r requirements.txt
```

Install the PyTorch build that matches your CPU or CUDA platform if the default
package selected by `pip` is not appropriate for your machine. For GPU runs,
verify the CUDA build before launching the grid:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Data Placement

Place official N-CMAPSS HDF5 files under `database/`:

```text
database/N-CMAPSS_DS01-005.h5
database/N-CMAPSS_DS02-006.h5
database/N-CMAPSS_DS03-012.h5
database/N-CMAPSS_DS04.h5
database/N-CMAPSS_DS05.h5
database/N-CMAPSS_DS06.h5
database/N-CMAPSS_DS07.h5
database/N-CMAPSS_DS08a-009.h5
database/N-CMAPSS_DS08c-008.h5
```

`database/` is ignored by Git and should remain local. The repository includes
only the derived interval artifact:

```text
dataset/cruise_mask/common_altitude_cruise_mask.h5
```

## Released CPM-N-CMAPSS Mask

The released CPM-N-CMAPSS mask was generated with the fixed `common_altitude`
cruising-period method. It contains:

| Quantity | Value |
| :--- | ---: |
| Cycle rows | 7,473 |
| Accepted cruising-period cycles | 7,053 |
| Cycle acceptance ratio | 0.944 |
| Accepted cruise samples | 18,922,924 |
| Total source samples represented by mask rows | 69,900,301 |
| Accepted sample ratio | 0.271 |

Each accepted entry stores inclusive cycle-local `start_sample` and
`end_sample` indices. The loader expands those intervals against the official
HDF5 rows and then creates windows inside each unit/cycle only. The loader does
not remove development units based on `RUL == 99`.

## Main Benchmark Setting

The default launchers target `CruiseBench-eta5-W256-S10`:

| Item | Value |
| :--- | :--- |
| Datasets | DS01-005, DS02-006, DS03-012, DS04, DS05, DS06, DS07, DS08a-009, DS08c-008 |
| Cruise-mask artifact | CPM-N-CMAPSS, `dataset/cruise_mask/common_altitude_cruise_mask.h5` |
| Input feature groups | `W` and `X_s` |
| Excluded feature groups | `X_v`, `theta`, and auxiliary metadata from `A` |
| Window size | 256 native-resolution samples |
| Window stride | 10 samples |
| RUL-cap threshold | eta=5% |
| eta=5% caps | 38, 34, 34, 43, 38, 41, 39, 34, 28 |
| Optimizer | Adam |
| Effective weight decay | 0 for the default Adam setting |
| Learning rate | `3e-4` |
| Scheduler | None |
| Epochs | 50 |
| Batch sizes | 512 train, 512 test |
| Repeats | Five random-seed repeats in the grid script |

## Train One Baseline

Run from the repository root after activating the conda environment:

```bash
accelerate launch main.py \
  --data_folder database \
  --dataset_choice 0 \
  --cruise_mask_path dataset/cruise_mask/common_altitude_cruise_mask.h5 \
  --window_size 256 \
  --stride 10 \
  --max_rul 38 \
  --model_name LSTM \
  --all_channels 18 \
  --pred_len 1 \
  --num_epochs 50 \
  --train_batch_size 512 \
  --test_batch_size 512 \
  --learning_rate 3e-4 \
  --seed -1 \
  --optimizer_name Adam \
  --scheduler_name None \
  --run_name LSTM_DS01_005_eta5_demo \
  --logging_dir logs
```

TensorBoard event files are written under:

```text
logs/<run_name>/
```

Start TensorBoard with:

```bash
tensorboard --logdir logs
```

TensorBoard scalars include:

```text
<dataset>_train_loss
<dataset>_test_rmse
<dataset>_test_saxena_score
```

## Run the eta=5% Grid

The main grid launcher runs four models, nine datasets, and five repeats:

```bash
bash scripts/run_eta5_baselines.sh
```

For a quick smoke test:

```bash
RUNS_PER_MODEL=1 NUM_EPOCHS=1 MODELS="LSTM" DATASET_CHOICES="0" bash scripts/run_eta5_baselines.sh
```

The launcher writes an Accelerate config file to:

```text
accelerate-config/default_config.yaml
```

Portable defaults are one process and no mixed precision:

```text
ACCELERATE_DISTRIBUTED_TYPE=NO
ACCELERATE_NUM_PROCESSES=1
ACCELERATE_MIXED_PRECISION=no
```

For a three-GPU run similar to the original workstation setup:

```bash
ACCELERATE_DISTRIBUTED_TYPE=MULTI_GPU \
ACCELERATE_GPU_IDS=0,1,2 \
ACCELERATE_NUM_PROCESSES=3 \
bash scripts/run_eta5_baselines.sh
```

Useful overrides:

```bash
ACCELERATE_USE_CPU=true bash scripts/run_eta5_baselines.sh
SEEDS="1 2 3 4 5" bash scripts/run_eta5_baselines.sh
MODELS="TCN TSMixer" DATASET_CHOICES="0 3 7" bash scripts/run_eta5_baselines.sh
```

The eta=0% and eta=10% cap settings are also available:

```bash
bash scripts/run_eta0_baselines.sh
bash scripts/run_eta10_baselines.sh
```

They use the same W256-S10 windowing and model hyperparameters, changing only
the dataset-wise RUL caps.

## Regenerate the Mask

Run from this directory after placing official HDF5 files in `database/`:

```bash
python tools/cruise_mask/export_mask.py \
  --dataset-dir database \
  --split both \
  --output dataset/cruise_mask/common_altitude_cruise_mask.h5
```

The exporter writes derived interval metadata and common-altitude method
parameters only.

## Inspect the Mask

```bash
python tools/cruise_mask/inspect_mask_gui.py --dataset-dir database
```

Windows PowerShell users can also run:

```powershell
.\tools\cruise_mask\run_mask_inspector.ps1
```

The GUI recomputes the common-altitude cruising period for the selected cycle,
overlays it on altitude, and can save visual inspection figures.

## Write Mask Reports

```bash
python tools/cruise_mask/mask_report.py \
  --dataset-dir database \
  --split both \
  --output-dir reports/cruise_mask_common_altitude
```

The report CSV files are generated artifacts and are not required for training.

## Implementation Notes

- Predictive inputs are `W + X_s`, giving `--all_channels 18`.
- `Fc`, `unit`, `cycle`, `sample`, and `hs` are auxiliary metadata for grouping,
  filtering, or offline setting design, not model inputs.
- Sliding windows never cross unit/cycle boundaries.
- This branch records run arguments and model summaries in TensorBoard text
  panels, including local data paths. Scrub logs before publishing them if
  those paths are private.
- The `main` branch is the minimum deployment branch without Accelerate or
  TensorBoard.
