#!/usr/bin/env bash
set -euo pipefail

# Launch the full Accelerate/TensorBoard CruiseBench W256-S10 baseline grid.
# Defaults target CruiseBench-eta5-W256-S10 with five random-seed repeats.

ETA_PERCENT="${ETA_PERCENT:-${1:-5}}"
if [[ $# -gt 0 ]]; then
  shift
fi

case "${ETA_PERCENT}" in
  0)
    ETA_LABEL="eta0"
    MAX_RUL_CAPS=(46 41 41 52 46 50 47 40 33)
    ;;
  5)
    ETA_LABEL="eta5"
    MAX_RUL_CAPS=(38 34 34 43 38 41 39 34 28)
    ;;
  10)
    ETA_LABEL="eta10"
    MAX_RUL_CAPS=(34 31 31 38 34 37 35 30 25)
    ;;
  *)
    echo "ETA_PERCENT must be one of: 0, 5, 10" >&2
    exit 2
    ;;
esac

WORK_DIR="${WORK_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
DATA_FOLDER="${DATA_FOLDER:-${WORK_DIR}/database}"
MASK_PATH="${MASK_PATH:-${WORK_DIR}/dataset/cruise_mask/common_altitude_cruise_mask.h5}"
LOG_DIR="${LOG_DIR:-${WORK_DIR}/logs/${ETA_LABEL}}"
CONFIG_DIR="${CONFIG_DIR:-${WORK_DIR}/accelerate-config}"
CONFIG_FILE="${CONFIG_FILE:-${CONFIG_DIR}/default_config.yaml}"

WINDOW_SIZE="${WINDOW_SIZE:-256}"
STRIDE="${STRIDE:-10}"
SEED="${SEED:--1}"
SEEDS="${SEEDS:-}"
RUNS_PER_MODEL="${RUNS_PER_MODEL:-5}"
NUM_EPOCHS="${NUM_EPOCHS:-50}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-512}"
TEST_BATCH_SIZE="${TEST_BATCH_SIZE:-512}"
LEARNING_RATE="${LEARNING_RATE:-3e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
NUM_WORKERS="${NUM_WORKERS:-2}"

ALL_CHANNELS="${ALL_CHANNELS:-18}"
PRED_LEN="${PRED_LEN:-1}"

RNN_HIDDEN_DIM="${RNN_HIDDEN_DIM:-32}"
RNN_LAYERS="${RNN_LAYERS:-2}"
RNN_DROPOUT="${RNN_DROPOUT:-0.1}"
TCN_HIDDEN_DIM="${TCN_HIDDEN_DIM:-32}"
TCN_LAYERS="${TCN_LAYERS:-2}"
TCN_KERNEL_SIZE="${TCN_KERNEL_SIZE:-3}"
TCN_DROPOUT="${TCN_DROPOUT:-0.1}"
TSMIXER_LAYERS="${TSMIXER_LAYERS:-2}"
TSMIXER_EMBED_DIM="${TSMIXER_EMBED_DIM:-36}"
TSMIXER_DROPOUT="${TSMIXER_DROPOUT:-0.1}"
PARAM_INIT_METHOD="${PARAM_INIT_METHOD:-default}"

OPTIMIZER_NAME="${OPTIMIZER_NAME:-Adam}"
SCHEDULER_NAME="${SCHEDULER_NAME:-None}"
WARMUP_EPOCHS="${WARMUP_EPOCHS:-5}"
MIN_LR="${MIN_LR:-1e-5}"

# Safe portable defaults: one process and no mixed precision. Override these
# for multi-GPU reproduction, for example:
# ACCELERATE_DISTRIBUTED_TYPE=MULTI_GPU ACCELERATE_GPU_IDS=0,1,2 ACCELERATE_NUM_PROCESSES=3 bash scripts/run_eta5_baselines.sh
ACCELERATE_DISTRIBUTED_TYPE="${ACCELERATE_DISTRIBUTED_TYPE:-NO}"
ACCELERATE_GPU_IDS="${ACCELERATE_GPU_IDS:-0}"
ACCELERATE_NUM_PROCESSES="${ACCELERATE_NUM_PROCESSES:-1}"
ACCELERATE_MIXED_PRECISION="${ACCELERATE_MIXED_PRECISION:-no}"
ACCELERATE_DYNAMO_BACKEND="${ACCELERATE_DYNAMO_BACKEND:-NO}"
ACCELERATE_USE_CPU="${ACCELERATE_USE_CPU:-false}"
ACCELERATE_MAIN_PROCESS_PORT="${ACCELERATE_MAIN_PROCESS_PORT:-null}"

MODELS="${MODELS:-LSTM GRU TCN TSMixer}"
DATASET_CHOICES="${DATASET_CHOICES:-0 1 2 3 4 5 6 7 8}"
read -r -a SELECTED_MODELS <<< "${MODELS}"
read -r -a SELECTED_DATASET_CHOICES <<< "${DATASET_CHOICES}"

if [[ -n "${SEEDS}" ]]; then
  read -r -a RUN_SEEDS <<< "${SEEDS}"
  RUNS_PER_MODEL="${#RUN_SEEDS[@]}"
fi

DATASET_LABELS=(DS01-005 DS02-006 DS03-012 DS04 DS05 DS06 DS07 DS08a-009 DS08c-008)

mkdir -p "${LOG_DIR}"
mkdir -p "${CONFIG_DIR}"

cat > "${CONFIG_FILE}" <<EOF
compute_environment: LOCAL_MACHINE
distributed_type: "${ACCELERATE_DISTRIBUTED_TYPE}"
downcast_bf16: 'no'
gpu_ids: '${ACCELERATE_GPU_IDS}'
machine_rank: 0
main_process_ip: null
main_process_port: ${ACCELERATE_MAIN_PROCESS_PORT}
main_training_function: main
mixed_precision: '${ACCELERATE_MIXED_PRECISION}'
num_machines: 1
num_processes: ${ACCELERATE_NUM_PROCESSES}
rdzv_backend: static
same_network: true
tpu_use_cluster: false
tpu_use_sudo: false
use_cpu: ${ACCELERATE_USE_CPU}
dynamo_backend: '${ACCELERATE_DYNAMO_BACKEND}'
EOF

echo "CruiseBench setting: ${ETA_LABEL}, W${WINDOW_SIZE}, S${STRIDE}"
echo "Runs per model/dataset: ${RUNS_PER_MODEL}"
echo "Accelerate config written to ${CONFIG_FILE}:"
cat "${CONFIG_FILE}"
echo "---------------------------------"

for run_idx in $(seq 1 "${RUNS_PER_MODEL}"); do
  run_seed="${SEED}"
  if [[ -n "${SEEDS}" ]]; then
    run_seed="${RUN_SEEDS[$((run_idx - 1))]}"
  fi

  for model in "${SELECTED_MODELS[@]}"; do
    for dataset_choice in "${SELECTED_DATASET_CHOICES[@]}"; do
      dataset_label="${DATASET_LABELS[$dataset_choice]}"
      max_rul="${MAX_RUL_CAPS[$dataset_choice]}"
      seed_label="seed${run_seed}"
      if [[ "${run_seed}" == "-1" ]]; then
        seed_label="seedrandom"
      fi
      run_name="${model}_${dataset_label}_W${WINDOW_SIZE}_S${STRIDE}_${ETA_LABEL}_run${run_idx}_${seed_label}_$(date +%Y%m%d_%H%M%S)"

      echo "====================================================="
      echo "Running: repeat=${run_idx}/${RUNS_PER_MODEL}, eta=${ETA_PERCENT}, model=${model}, dataset=${dataset_label}, max_rul=${max_rul}"
      echo "====================================================="

      accelerate launch --config_file "${CONFIG_FILE}" \
        "${WORK_DIR}/main.py" \
        --data_folder "${DATA_FOLDER}" \
        --dataset_choice "${dataset_choice}" \
        --cruise_mask_path "${MASK_PATH}" \
        --window_size "${WINDOW_SIZE}" \
        --stride "${STRIDE}" \
        --max_rul "${max_rul}" \
        --model_name "${model}" \
        --all_channels "${ALL_CHANNELS}" \
        --pred_len "${PRED_LEN}" \
        --rnn_hidden_dim "${RNN_HIDDEN_DIM}" \
        --rnn_layers "${RNN_LAYERS}" \
        --rnn_dropout "${RNN_DROPOUT}" \
        --tcn_hidden_dim "${TCN_HIDDEN_DIM}" \
        --tcn_layers "${TCN_LAYERS}" \
        --tcn_kernel_size "${TCN_KERNEL_SIZE}" \
        --tcn_dropout "${TCN_DROPOUT}" \
        --tsmixer_layers "${TSMIXER_LAYERS}" \
        --tsmixer_embed_dim "${TSMIXER_EMBED_DIM}" \
        --tsmixer_dropout "${TSMIXER_DROPOUT}" \
        --param_init_method "${PARAM_INIT_METHOD}" \
        --num_epochs "${NUM_EPOCHS}" \
        --train_batch_size "${TRAIN_BATCH_SIZE}" \
        --test_batch_size "${TEST_BATCH_SIZE}" \
        --learning_rate "${LEARNING_RATE}" \
        --seed "${run_seed}" \
        --optimizer_name "${OPTIMIZER_NAME}" \
        --weight_decay "${WEIGHT_DECAY}" \
        --scheduler_name "${SCHEDULER_NAME}" \
        --warmup_epochs "${WARMUP_EPOCHS}" \
        --min_lr "${MIN_LR}" \
        --num_workers "${NUM_WORKERS}" \
        --run_name "${run_name}" \
        --logging_dir "${LOG_DIR}"
    done
  done
done
