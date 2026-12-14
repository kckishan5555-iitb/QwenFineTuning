#!/bin/bash
set -euo pipefail

# =====================================================
# KAGGLE T4 x2 - QWEN2.5-VL-7B QLORA TRAINING
# =====================================================

# -----------------------------------------------------
# Distributed Configuration
# -----------------------------------------------------

export CUDA_VISIBLE_DEVICES=0,1
export OMP_NUM_THREADS=1

# Reduce CUDA memory fragmentation
export PYTORCH_ALLOC_CONF=expandable_segments:True

MASTER_PORT=${MASTER_PORT:-29500}

# -----------------------------------------------------
# Model Configuration
# -----------------------------------------------------

MODEL="Qwen/Qwen2.5-VL-7B-Instruct"

ENTRY_FILE="qwenvl/train/train_qwen.py"

# -----------------------------------------------------
# Dataset Configuration
# -----------------------------------------------------

DATASET="machine_opening"

# -----------------------------------------------------
# Output Configuration
# -----------------------------------------------------

OUTPUT_DIR="/kaggle/working/qwen_finetuned_output"

mkdir -p "${OUTPUT_DIR}"

# -----------------------------------------------------
# Training Mode
# -----------------------------------------------------

# Set to 1 for a short smoke test.
# Set to 0 for full training.

SMOKE_TEST=${SMOKE_TEST:-1}

if [ "${SMOKE_TEST}" = "1" ]; then
    MAX_STEPS=2
    echo "Running smoke test: 2 optimizer steps"
else
    MAX_STEPS=-1
    echo "Running full training: 3 epochs"
fi

# -----------------------------------------------------
# Training Information
# -----------------------------------------------------

echo "========================================"
echo "Qwen2.5-VL-7B QLoRA Training"
echo "========================================"

echo "Model: ${MODEL}"
echo "Dataset: ${DATASET}"
echo "Output: ${OUTPUT_DIR}"
echo "GPUs: 2 x Tesla T4"
echo "Frames: 8"
echo "Max sequence length: 1024"
echo "Smoke test: ${SMOKE_TEST}"

echo "========================================"

# -----------------------------------------------------
# Launch Distributed Training
# -----------------------------------------------------

torchrun \
    --standalone \
    --nnodes=1 \
    --nproc_per_node=2 \
    --master_port="${MASTER_PORT}" \
    "${ENTRY_FILE}" \
    \
    --model_name_or_path "${MODEL}" \
    --dataset_use "${DATASET}" \
    \
    --data_flatten False \
    --data_packing False \
    \
    --lora_enable True \
    --lora_r 16 \
    --lora_alpha 32 \
    --lora_dropout 0.05 \
    \
    --tune_mm_vision False \
    --tune_mm_mlp False \
    --tune_mm_llm True \
    \
    --output_dir "${OUTPUT_DIR}" \
    \
    --num_train_epochs 3 \
    --max_steps "${MAX_STEPS}" \
    \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 4 \
    \
    --learning_rate 2e-4 \
    --weight_decay 0 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type cosine \
    --max_grad_norm 1.0 \
    \
    --logging_steps 1 \
    \
    --save_strategy epoch \
    --save_total_limit 2 \
    \
    --eval_strategy no \
    \
    --model_max_length 1024 \
    \
    --gradient_checkpointing True \
    --gradient_checkpointing_kwargs '{"use_reentrant": false}' \
    \
    --ddp_find_unused_parameters False \
    \
    --fp16 True \
    --bf16 False \
    \
    --dataloader_num_workers 2 \
    \
    --video_fps 1 \
    --video_min_frames 8 \
    --video_max_frames 8 \
    \
    --video_min_pixels 12544 \
    --video_max_pixels 12544 \
    \
    --min_pixels 12544 \
    --max_pixels 12544 \
    \
    --report_to none

echo ""
echo "========================================"
echo "Training completed successfully"
echo "Output: ${OUTPUT_DIR}"
echo "========================================"