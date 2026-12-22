#!/bin/bash
set -euo pipefail

# =====================================================
# KAGGLE T4 x2 - QWEN3-VL-4B QLORA TRAINING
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

MODEL="Qwen/Qwen3-VL-8B-Instruct"

ENTRY_FILE="qwenvl/train/train_qwen_stage1.py"

# -----------------------------------------------------
# Dataset Configuration
# -----------------------------------------------------

DATASET="machine_opening"

# -----------------------------------------------------
# Output Configuration
# -----------------------------------------------------

OUTPUT_DIR="/kaggle/working/qwen3_vl_8b_stage1_from_previous"

mkdir -p "${OUTPUT_DIR}"

# -----------------------------------------------------
# Training Mode
# -----------------------------------------------------

# SMOKE_TEST=1: Run 2 optimizer steps
# SMOKE_TEST=0: Run full training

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
echo "Qwen3-VL-8B QLoRA Training"
echo "========================================"

echo "Model: ${MODEL}"
echo "Dataset: ${DATASET}"
echo "Output: ${OUTPUT_DIR}"

echo "GPUs: 2 x Tesla T4"
echo "Quantization: 4-bit NF4"

echo "LoRA Rank: 8"
echo "LoRA Alpha: 16"

echo "Video Frames: 10"
echo "Video FPS: 1"

echo "Video Pixel Budget: 50176"
echo "Max Sequence Length: 2048"

echo "Batch Size per GPU: 1"
echo "Gradient Accumulation: 4"

echo "Smoke Test: ${SMOKE_TEST}"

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
    --lora_r 8 \
	# --lora_r 16 \
    --lora_alpha 16 \
	# --lora_alpha 32 \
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
    --warmup_steps 0 \
    --lr_scheduler_type cosine \
    --max_grad_norm 1.0 \
    \
    --logging_steps 1 \
    \
    --save_strategy steps \
    # --save_steps 100 \
    # --save_total_limit 2 \
	--save_steps 50 \
    --save_total_limit 6 \
    \
    --eval_strategy no \
    \
    --model_max_length 2048 \
	# --model_max_length 3072 \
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
    --video_min_frames 10 \
    --video_max_frames 10 \
	# --video_fps 2 \
    # --video_min_frames 16 \
    # --video_max_frames 16 \
    \
    --video_min_pixels 50176 \
    --video_max_pixels 50176 \
	# --video_min_pixels 75264 \
    # --video_max_pixels 75264 \
    \
    --min_pixels 50176 \
    --max_pixels 50176 \
	# --min_pixels 75264 \
    # --max_pixels 75264 \
    \
    --report_to none

echo ""
echo "========================================"
echo "Training completed successfully"
echo "Output: ${OUTPUT_DIR}"
echo "========================================"