#!/bin/bash
set -e

# =====================================================
# Distributed Configuration
# =====================================================

MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-29500}

export CUDA_VISIBLE_DEVICES=0,1
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# =====================================================
# Model Configuration
# =====================================================

MODEL="Qwen/Qwen2.5-VL-7B-Instruct"
ENTRY_FILE="qwenvl/train/train_qwen.py"

# =====================================================
# Dataset Configuration
# =====================================================

DATASET="machine_opening"

# =====================================================
# Output Directory
# =====================================================

OUTPUT_DIR="/kaggle/working/qwen_finetuned_output"

mkdir -p "${OUTPUT_DIR}"

# =====================================================
# Launch Distributed Training
# =====================================================

torchrun \
 --standalone \
 --nproc_per_node=2 \
 ${ENTRY_FILE} \
 \
 --model_name_or_path ${MODEL} \
 --dataset_use ${DATASET} \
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
 --output_dir ${OUTPUT_DIR} \
 \
 --num_train_epochs 3 \
 \
 --per_device_train_batch_size 1 \
 --gradient_accumulation_steps 4 \
 \
 --learning_rate 2e-4 \
 --weight_decay 0 \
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
 --max_pixels 12544