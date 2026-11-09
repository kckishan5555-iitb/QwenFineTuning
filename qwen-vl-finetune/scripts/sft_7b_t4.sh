#!/bin/bash

MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-29500}

MODEL=Qwen/Qwen2.5-VL-7B-Instruct

ENTRY_FILE=qwenvl/train/train_qwen.py

DATASET=machine_opening

OUTPUT_DIR=/content/drive/MyDrive/video_analytics_task/finetuning/qwen_output

torchrun \
 --nproc_per_node=1 \
 --master_addr=${MASTER_ADDR} \
 --master_port=${MASTER_PORT} \
 ${ENTRY_FILE} \
 --model_name_or_path ${MODEL} \
 --dataset_use ${DATASET} \
 --data_flatten False \
 --data_packing False \
 --lora_enable True \
 --lora_r 8 \
 --lora_alpha 16 \
 --lora_dropout 0.05 \
 --tune_mm_vision False \
 --tune_mm_mlp False \
 --tune_mm_llm False \
 --output_dir ${OUTPUT_DIR} \
 --num_train_epochs 1 \
 --per_device_train_batch_size 1 \
 --gradient_accumulation_steps 2 \
 --learning_rate 2e-4 \
 --weight_decay 0 \
 --logging_steps 1 \
 --save_strategy epoch \
 --eval_strategy no \
 --model_max_length 512 \
 --gradient_checkpointing True \
 --fp16 True \
 --bf16 False \
 --video_fps 1 \
 --video_min_frames 4 \
 --video_max_frames 4 \
 --video_min_pixels 12544 \
 --video_max_pixels 12544 \
 --min_pixels 12544 \
 --max_pixels 12544