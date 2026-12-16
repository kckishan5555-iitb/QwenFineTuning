# Adapted from FastChat / Stanford Alpaca training code.
# Original copyright:
# Copyright 2023 Rohan Taori, Ishaan Gulrajani,
# Tianyi Zhang, Yann Dubois, Xuechen Li.
#
# Licensed under the Apache License, Version 2.0.
# http://www.apache.org/licenses/LICENSE-2.0

import os
import sys
import re
import logging
from pathlib import Path

import torch
import transformers
import bitsandbytes as bnb

from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    Qwen3VLForConditionalGeneration,
    AutoProcessor,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
)

from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
)

# =====================================================
# PROJECT IMPORTS
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from qwenvl.data.data_processor import (
    make_supervised_data_module,
)

from qwenvl.train.argument import (
    ModelArguments,
    DataArguments,
    TrainingArguments,
)

logging.basicConfig(level=logging.WARNING)


# =====================================================
# DISTRIBUTED UTILITIES
# =====================================================

def get_rank():
    return int(os.environ.get("RANK", "0"))


def get_local_rank():
    return int(os.environ.get("LOCAL_RANK", "0"))


def rank0_print(*args):
    if get_rank() == 0:
        print(*args, flush=True)


def print_gpu_memory(stage):

    gpu = torch.cuda.current_device()

    allocated = torch.cuda.memory_allocated(gpu) / 1024**3
    reserved = torch.cuda.memory_reserved(gpu) / 1024**3
    peak = torch.cuda.max_memory_allocated(gpu) / 1024**3

    print(
        f"[Rank {get_rank()}] {stage}\n"
        f"GPU: {gpu}\n"
        f"Allocated: {allocated:.2f} GiB\n"
        f"Reserved: {reserved:.2f} GiB\n"
        f"Peak: {peak:.2f} GiB\n",
        flush=True,
    )


# =====================================================
# 4-BIT QUANTIZATION CONFIGURATION
# =====================================================

def get_4bit_config():

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )


# =====================================================
# VERIFY QUANTIZATION
# =====================================================

def verify_quantization(model):

    quantized_layers = []

    for name, module in model.named_modules():

        if isinstance(module, bnb.nn.Linear4bit):
            quantized_layers.append(name)

    rank0_print(
        "\n========== QUANTIZATION VERIFICATION =========="
    )

    rank0_print(
        "Quantized Linear4bit layers:",
        len(quantized_layers),
    )

    if not quantized_layers:
        raise RuntimeError(
            "No 4-bit quantized layers found."
        )

    rank0_print(
        "Example quantized layers:",
        quantized_layers[:5],
    )

    rank0_print(
        "===============================================\n"
    )


# =====================================================
# SELECT LANGUAGE AND VISION LORA TARGETS
# =====================================================

def find_lora_targets(model, vision_last_n=4):

    language_targets = []
    vision_targets = []

    # Supports both standard and quantized linear layers.
    linear_types = (
        torch.nn.Linear,
        bnb.nn.Linear4bit,
        bnb.nn.Linear8bitLt,
    )

    # ---------------------------------------------
    # LANGUAGE ATTENTION TARGETS
    # ---------------------------------------------

    language_suffixes = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
    )

    for name, module in model.named_modules():

        if not isinstance(module, linear_types):
            continue

        if name.startswith("model.layers."):

            if name.endswith(language_suffixes):
                language_targets.append(name)

    # ---------------------------------------------
    # VISION ATTENTION TARGETS
    # ---------------------------------------------

    # vision_blocks = model.visual.blocks
    vision_blocks = model.model.visual.blocks

    total_blocks = len(vision_blocks)

    start_block = max(
        0,
        total_blocks - vision_last_n,
    )

    selected_blocks = list(
        range(start_block, total_blocks)
    )

    for name, module in model.named_modules():

        if not isinstance(module, linear_types):
            continue

        match = re.match(
            r"^visual\.blocks\.(\d+)\.attn\.(qkv|proj)$",
            name,
        )

        if match is None:
            continue

        block_index = int(match.group(1))

        if block_index in selected_blocks:
            vision_targets.append(name)

    # ---------------------------------------------
    # VALIDATION
    # ---------------------------------------------

    rank0_print(
        "\n========== LORA TARGET VERIFICATION =========="
    )

    rank0_print(
        "Total vision blocks:",
        total_blocks,
    )

    rank0_print(
        "Selected vision blocks:",
        selected_blocks,
    )

    rank0_print(
        "Language targets:",
        len(language_targets),
    )

    rank0_print(
        "Vision targets:",
        len(vision_targets),
    )

    if not language_targets:
        raise RuntimeError(
            "No language attention targets found."
        )

    if not vision_targets:
        raise RuntimeError(
            "No vision attention targets found. "
            "Inspect model.visual.named_modules()."
        )

    rank0_print(
        "Example language targets:",
        language_targets[:4],
    )

    rank0_print(
        "Example vision targets:",
        vision_targets[:4],
    )

    rank0_print(
        "==============================================\n"
    )

    return language_targets + vision_targets


# =====================================================
# CONFIGURE LANGUAGE + VISION QLORA
# =====================================================

def configure_lora(model, training_args):

    rank0_print(
        "\nPreparing 4-bit model for QLoRA..."
    )

    # Prepare quantized model for adapter training.
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=(
            training_args.gradient_checkpointing
        ),
        gradient_checkpointing_kwargs={
            "use_reentrant": False
        },
    )

    # Find target modules after quantization.
    target_modules = find_lora_targets(
        model,
        vision_last_n=4,
    )

    # ---------------------------------------------
    # LORA CONFIGURATION
    # ---------------------------------------------

    lora_config = LoraConfig(
        r=training_args.lora_r,
        lora_alpha=training_args.lora_alpha,
        lora_dropout=training_args.lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )

    # Attach adapters.
    model = get_peft_model(
        model,
        lora_config,
    )

    # ---------------------------------------------
    # VERIFY TRAINABLE PARAMETERS
    # ---------------------------------------------

    if get_rank() == 0:

        print(
            "\n========== TRAINABLE PARAMETERS =========="
        )

        model.print_trainable_parameters()

        language_count = 0
        vision_count = 0

        for name, parameter in model.named_parameters():

            if not parameter.requires_grad:
                continue

            if "visual.blocks." in name:
                vision_count += parameter.numel()

            elif "model.layers." in name:
                language_count += parameter.numel()

        print(
            "Language LoRA parameters:",
            f"{language_count:,}",
        )

        print(
            "Vision LoRA parameters:",
            f"{vision_count:,}",
        )

        if language_count == 0:
            raise RuntimeError(
                "Language LoRA parameters are not trainable."
            )

        if vision_count == 0:
            raise RuntimeError(
                "Vision LoRA parameters are not trainable."
            )

        print(
            "==========================================\n"
        )

    return model


# =====================================================
# LOSS-ONLY FORWARD OUTPUT
# =====================================================

class LossOnlyTrainer(Trainer):

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        num_items_in_batch=None,
    ):

        outputs = model(**inputs)

        loss = outputs.loss

        if loss is None:
            raise RuntimeError(
                "Model returned no training loss."
            )

        if return_outputs:
            return loss, {"loss": loss}

        return loss


# =====================================================
# MAIN TRAINING FUNCTION
# =====================================================

def train(attn_implementation="sdpa"):

    parser = transformers.HfArgumentParser(
        (
            ModelArguments,
            DataArguments,
            TrainingArguments,
        )
    )

    (
        model_args,
        data_args,
        training_args,
    ) = parser.parse_args_into_dataclasses()

    # ---------------------------------------------
    # GPU CONFIGURATION
    # ---------------------------------------------

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required."
        )

    local_rank = get_local_rank()

    torch.cuda.set_device(local_rank)

    print(
        f"[Rank {get_rank()}] "
        f"GPU {local_rank}: "
        f"{torch.cuda.get_device_name(local_rank)}",
        flush=True,
    )

    os.makedirs(
        training_args.output_dir,
        exist_ok=True,
    )

    # ---------------------------------------------
    # MODEL CONFIGURATION
    # ---------------------------------------------

    model_id = model_args.model_name_or_path

    # if "qwen2.5-vl" not in model_id.lower():
        # raise ValueError(
            # "This training script is configured "
            # "for Qwen2.5-VL models."
        # )

    model_id = model_args.model_name_or_path
    model_id_lower = model_id.lower()

    if "qwen3-vl" in model_id_lower:

        model_class = Qwen3VLForConditionalGeneration
        data_args.model_type = "qwen3vl"

        rank0_print("Selected Qwen3-VL architecture")

    elif "qwen2.5-vl" in model_id_lower:

        model_class = Qwen2_5_VLForConditionalGeneration
        data_args.model_type = "qwen2.5vl"

        rank0_print("Selected Qwen2.5-VL architecture")

    else:
        raise ValueError(
            f"Unsupported model: {model_id}"
        )
    

    # data_args.model_type = "qwen2.5vl"

    rank0_print(
        "\nLoading model:",
        model_id,
    )

    # ---------------------------------------------
    # LOAD QUANTIZED MODEL
    # ---------------------------------------------

    # model = (
        # Qwen2_5_VLForConditionalGeneration
        # .from_pretrained(
            # model_id,
            # cache_dir=training_args.cache_dir,
            # quantization_config=get_4bit_config(),
            # dtype=torch.float16,
            # device_map={"": local_rank},
            # attn_implementation=attn_implementation,
        # )
    # )
    
    model = model_class.from_pretrained(
        model_id,
        cache_dir=training_args.cache_dir,
        attn_implementation=attn_implementation,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        ),
        dtype=torch.float16,
        device_map={"": local_rank},
    )

    print_gpu_memory(
        "After model loading"
    )

    # ---------------------------------------------
    # VERIFY 4-BIT MODEL
    # ---------------------------------------------

    verify_quantization(model)

    # ---------------------------------------------
    # PROCESSOR
    # ---------------------------------------------

    processor = AutoProcessor.from_pretrained(
        model_id,
        use_fast=False,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=False,
    )

    # ---------------------------------------------
    # GRADIENT CHECKPOINTING
    # ---------------------------------------------

    if training_args.gradient_checkpointing:
        model.config.use_cache = False

    # ---------------------------------------------
    # APPLY QLORA
    # ---------------------------------------------

    if not training_args.lora_enable:
        raise ValueError(
            "This script requires --lora_enable True."
        )

    model = configure_lora(
        model,
        training_args,
    )

    print_gpu_memory(
        "After LoRA initialization"
    )

    # ---------------------------------------------
    # DDP CONFIGURATION
    # ---------------------------------------------

    training_args.ddp_find_unused_parameters = False

    if training_args.gradient_checkpointing:
        training_args.gradient_checkpointing_kwargs = {
            "use_reentrant": False
        }

    # ---------------------------------------------
    # DATASET
    # ---------------------------------------------

    rank0_print(
        "\nPreparing training dataset..."
    )

    data_module = make_supervised_data_module(
        processor,
        data_args=data_args,
    )

    # ---------------------------------------------
    # TRAINER
    # ---------------------------------------------

    trainer = LossOnlyTrainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        **data_module,
    )

    # ---------------------------------------------
    # TRAINING
    # ---------------------------------------------

    checkpoints = list(
        Path(training_args.output_dir).glob(
            "checkpoint-*"
        )
    )

    rank0_print(
        "\nStarting training..."
    )

    trainer.train(
        resume_from_checkpoint=(
            True if checkpoints else None
        )
    )

    print_gpu_memory(
        "After training"
    )

    # ---------------------------------------------
    # SAVE LORA ADAPTER
    # ---------------------------------------------

    trainer.save_model(
        training_args.output_dir
    )

    trainer.save_state()

    if trainer.is_world_process_zero():

        processor.save_pretrained(
            training_args.output_dir
        )

        rank0_print(
            "\nTraining completed successfully."
        )

        rank0_print(
            "Output:",
            training_args.output_dir,
        )


# =====================================================
# ENTRY POINT
# =====================================================

if __name__ == "__main__":

    train(
        attn_implementation="sdpa"
    )