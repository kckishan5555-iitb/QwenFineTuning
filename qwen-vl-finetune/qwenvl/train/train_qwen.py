# Adopted from https://github.com/lm-sys/FastChat.
# Adopted from tatsu-lab@stanford_alpaca.
#
# Copyright 2023 Rohan Taori, Ishaan Gulrajani,
# Tianyi Zhang, Yann Dubois, Xuechen Li
#
# Licensed under the Apache License, Version 2.0
# (the "License");
# you may not use this file except in compliance
# with the License.
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to
# in writing, software distributed under the License
# is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND.
#
# See the License for the specific language
# governing permissions and limitations under
# the License.


# =====================================================
# IMPORTS
# =====================================================

import os
import sys
import logging
import pathlib

from pathlib import Path

import torch
import transformers

from transformers import (
    BitsAndBytesConfig,
    Qwen2VLForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
    Qwen3VLForConditionalGeneration,
    Qwen3VLMoeForConditionalGeneration,
    AutoProcessor,
    Trainer,
)

from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
    prepare_model_for_kbit_training,
)


# =====================================================
# PROJECT PATH
# =====================================================

project_root = Path(__file__).resolve().parent.parent.parent

if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


from qwenvl.data.data_processor import (
    make_supervised_data_module,
)

from qwenvl.train.argument import (
    ModelArguments,
    DataArguments,
    TrainingArguments,
)


# =====================================================
# LOGGING
# =====================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# =====================================================
# DISTRIBUTED CONFIGURATION
# =====================================================

def get_distributed_info():

    rank = int(os.environ.get("RANK", "0"))

    local_rank = int(
        os.environ.get("LOCAL_RANK", "0")
    )

    world_size = int(
        os.environ.get("WORLD_SIZE", "1")
    )

    return rank, local_rank, world_size


def rank0_print(*args):

    rank, _, _ = get_distributed_info()

    if rank == 0:
        print(*args, flush=True)


def setup_cuda():

    rank, local_rank, world_size = (
        get_distributed_info()
    )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. "
            "Enable GPU acceleration in Kaggle."
        )

    gpu_count = torch.cuda.device_count()

    if local_rank >= gpu_count:
        raise RuntimeError(
            f"LOCAL_RANK={local_rank} but only "
            f"{gpu_count} visible GPUs exist."
        )

    torch.cuda.set_device(local_rank)

    device = torch.device(
        f"cuda:{local_rank}"
    )

    rank0_print(
        "\n========== DISTRIBUTED CONFIG =========="
    )

    rank0_print(
        f"World size: {world_size}"
    )

    rank0_print(
        f"Visible GPUs: {gpu_count}"
    )

    rank0_print(
        f"CUDA available: {torch.cuda.is_available()}"
    )

    rank0_print(
        "========================================\n"
    )

    print(
        f"[Rank {rank}] "
        f"Assigned GPU: {local_rank} | "
        f"{torch.cuda.get_device_name(local_rank)}",
        flush=True,
    )

    return device, local_rank


# =====================================================
# GPU MEMORY MONITORING
# =====================================================

def print_gpu_memory(stage):

    rank, local_rank, _ = get_distributed_info()

    if not torch.cuda.is_available():
        return

    allocated = (
        torch.cuda.memory_allocated(local_rank)
        / (1024 ** 3)
    )

    reserved = (
        torch.cuda.memory_reserved(local_rank)
        / (1024 ** 3)
    )

    peak = (
        torch.cuda.max_memory_allocated(local_rank)
        / (1024 ** 3)
    )

    print(
        f"\n[Rank {rank}] GPU Memory: {stage}\n"
        f"Allocated: {allocated:.2f} GiB\n"
        f"Reserved:  {reserved:.2f} GiB\n"
        f"Peak:      {peak:.2f} GiB\n",
        flush=True,
    )


# =====================================================
# QUANTIZATION CONFIGURATION
# =====================================================

def get_quantization_config():

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )


# =====================================================
# MODEL LOADING
# =====================================================

def load_model(
    model_args,
    data_args,
    training_args,
    attn_implementation,
    local_rank,
):

    model_name = (
        model_args.model_name_or_path.lower()
    )

    rank0_print(
        f"\nLoading model: "
        f"{model_args.model_name_or_path}"
    )

    # ---------------------------------------------
    # Qwen2.5-VL
    # ---------------------------------------------

    if "qwen2.5" in model_name:

        rank0_print(
            "Using Qwen2.5-VL model"
        )

        # Quantized model must be placed on the
        # GPU assigned to the current DDP process.

        device_map = {
            "": local_rank
        }

        quantization_config = (
            get_quantization_config()
            if training_args.lora_enable
            else None
        )

        model = (
            Qwen2_5_VLForConditionalGeneration
            .from_pretrained(
                model_args.model_name_or_path,
                cache_dir=training_args.cache_dir,
                attn_implementation=attn_implementation,
                quantization_config=quantization_config,
                dtype=torch.float16,
                device_map=device_map,
            )
        )

        data_args.model_type = "qwen2.5vl"

    # ---------------------------------------------
    # Qwen3-VL
    # ---------------------------------------------

    elif "qwen3" in model_name:

        model_basename = Path(
            model_args.model_name_or_path.rstrip("/")
        ).name.lower()

        if "moe" in model_basename or "a3b" in model_basename:

            model_class = (
                Qwen3VLMoeForConditionalGeneration
            )

        else:

            model_class = (
                Qwen3VLForConditionalGeneration
            )

        model = model_class.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            dtype=(
                torch.bfloat16
                if training_args.bf16
                else torch.float16
            ),
        )

        data_args.model_type = "qwen3vl"

    # ---------------------------------------------
    # Qwen2-VL
    # ---------------------------------------------

    else:

        model = (
            Qwen2VLForConditionalGeneration
            .from_pretrained(
                model_args.model_name_or_path,
                cache_dir=training_args.cache_dir,
                attn_implementation=attn_implementation,
                dtype=(
                    torch.bfloat16
                    if training_args.bf16
                    else torch.float16
                ),
            )
        )

        data_args.model_type = "qwen2vl"

    rank0_print(
        f"Initialized model class: "
        f"{model.__class__.__name__}"
    )

    return model


# =====================================================
# FREEZE / UNFREEZE MODEL COMPONENTS
# =====================================================

def set_model(model_args, model):

    # This function is used for non-LoRA training.

    for param in model.parameters():
        param.requires_grad = False

    if model_args.tune_mm_vision:

        for param in model.visual.parameters():
            param.requires_grad = True

    if model_args.tune_mm_mlp:

        for param in model.visual.merger.parameters():
            param.requires_grad = True

    if model_args.tune_mm_llm:

        language_model = getattr(
            model,
            "language_model",
            None,
        )

        if language_model is None:
            language_model = getattr(
                model,
                "model",
                None,
            )

        if language_model is None:
            raise RuntimeError(
                "Cannot identify language model module."
            )

        for param in language_model.parameters():
            param.requires_grad = True

        if hasattr(model, "lm_head"):
            for param in model.lm_head.parameters():
                param.requires_grad = True


# =====================================================
# LORA CONFIGURATION
# =====================================================

def configure_lora(model, training_args):

    rank0_print(
        "\n========== LORA CONFIGURATION =========="
    )

    # Prepare the 4-bit model for LoRA training.
    # This freezes base parameters and prepares
    # supported layers for gradient computation.

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=(
            training_args.gradient_checkpointing
        ),
    )

    lora_config = LoraConfig(
        r=training_args.lora_r or 16,
        lora_alpha=training_args.lora_alpha or 32,
        lora_dropout=(
            training_args.lora_dropout
            if training_args.lora_dropout is not None
            else 0.05
        ),
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
        ],
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )

    model = get_peft_model(
        model,
        lora_config,
    )

    rank0_print(
        "\n========== TRAINABLE PARAMETERS =========="
    )

    rank, _, _ = get_distributed_info()

    if rank == 0:

        model.print_trainable_parameters()

        trainable_params = sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )

        total_params = sum(
            p.numel()
            for p in model.parameters()
        )

        rank0_print(
            f"Trainable parameters: {trainable_params:,}"
        )

        rank0_print(
            f"Total parameters: {total_params:,}"
        )

        if trainable_params == 0:
            raise RuntimeError(
                "LoRA has zero trainable parameters."
            )

    rank0_print(
        "==========================================\n"
    )

    return model


# =====================================================
# SAVE MODEL
# =====================================================

def save_model(trainer, processor, output_dir):

    rank, _, _ = get_distributed_info()

    if rank == 0:
        logger.info(
            "Saving trained model to %s",
            output_dir,
        )

    # Trainer handles distributed save coordination.
    # For PEFT models, this saves adapter weights.

    trainer.save_model(output_dir)

    trainer.save_state()

    if trainer.is_world_process_zero():

        processor.save_pretrained(
            output_dir
        )

        logger.info(
            "Model and processor saved successfully."
        )


# =====================================================
# TRAINING
# =====================================================

def train(attn_implementation="sdpa"):

    # ---------------------------------------------
    # Parse Arguments
    # ---------------------------------------------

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
    # GPU Setup
    # ---------------------------------------------

    device, local_rank = setup_cuda()

    # ---------------------------------------------
    # Output Directory
    # ---------------------------------------------

    os.makedirs(
        training_args.output_dir,
        exist_ok=True,
    )

    # ---------------------------------------------
    # Model Loading
    # ---------------------------------------------

    model = load_model(
        model_args=model_args,
        data_args=data_args,
        training_args=training_args,
        attn_implementation=attn_implementation,
        local_rank=local_rank,
    )

    print_gpu_memory(
        "After Model Loading"
    )

    # ---------------------------------------------
    # Processor
    # ---------------------------------------------

    processor = AutoProcessor.from_pretrained(
        model_args.model_name_or_path,
        use_fast=False,
    )

    # ---------------------------------------------
    # Tokenizer
    # ---------------------------------------------

    tokenizer = (
        transformers.AutoTokenizer.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            model_max_length=(
                training_args.model_max_length
            ),
            padding_side="right",
            use_fast=False,
        )
    )

    # ---------------------------------------------
    # Gradient Checkpointing
    # ---------------------------------------------

    if training_args.gradient_checkpointing:

        model.config.use_cache = False

        rank0_print(
            "Gradient checkpointing enabled."
        )

    # ---------------------------------------------
    # LoRA / Standard Training
    # ---------------------------------------------

    if training_args.lora_enable:

        model = configure_lora(
            model,
            training_args,
        )

    else:

        set_model(
            model_args,
            model,
        )

        if training_args.gradient_checkpointing:

            if hasattr(
                model,
                "enable_input_require_grads",
            ):
                model.enable_input_require_grads()

    print_gpu_memory(
        "After LoRA Initialization"
    )

    # ---------------------------------------------
    # Dataset
    # ---------------------------------------------

    rank0_print(
        "\nPreparing training dataset..."
    )

    data_module = make_supervised_data_module(
        processor,
        data_args=data_args,
    )

    rank0_print(
        "Dataset preparation completed."
    )

    # ---------------------------------------------
    # Trainer
    # ---------------------------------------------

    trainer = Trainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        **data_module,
    )

    # ---------------------------------------------
    # Resume Check
    # ---------------------------------------------

    checkpoint_dirs = list(
        pathlib.Path(
            training_args.output_dir
        ).glob("checkpoint-*")
    )

    if checkpoint_dirs:

        rank0_print(
            "\nCheckpoint found. Resuming training."
        )

        trainer.train(
            resume_from_checkpoint=True
        )

    else:

        rank0_print(
            "\nStarting training from beginning."
        )

        trainer.train()

    # ---------------------------------------------
    # Final GPU Memory
    # ---------------------------------------------

    print_gpu_memory(
        "After Training"
    )

    # ---------------------------------------------
    # Save
    # ---------------------------------------------

    save_model(
        trainer=trainer,
        processor=processor,
        output_dir=training_args.output_dir,
    )

    rank0_print(
        "\n========== TRAINING COMPLETED =========="
    )


# =====================================================
# ENTRY POINT
# =====================================================

if __name__ == "__main__":

    train(
        attn_implementation="sdpa"
    )