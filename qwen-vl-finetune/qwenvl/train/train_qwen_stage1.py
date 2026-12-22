# Adapted from FastChat / Stanford Alpaca
# Copyright 2023 Rohan Taori et al.
# Licensed under the Apache License, Version 2.0.
#
# Stage 1: Qwen3-VL-8B visual perception fine-tuning
# Approach B: Continue training from previously fine-tuned LoRA.
#
# Dataset: train_stage1.json
# Tasks: Timeline detection + temporal understanding
# Hardware: Kaggle T4 x2, 4-bit NF4 QLoRA

import logging
import os
import sys
from pathlib import Path
from types import MethodType

import torch
import transformers

from peft import (
    PeftModel,
    prepare_model_for_kbit_training,
)

from transformers import (
    AutoProcessor,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    Qwen3VLForConditionalGeneration,
)

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwenvl.data.data_processor import make_supervised_data_module
from qwenvl.train.argument import (
    ModelArguments,
    DataArguments,
    TrainingArguments,
)


# ============================================================
# PREVIOUSLY FINE-TUNED ADAPTER
# ============================================================

PREVIOUS_ADAPTER_PATH = (
    "/kaggle/input/models/kishanchouhan55iitb/"
    "qwen3-vl-8b-10frames/pytorch/default/1"
)


# ============================================================
# DISTRIBUTED HELPERS
# ============================================================

def rank():
    return int(os.environ.get("RANK", "0"))


def local_rank():
    return int(os.environ.get("LOCAL_RANK", "0"))


def say(*args):
    if rank() == 0:
        print(*args, flush=True)


def gpu_memory(stage):
    if not torch.cuda.is_available():
        return

    i = torch.cuda.current_device()

    print(
        f"[rank {rank()}] {stage}: "
        f"allocated={torch.cuda.memory_allocated(i)/2**30:.2f} GiB, "
        f"reserved={torch.cuda.memory_reserved(i)/2**30:.2f} GiB, "
        f"peak={torch.cuda.max_memory_allocated(i)/2**30:.2f} GiB",
        flush=True,
    )


# ============================================================
# LOAD PREVIOUSLY TRAINED LORA
# ============================================================

def configure_stage1_lora(model, training_args):

    say("Preparing 4-bit model for continued QLoRA...")

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=training_args.gradient_checkpointing,
        gradient_checkpointing_kwargs={
            "use_reentrant": False
        },
    )

    adapter_path = Path(PREVIOUS_ADAPTER_PATH)

    if not adapter_path.exists():
        raise FileNotFoundError(
            f"Previous adapter not found: {adapter_path}"
        )

    if not (adapter_path / "adapter_config.json").exists():
        raise FileNotFoundError(
            f"adapter_config.json missing in {adapter_path}"
        )

    say("Loading previous fine-tuned adapter:")
    say(str(adapter_path))

    model = PeftModel.from_pretrained(
        model,
        str(adapter_path),
        is_trainable=True,
    )
    
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={
            "use_reentrant": False
        }
    )

    model.config.use_cache = False
    
    print(
        "Gradient checkpointing:",
        model.is_gradient_checkpointing
    )

    print(
        "Use cache:",
        model.config.use_cache
    )
    
    ###### Freeze Vision LoRA block 23
    ###### Continue training blocks 24, 25, 26

    # for name, param in model.named_parameters():

        # if (
            # ".visual.blocks.23." in name
            # and "lora_" in name
        # ):
            # param.requires_grad = False

    # Stage 1 trains both Vision LoRA and Language LoRA.
    vision_params = 0
    language_params = 0

    vision_names = []
    language_names = []

    for name, param in model.named_parameters():

        if not param.requires_grad:
            continue

        if "lora_" not in name:
            continue

        if ".visual.blocks." in name:
            vision_params += param.numel()
            vision_names.append(name)

        elif ".language_model." in name:
            language_params += param.numel()
            language_names.append(name)

    say("\n========== STAGE 1 LORA VERIFICATION ==========")

    say("Trainable Vision LoRA parameters:", f"{vision_params:,}")
    say("Trainable Language LoRA parameters:", f"{language_params:,}")

    say("Vision LoRA parameter tensors:", len(vision_names))
    say("Language LoRA parameter tensors:", len(language_names))

    say("\nExample Vision LoRA parameters:")

    for name in vision_names[:6]:
        say(name)

    say("\nExample Language LoRA parameters:")

    for name in language_names[:6]:
        say(name)

    say("==============================================\n")

    if vision_params == 0:
        raise RuntimeError(
            "No trainable Vision LoRA parameters found."
        )

    if language_params == 0:
        raise RuntimeError(
            "No trainable Language LoRA parameters found."
        )

    model.print_trainable_parameters()

    return model


# ============================================================
# MEMORY OPTIMIZATION
# ============================================================

def loss_only_output(model):
    """
    Avoid returning large logits through DDP.
    Loss computation remains unchanged.
    """

    original_forward = model.forward

    def forward(self, *args, **kwargs):

        result = original_forward(*args, **kwargs)

        if self.training and kwargs.get("labels") is not None:

            loss = (
                result.loss
                if hasattr(result, "loss")
                else result[0]
            )

            if loss is None:
                raise RuntimeError(
                    "Model did not return training loss."
                )

            return {"loss": loss}

        return result

    model.forward = MethodType(
        forward,
        model,
    )

    return model


# ============================================================
# TRAINING
# ============================================================

def train(attn_implementation="sdpa"):

    parser = transformers.HfArgumentParser(
        (
            ModelArguments,
            DataArguments,
            TrainingArguments,
        )
    )

    model_args, data_args, training_args = (
        parser.parse_args_into_dataclasses()
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")

    lr = local_rank()

    if lr >= torch.cuda.device_count():
        raise RuntimeError(
            f"LOCAL_RANK {lr} exceeds visible GPU count."
        )

    torch.cuda.set_device(lr)

    say("========================================")
    say("Qwen3-VL-8B STAGE 1 TRAINING")
    say("Approach B: Previous Adapter -> Stage 1")
    say("========================================")

    print(
        f"[Rank {rank()}] "
        f"GPU {lr}: {torch.cuda.get_device_name(lr)}",
        flush=True,
    )

    os.makedirs(
        training_args.output_dir,
        exist_ok=True,
    )

    model_id = model_args.model_name_or_path

    if "qwen3-vl" not in model_id.lower():
        raise ValueError(
            "This Stage 1 script expects Qwen3-VL."
        )

    data_args.model_type = "qwen3vl"

    if not training_args.lora_enable:
        raise ValueError(
            "Use --lora_enable True."
        )

    say("Loading base model:", model_id)

    # ========================================================
    # 4-BIT NF4 CONFIGURATION
    # ========================================================

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_id,
        cache_dir=training_args.cache_dir,
        quantization_config=bnb,
        dtype=torch.float16,
        attn_implementation=attn_implementation,
        device_map={"": lr},
    )

    gpu_memory("after base model loading")

    # ========================================================
    # PROCESSOR AND TOKENIZER
    # ========================================================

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

    if training_args.gradient_checkpointing:
        model.config.use_cache = False

    # ========================================================
    # LOAD PREVIOUSLY TRAINED ADAPTER
    # ========================================================

    model = configure_stage1_lora(
        model,
        training_args,
    )

    gpu_memory("after previous adapter loading")

    # ========================================================
    # MEMORY OPTIMIZATION
    # ========================================================

    model = loss_only_output(model)

    if training_args.gradient_checkpointing:
        training_args.gradient_checkpointing_kwargs = {
            "use_reentrant": False
        }

    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        training_args.ddp_find_unused_parameters = False

    # ========================================================
    # DATASET
    # ========================================================

    say("Loading Stage 1 dataset...")

    data_module = make_supervised_data_module(
        processor,
        data_args=data_args,
    )

    # ========================================================
    # TRAINER
    # ========================================================

    trainer = Trainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        **data_module,
    )

    checkpoints = list(
        Path(training_args.output_dir).glob("checkpoint-*")
    )

    say(
        "Starting Stage 1 training:",
        "resume" if checkpoints else "new run",
    )

    trainer.train(
        resume_from_checkpoint=True
        if checkpoints
        else None
    )

    gpu_memory("after Stage 1 training")

    # ========================================================
    # SAVE STAGE 1 ADAPTER
    # ========================================================

    trainer.save_model(
        training_args.output_dir
    )

    trainer.save_state()

    if trainer.is_world_process_zero():

        processor.save_pretrained(
            training_args.output_dir
        )

        say("========================================")
        say("STAGE 1 TRAINING COMPLETED")
        say("Saved adapter:", training_args.output_dir)
        say("========================================")


if __name__ == "__main__":

    logging.basicConfig(
        level=logging.WARNING
    )

    train(
        attn_implementation="sdpa"
    )