# Adapted from FastChat and Stanford Alpaca.
# Copyright 2023 Rohan Taori, Ishaan Gulrajani, Tianyi Zhang,
# Yann Dubois, Xuechen Li.
# Licensed under the Apache License, Version 2.0.
# http://www.apache.org/licenses/LICENSE-2.0

"""Qwen VL supervised fine-tuning; optimized for Qwen2.5-VL QLoRA on T4 DDP.

The loss-only forward wrapper prevents DDP from cloning full vocabulary logits.
It does not eliminate logits allocated inside the underlying model or guarantee
that 8-10 frame training fits within 15 GiB per T4.
"""

import logging
import os
import sys
from pathlib import Path
from types import MethodType

import torch
import transformers
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoProcessor, AutoTokenizer, BitsAndBytesConfig, Trainer,
    Qwen2VLForConditionalGeneration, Qwen2_5_VLForConditionalGeneration,
    Qwen3VLForConditionalGeneration, Qwen3VLMoeForConditionalGeneration,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from qwenvl.data.data_processor import make_supervised_data_module
from qwenvl.train.argument import ModelArguments, DataArguments, TrainingArguments

logger = logging.getLogger(__name__)


def rank():
    return int(os.environ.get("RANK", "0"))


def local_rank():
    return int(os.environ.get("LOCAL_RANK", "0"))


def rank0_print(*args):
    if rank() == 0:
        print(*args, flush=True)


def memory(stage):
    device = torch.cuda.current_device()
    print(
        f"[rank {rank()}] {stage}: GPU {device}, "
        f"allocated={torch.cuda.memory_allocated(device)/2**30:.2f} GiB, "
        f"reserved={torch.cuda.memory_reserved(device)/2**30:.2f} GiB, "
        f"peak={torch.cuda.max_memory_allocated(device)/2**30:.2f} GiB",
        flush=True,
    )


def set_model(model_args, model):
    """Retain original non-LoRA component tuning behavior."""
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if model_args.tune_mm_vision:
        for parameter in model.visual.parameters():
            parameter.requires_grad_(True)
    if model_args.tune_mm_mlp:
        for parameter in model.visual.merger.parameters():
            parameter.requires_grad_(True)
    if model_args.tune_mm_llm:
        language_model = getattr(model, "language_model", None)
        if language_model is None:
            language_model = getattr(model, "model", None)
        if language_model is None:
            raise RuntimeError("Language model module not found")
        for parameter in language_model.parameters():
            parameter.requires_grad_(True)
        if hasattr(model, "lm_head"):
            for parameter in model.lm_head.parameters():
                parameter.requires_grad_(True)


def enable_loss_only_training_output(model):
    """Return only the loss to DDP, avoiding _DDPSink cloning huge logits.

    The underlying model still computes its standard causal LM loss. This
    wrapper applies only to training calls with labels; inference is unchanged.
    """
    original_forward = model.forward

    def loss_only_forward(self, *args, **kwargs):
        result = original_forward(*args, **kwargs)
        if self.training and kwargs.get("labels") is not None:
            loss = result.loss if hasattr(result, "loss") else result[0]
            if loss is None:
                raise RuntimeError("Model did not return a training loss")
            return {"loss": loss}
        return result

    model.forward = MethodType(loss_only_forward, model)
    return model


def train(attn_implementation="sdpa"):
    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments)
    )
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: enable Kaggle GPU accelerator")
    device_index = local_rank()
    if device_index >= torch.cuda.device_count():
        raise RuntimeError(f"LOCAL_RANK={device_index} exceeds visible GPUs")
    torch.cuda.set_device(device_index)
    print(f"[rank {rank()}] CUDA:{device_index} {torch.cuda.get_device_name(device_index)}", flush=True)
    rank0_print(f"world_size={os.environ.get('WORLD_SIZE', '1')}")
    os.makedirs(training_args.output_dir, exist_ok=True)

    model_id = model_args.model_name_or_path
    model_id_lower = model_id.lower()
    is_qwen25 = "qwen2.5" in model_id_lower
    if is_qwen25:
        model_class = Qwen2_5_VLForConditionalGeneration
        data_args.model_type = "qwen2.5vl"
    elif "qwen3" in model_id_lower:
        model_class = (Qwen3VLMoeForConditionalGeneration
                       if "moe" in model_id_lower or "a3b" in model_id_lower
                       else Qwen3VLForConditionalGeneration)
        data_args.model_type = "qwen3vl"
    else:
        model_class = Qwen2VLForConditionalGeneration
        data_args.model_type = "qwen2vl"

    if training_args.lora_enable and not is_qwen25:
        raise NotImplementedError(
            "This 4-bit DDP QLoRA path is validated only for Qwen2.5-VL."
        )

    load_kwargs = dict(
        cache_dir=training_args.cache_dir,
        attn_implementation=attn_implementation,
        dtype=torch.float16 if not training_args.bf16 else torch.bfloat16,
    )
    if is_qwen25 and training_args.lora_enable:
        load_kwargs.update(
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            ),
            device_map={"": device_index},
        )
    model = model_class.from_pretrained(model_id, **load_kwargs)
    memory("after model load")

    processor = AutoProcessor.from_pretrained(model_id, use_fast=False)
    tokenizer = AutoTokenizer.from_pretrained(
        model_id, cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right", use_fast=False,
    )
    if training_args.gradient_checkpointing:
        model.config.use_cache = False

    if training_args.lora_enable:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=training_args.gradient_checkpointing,
        )
        lora_config = LoraConfig(
            r=training_args.lora_r if training_args.lora_r is not None else 16,
            lora_alpha=(training_args.lora_alpha if training_args.lora_alpha is not None else 32),
            lora_dropout=(training_args.lora_dropout if training_args.lora_dropout is not None else 0.05),
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            bias="none", task_type=TaskType.CAUSAL_LM,
        )
        model = get_peft_model(model, lora_config)
        if rank() == 0:
            print(
                "Gradient checkpointing:",
                model.is_gradient_checkpointing
            )
        if rank() == 0:
            model.print_trainable_parameters()
        count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if count == 0:
            raise RuntimeError("No trainable LoRA parameters")
        # Only for training; avoid DDP copying large logits in its output sink.
        model = enable_loss_only_training_output(model)
    else:
        set_model(model_args, model)
        if training_args.gradient_checkpointing and hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    memory("after LoRA setup")

    # With gradient checkpointing, the non-reentrant variant is generally
    # preferable for PEFT and avoids some reentrant/DDP interaction problems.
    if training_args.gradient_checkpointing:
        training_args.gradient_checkpointing_kwargs = {"use_reentrant": False}
    # Appropriate for fixed adapter participation; if DDP reports unused
    # parameters, revert this and inspect module targeting.
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        training_args.ddp_find_unused_parameters = False

    data_module = make_supervised_data_module(processor, data_args=data_args)
    trainer = Trainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        **data_module,
    )
    checkpoints = list(Path(training_args.output_dir).glob("checkpoint-*"))
    rank0_print("Starting training", "(resuming checkpoint)" if checkpoints else "(new run)")
    trainer.train(resume_from_checkpoint=True if checkpoints else None)
    memory("after training")

    # PEFT-aware Trainer.save_model saves adapter weights, not a full
    # quantized state dict copied to CPU. All ranks participate as required.
    trainer.save_model(training_args.output_dir)
    trainer.save_state()
    if trainer.is_world_process_zero():
        processor.save_pretrained(training_args.output_dir)
        rank0_print("Saved LoRA adapter and processor:", training_args.output_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    # train(attn_implementation="sdpa")
    train(attn_implementation="flash_attention_2")
