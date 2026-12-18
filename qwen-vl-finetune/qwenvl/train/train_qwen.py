# Adapted from FastChat / Stanford Alpaca, Copyright 2023 Rohan Taori et al.
# Licensed under the Apache License, Version 2.0.
# http://www.apache.org/licenses/LICENSE-2.0
"""Qwen3-VL-4B and Qwen2.5-VL QLoRA training on two GPUs.

Uses actual named_modules paths for language and final vision-block LoRA.
Keep the original repository's qwenvl.data and qwenvl.train.argument modules.
"""
import logging
import os
import re
import sys
from pathlib import Path
from types import MethodType

import torch
import transformers
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoProcessor, AutoTokenizer, BitsAndBytesConfig, Trainer,
    Qwen2_5_VLForConditionalGeneration, Qwen3VLForConditionalGeneration,
)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from qwenvl.data.data_processor import make_supervised_data_module
from qwenvl.train.argument import ModelArguments, DataArguments, TrainingArguments


def rank():
    return int(os.environ.get('RANK', '0'))


def local_rank():
    return int(os.environ.get('LOCAL_RANK', '0'))


def say(*args):
    if rank() == 0:
        print(*args, flush=True)


def gpu_memory(stage):
    i = torch.cuda.current_device()
    print(f'[rank {rank()}] {stage}: allocated={torch.cuda.memory_allocated(i)/2**30:.2f} GiB, '
          f'reserved={torch.cuda.memory_reserved(i)/2**30:.2f} GiB, '
          f'peak={torch.cuda.max_memory_allocated(i)/2**30:.2f} GiB', flush=True)


def find_lora_targets(model, vision_last_n=4):
    """Discover exact PEFT target names, including bitsandbytes Linear4bit.

    Qwen3-VL: model.visual.blocks.N.attn.{qkv,proj}
    Qwen3-VL language: model.language_model.layers.N.self_attn.{q,k,v,o}_proj
    Qwen2.5-VL: visual.blocks.N.attn.{qkv,proj} and model.layers...
    Match by paths, not torch.nn.Linear type (4-bit modules are different).
    """
    named = dict(model.named_modules())
    vision_pattern = re.compile(r'(?:^|\.)visual\.blocks\.(\d+)\.attn\.(qkv|proj)$')
    language_pattern = re.compile(r'(?:^|\.)(?:language_model\.)?layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$')
    vision_candidates = []
    language_targets = []
    for name, module in named.items():
        # Require a weight-bearing projection module; Linear4bit qualifies.
        if not hasattr(module, 'weight'):
            continue
        match = vision_pattern.search(name)
        if match:
            vision_candidates.append((int(match.group(1)), name))
        elif language_pattern.search(name) and 'visual.' not in name:
            language_targets.append(name)

    block_ids = sorted({i for i, _ in vision_candidates})
    selected = set(block_ids[-vision_last_n:])
    vision_targets = [name for i, name in vision_candidates if i in selected]
    say('========== LORA TARGET VERIFICATION ==========')
    say('Available vision attention blocks:', len(block_ids))
    say('Selected vision blocks:', sorted(selected))
    say('Language targets:', len(language_targets))
    say('Vision targets:', len(vision_targets))
    say('Example language:', language_targets[:3])
    say('Example vision:', vision_targets[:3])
    say('==============================================')
    if not language_targets:
        examples = [n for n in named if 'self_attn' in n and ('proj' in n or 'qkv' in n)][:15]
        raise RuntimeError(f'No language attention targets found. Examples: {examples}')
    if not vision_targets:
        examples = [n for n in named if 'visual' in n and 'attn' in n][:15]
        raise RuntimeError(f'No vision attention targets found. Examples: {examples}')
    return sorted(set(language_targets + vision_targets))


def configure_lora(model, training_args):
    say('Preparing 4-bit model for QLoRA...')
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=training_args.gradient_checkpointing,
        gradient_checkpointing_kwargs={'use_reentrant': False},
    )
    targets = find_lora_targets(model, vision_last_n=8) # In exp 1, n=4
    config = LoraConfig(
        r=training_args.lora_r if training_args.lora_r is not None else 8,
        lora_alpha=training_args.lora_alpha if training_args.lora_alpha is not None else 16,
        lora_dropout=training_args.lora_dropout if training_args.lora_dropout is not None else 0.05,
        target_modules=targets, bias='none', task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, config)
    if rank() == 0:
        model.print_trainable_parameters()
        vision = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and 'visual.blocks' in n)
        language = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and 'visual.blocks' not in n)
        say(f'Trainable vision LoRA parameters: {vision:,}')
        say(f'Trainable non-vision LoRA parameters: {language:,}')
        if not vision or not language:
            raise RuntimeError('Expected both vision and language LoRA trainable parameters')
    return model


def loss_only_output(model):
    """Avoid returning large logits through DDP; loss computation remains unchanged."""
    original = model.forward
    def forward(self, *args, **kwargs):
        result = original(*args, **kwargs)
        if self.training and kwargs.get('labels') is not None:
            loss = result.loss if hasattr(result, 'loss') else result[0]
            if loss is None:
                raise RuntimeError('No loss returned by model')
            return {'loss': loss}
        return result
    model.forward = MethodType(forward, model)
    return model


def train(attn_implementation='sdpa'):
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    lr = local_rank()
    if lr >= torch.cuda.device_count():
        raise RuntimeError(f'LOCAL_RANK {lr} exceeds visible GPU count')
    torch.cuda.set_device(lr)
    print(f'[Rank {rank()}] GPU {lr}: {torch.cuda.get_device_name(lr)}', flush=True)
    os.makedirs(training_args.output_dir, exist_ok=True)

    model_id = model_args.model_name_or_path
    if 'qwen3-vl' in model_id.lower():
        model_class = Qwen3VLForConditionalGeneration
        data_args.model_type = 'qwen3vl'
    elif 'qwen2.5-vl' in model_id.lower():
        model_class = Qwen2_5_VLForConditionalGeneration
        data_args.model_type = 'qwen2.5vl'
    else:
        raise ValueError(f'Only Qwen3-VL and Qwen2.5-VL supported: {model_id}')
    if not training_args.lora_enable:
        raise ValueError('This memory-conscious training path requires --lora_enable True')

    say('Loading:', model_id)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                             bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    model = model_class.from_pretrained(
        model_id, cache_dir=training_args.cache_dir,
        quantization_config=bnb, dtype=torch.float16,
        attn_implementation=attn_implementation,
        device_map={'': lr},
    )
    gpu_memory('after model loading')
    processor = AutoProcessor.from_pretrained(model_id, use_fast=False)
    tokenizer = AutoTokenizer.from_pretrained(
        model_id, cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side='right', use_fast=False,
    )
    if training_args.gradient_checkpointing:
        model.config.use_cache = False
    model = configure_lora(model, training_args)
    model = loss_only_output(model)
    gpu_memory('after LoRA setup')

    if training_args.gradient_checkpointing:
        training_args.gradient_checkpointing_kwargs = {'use_reentrant': False}
    if int(os.environ.get('WORLD_SIZE', '1')) > 1:
        training_args.ddp_find_unused_parameters = False

    data_module = make_supervised_data_module(processor, data_args=data_args)
    trainer = Trainer(model=model, processing_class=tokenizer, args=training_args, **data_module)
    checkpoints = list(Path(training_args.output_dir).glob('checkpoint-*'))
    say('Starting training:', 'resume' if checkpoints else 'new run')
    trainer.train(resume_from_checkpoint=True if checkpoints else None)
    gpu_memory('after training')
    trainer.save_model(training_args.output_dir)
    trainer.save_state()
    if trainer.is_world_process_zero():
        processor.save_pretrained(training_args.output_dir)
        say('Saved adapter to', training_args.output_dir)


if __name__ == '__main__':
    logging.basicConfig(level=logging.WARNING)
    train(attn_implementation='sdpa')
