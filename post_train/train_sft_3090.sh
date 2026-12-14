#!/usr/bin/env bash
# 单卡 RTX 3090 (24GB) Ubuntu 22.04 - MS-SWIFT LoRA 指令微调脚本
set -euo pipefail

MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-1.5B-Instruct}"
OUTPUT_DIR="${OUTPUT_DIR:-./output/sft_qwen25_1_5b}"
DATASET="${DATASET:-./data/train.jsonl}"
VAL_DATASET="${VAL_DATASET:-./data/val.jsonl}"
MAX_LENGTH="${MAX_LENGTH:-2560}"
SWIFT_BIN="${SWIFT_BIN:-swift}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
"${SWIFT_BIN}" sft \
  --model "${MODEL_ID}" \
  --tuner_type lora \
  --dataset "${DATASET}" \
  --val_dataset "${VAL_DATASET}" \
  --torch_dtype bfloat16 \
  --num_train_epochs 2 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --learning_rate 1e-4 \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.05 \
  --lora_rank 8 \
  --lora_alpha 32 \
  --lora_dropout 0.05 \
  --target_modules all-linear \
  --gradient_checkpointing true \
  --max_length "${MAX_LENGTH}" \
  --eval_steps 20 \
  --save_steps 20 \
  --save_total_limit 3 \
  --logging_steps 5 \
  --dataloader_num_workers 4 \
  --output_dir "${OUTPUT_DIR}"
