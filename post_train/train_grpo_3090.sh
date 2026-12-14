#!/usr/bin/env bash
# 单卡 RTX 3090 (24GB) Ubuntu 22.04 - MS-SWIFT GRPO 结构化输出强化学习脚本
# 前置：先完成 train_sft_3090.sh 并导出合并模型到 ./output/merged_sft
set -euo pipefail

SFT_MERGED_MODEL="${SFT_MERGED_MODEL:-./output/merged_sft}"
OUTPUT_DIR="${OUTPUT_DIR:-./output/grpo_qwen25_1_5b}"
USE_VLLM="${USE_VLLM:-false}"

VLLM_ARGS=()
if [ "${USE_VLLM}" = "true" ]; then
  VLLM_ARGS=(
    --use_vllm true
    --vllm_mode colocate
    --vllm_gpu_memory_utilization 0.45
    --sleep_level 1
  )
else
  VLLM_ARGS=(--use_vllm false)
fi

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
swift rlhf \
  --rlhf_type grpo \
  --model "${SFT_MERGED_MODEL}" \
  --tuner_type lora \
  --lora_rank 8 \
  --lora_alpha 32 \
  --target_modules all-linear \
  --dataset ./data/grpo_train.jsonl \
  --external_plugins ./grpo_reward.py \
  --reward_funcs shipping_structured_reward \
  "${VLLM_ARGS[@]}" \
  --torch_dtype bfloat16 \
  --num_train_epochs 1 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --num_generations 4 \
  --learning_rate 1e-6 \
  --beta 0.001 \
  --max_length 2048 \
  --max_completion_length 768 \
  --temperature 0.9 \
  --gradient_checkpointing true \
  --save_steps 25 \
  --save_total_limit 3 \
  --logging_steps 1 \
  --log_completions true \
  --output_dir "${OUTPUT_DIR}"
