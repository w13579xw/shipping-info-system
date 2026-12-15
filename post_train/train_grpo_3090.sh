#!/usr/bin/env bash
# 单卡 RTX 3090 (24GB) Ubuntu 22.04 - MS-SWIFT GRPO 结构化输出强化学习脚本
# 前置：先完成 train_sft_3090.sh 并导出合并模型到 ./output/merged_sft
set -euo pipefail

SFT_MERGED_MODEL="${SFT_MERGED_MODEL:-./output/merged_sft}"
OUTPUT_DIR="${OUTPUT_DIR:-./output/grpo_qwen25_1_5b}"
DATASET="${DATASET:-./data/grpo_train.jsonl}"
USE_VLLM="${USE_VLLM:-false}"
SWIFT_BIN="${SWIFT_BIN:-swift}"
MAX_STEPS="${MAX_STEPS:-40}"
MAX_LENGTH="${MAX_LENGTH:-2560}"
BATCH_SIZE="${BATCH_SIZE:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
NUM_GEN="${NUM_GEN:-4}"
TEMPERATURE="${TEMPERATURE:-0.9}"
QUANT_BITS="${QUANT_BITS:-}"
TEMPLATE="${TEMPLATE:-}"
ENABLE_THINKING="${ENABLE_THINKING:-}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-2}"

EXTRA_ARGS=()
if [ "${QUANT_BITS}" = "4" ]; then
  EXTRA_ARGS+=(
    --quant_bits 4
    --quant_method bnb
    --bnb_4bit_compute_dtype bfloat16
    --bnb_4bit_quant_type nf4
    --bnb_4bit_use_double_quant true
  )
fi
if [ -n "${TEMPLATE}" ]; then
  EXTRA_ARGS+=(--template "${TEMPLATE}")
fi
if [ -n "${ENABLE_THINKING}" ]; then
  EXTRA_ARGS+=(--enable_thinking "${ENABLE_THINKING}")
fi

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
"${SWIFT_BIN}" rlhf \
  --rlhf_type grpo \
  --model "${SFT_MERGED_MODEL}" \
  --tuner_type lora \
  --lora_rank 8 \
  --lora_alpha 32 \
  --target_modules all-linear \
  --dataset "${DATASET}" \
  --external_plugins ./grpo_reward.py \
  --reward_funcs shipping_structured_reward \
  "${VLLM_ARGS[@]}" \
  --torch_dtype bfloat16 \
  --num_train_epochs 1 \
  --max_steps "${MAX_STEPS}" \
  --per_device_train_batch_size "${BATCH_SIZE}" \
  --gradient_accumulation_steps "${GRAD_ACCUM}" \
  --num_generations "${NUM_GEN}" \
  --learning_rate 5e-6 \
  --beta 0.001 \
  --max_length "${MAX_LENGTH}" \
  --max_completion_length 512 \
  --temperature "${TEMPERATURE}" \
  --gradient_checkpointing true \
  --save_steps 20 \
  --save_total_limit "${SAVE_TOTAL_LIMIT}" \
  --logging_steps 1 \
  --log_completions true \
  "${EXTRA_ARGS[@]}" \
  --output_dir "${OUTPUT_DIR}"
