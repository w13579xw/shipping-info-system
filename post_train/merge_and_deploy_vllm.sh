#!/usr/bin/env bash
# 合并 LoRA 权重并通过 vLLM 启动 OpenAI 兼容推理服务（可直接对接 Django system/.env）
set -euo pipefail

ACTION="${1:-deploy}"
BASE_OR_MERGED="${BASE_OR_MERGED:-Qwen/Qwen2.5-3B-Instruct}"
ADAPTER_DIR="${ADAPTER_DIR:-./output/grpo_qwen25_3b/checkpoint-final}"
MERGED_DIR="${MERGED_DIR:-./output/final_shipping_agent}"
PORT="${PORT:-8008}"

if [ "${ACTION}" = "merge" ]; then
  swift export \
    --model "${BASE_OR_MERGED}" \
    --adapters "${ADAPTER_DIR}" \
    --merge_lora true \
    --output_dir "${MERGED_DIR}"
  echo "[DONE] LoRA 合并完成: ${MERGED_DIR}"
elif [ "${ACTION}" = "deploy" ]; then
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
  python -m vllm.entrypoints.openai.api_server \
    --model "${MERGED_DIR}" \
    --served-model-name shipping-agent-3b \
    --host 0.0.0.0 \
    --port "${PORT}" \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.85 \
    --dtype bfloat16
else
  echo "用法: bash merge_and_deploy_vllm.sh [merge|deploy]"
  exit 1
fi
