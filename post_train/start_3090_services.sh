#!/usr/bin/env bash
# RTX 3090 一键重启本地推理服务（8008: Qwen3-8B swift deploy；8009: BGE-M3 + BGE-Reranker）
# 支持 Bearer API Key 鉴权：优先读取环境变量 LOCAL_API_KEY，其次读取 ~/shipping_post_train/.local_api_key
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KEY_FILE="${LOCAL_API_KEY_FILE:-$HOME/shipping_post_train/.local_api_key}"
CONDA_PY="${CONDA_PY:-$HOME/miniconda3/envs/shipping-train/bin/python}"
SWIFT_BIN="${SWIFT_BIN:-$HOME/miniconda3/envs/shipping-train/bin/swift}"

LLM_MODEL="${LLM_MODEL:-$SCRIPT_DIR/output/merged_sft_v3_qwen3_8b}"
LLM_ADAPTER="${LLM_ADAPTER:-$SCRIPT_DIR/output/grpo_v3_qwen3_8b/v0-20261216-100721/checkpoint-30}"
LLM_PORT="${LLM_PORT:-8008}"
LLM_NAME="${LLM_NAME:-shipping-agent-qwen3-8b}"

BGE_M3_PATH="${BGE_M3_PATH:-$HOME/models/bge-m3}"
RERANKER_PATH="${RERANKER_PATH:-$HOME/models/bge-reranker-v2-m3}"
BGE_PORT="${BGE_PORT:-8009}"

LOCAL_API_KEY="${LOCAL_API_KEY:-}"
if [ -z "$LOCAL_API_KEY" ] && [ -f "$KEY_FILE" ]; then
  chmod 600 "$KEY_FILE" || true
  LOCAL_API_KEY="$(tr -d '\r\n' < "$KEY_FILE")"
fi

if [ -n "$LOCAL_API_KEY" ]; then
  echo "[AUTH] API key authentication ENABLED (key length=${#LOCAL_API_KEY}, value hidden)"
else
  echo "[AUTH] WARNING: No LOCAL_API_KEY found; services will run WITHOUT auth (loopback only!)"
fi

echo "[STOP] Stopping existing swift deploy / serve_bge_3090 processes..."
pkill -f "swift/cli/deploy.py" 2>/dev/null || true
pkill -f "bin/swift deploy" 2>/dev/null || true
pkill -f "serve_bge_3090.py" 2>/dev/null || true
sleep 3

cd "$SCRIPT_DIR"

echo "[START] Launching BGE service on 127.0.0.1:${BGE_PORT}..."
# 通过环境变量 BGE_API_KEY 传入密钥，避免出现在 ps 命令行中
if [ -n "$LOCAL_API_KEY" ]; then
  BGE_API_KEY="$LOCAL_API_KEY" nohup "$CONDA_PY" -u serve_bge_3090.py \
    --bge-m3-path "$BGE_M3_PATH" \
    --reranker-path "$RERANKER_PATH" \
    --host 127.0.0.1 \
    --port "$BGE_PORT" \
    --dtype bfloat16 \
    > "$SCRIPT_DIR/deploy_bge.log" 2>&1 < /dev/null &
else
  nohup "$CONDA_PY" -u serve_bge_3090.py \
    --bge-m3-path "$BGE_M3_PATH" \
    --reranker-path "$RERANKER_PATH" \
    --host 127.0.0.1 \
    --port "$BGE_PORT" \
    --dtype bfloat16 \
    > "$SCRIPT_DIR/deploy_bge.log" 2>&1 < /dev/null &
fi

echo "[START] Launching Qwen3-8B swift deploy on 127.0.0.1:${LLM_PORT}..."
SWIFT_ARGS=(
  deploy
  --model "$LLM_MODEL"
  --adapters "$LLM_ADAPTER"
  --merge_lora false
  --infer_backend pt
  --torch_dtype bfloat16
  --template qwen3_nothinking
  --enable_thinking false
  --host 127.0.0.1
  --port "$LLM_PORT"
  --served_model_name "$LLM_NAME"
  --max_new_tokens 1024
)
if [ -n "$LOCAL_API_KEY" ]; then
  SWIFT_ARGS+=(--api_key "$LOCAL_API_KEY")
fi
nohup "$SWIFT_BIN" "${SWIFT_ARGS[@]}" > "$SCRIPT_DIR/deploy_qwen3_8b.log" 2>&1 < /dev/null &

echo "[WAIT] Waiting for BGE /healthz..."
for i in $(seq 1 30); do
  if curl -sf --max-time 2 "http://127.0.0.1:${BGE_PORT}/healthz" >/dev/null 2>&1; then
    echo "BGE_READY after ${i}x2s"
    break
  fi
  sleep 2
done

echo "[WAIT] Waiting for LLM /v1/models..."
for i in $(seq 1 45); do
  CODE="$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 "http://127.0.0.1:${LLM_PORT}/v1/models" || echo 000)"
  if [ "$CODE" = "200" ] || [ "$CODE" = "401" ]; then
    echo "LLM_READY (probe HTTP ${CODE}) after ${i}x2s"
    break
  fi
  sleep 2
done

echo "[CHECK] Self-test results:"
echo -n "  8009 /healthz: "
curl -s --max-time 3 "http://127.0.0.1:${BGE_PORT}/healthz" || true
echo ""

if [ -n "$LOCAL_API_KEY" ]; then
  C8008_NOKEY="$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 -H "Content-Type: application/json" -d "{\"model\":\"${LLM_NAME}\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":1}" "http://127.0.0.1:${LLM_PORT}/v1/chat/completions" || echo 000)"
  C8008_OK="$(curl -s -o /dev/null -w '%{http_code}' --max-time 15 -H "Authorization: Bearer ${LOCAL_API_KEY}" -H "Content-Type: application/json" -d "{\"model\":\"${LLM_NAME}\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":1}" "http://127.0.0.1:${LLM_PORT}/v1/chat/completions" || echo 000)"
  C8009_NOKEY="$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:${BGE_PORT}/v1/models" || echo 000)"
  C8009_OK="$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 -H "Authorization: Bearer ${LOCAL_API_KEY}" "http://127.0.0.1:${BGE_PORT}/v1/models" || echo 000)"
  echo "  8008 /v1/chat/completions without key: HTTP ${C8008_NOKEY} (expect 400/401/403), with key: HTTP ${C8008_OK} (expect 200)"
  echo "  8009 /v1/models without key: HTTP ${C8009_NOKEY} (expect 401), with key: HTTP ${C8009_OK} (expect 200)"
  if [[ "$C8008_NOKEY" != "400" && "$C8008_NOKEY" != "401" && "$C8008_NOKEY" != "403" ]] || [ "$C8008_OK" != "200" ] || [ "$C8009_NOKEY" != "401" ] || [ "$C8009_OK" != "200" ]; then
    echo "[ERROR] Auth self-test failed!"
    exit 1
  fi
fi

echo "ALL_3090_SERVICES_READY"
