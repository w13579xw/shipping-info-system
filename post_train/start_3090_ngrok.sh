#!/usr/bin/env bash
# RTX 3090 启动单端口统一鉴权网关（8010）+ ngrok 固定域名 HTTPS 隧道
# 读取密钥 ~/shipping_post_train/.local_api_key（权限 600，经环境变量传入不暴露在 ps 中）
# 读取固定域名环境变量 NGROK_DOMAIN 或文件 ~/shipping_post_train/.ngrok_domain
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONDA_PY="${CONDA_PY:-$HOME/miniconda3/envs/shipping-train/bin/python}"
NGROK_BIN="${NGROK_BIN:-$HOME/bin/ngrok}"
KEY_FILE="${LOCAL_API_KEY_FILE:-$HOME/shipping_post_train/.local_api_key}"
DOMAIN_FILE="${NGROK_DOMAIN_FILE:-$HOME/shipping_post_train/.ngrok_domain}"
GW_PORT="${GW_PORT:-8010}"
LLM_NAME="${LLM_NAME:-shipping-agent-qwen3-8b}"

if [ ! -s "$KEY_FILE" ]; then
  echo "[ERROR] Missing API key file: $KEY_FILE (run start_3090_services.sh first)"
  exit 1
fi
chmod 600 "$KEY_FILE" || true
LOCAL_API_KEY="$(tr -d '\r\n' < "$KEY_FILE")"

DOMAIN="${NGROK_DOMAIN:-}"
if [ -z "$DOMAIN" ] && [ -f "$DOMAIN_FILE" ]; then
  DOMAIN="$(tr -d '\r\n' < "$DOMAIN_FILE")"
fi
DOMAIN="${DOMAIN#https://}"
DOMAIN="${DOMAIN#http://}"
DOMAIN="${DOMAIN%/}"

if [ -z "$DOMAIN" ]; then
  echo "[ERROR] Missing ngrok static domain. Save it to $DOMAIN_FILE or pass NGROK_DOMAIN=xxx.ngrok-free.app"
  exit 1
fi
if [ ! -x "$NGROK_BIN" ]; then
  echo "[ERROR] ngrok binary not found at $NGROK_BIN"
  exit 1
fi

echo "[START] Ensuring unified gateway on 127.0.0.1:${GW_PORT}..."
pkill -f "gateway_3090.py" 2>/dev/null || true
sleep 1
cd "$SCRIPT_DIR"
GATEWAY_API_KEY="$LOCAL_API_KEY" nohup "$CONDA_PY" -u gateway_3090.py \
  --llm-url http://127.0.0.1:8008 \
  --bge-url http://127.0.0.1:8009 \
  --host 127.0.0.1 \
  --port "$GW_PORT" \
  > "$SCRIPT_DIR/gateway_8010.log" 2>&1 < /dev/null &

for i in $(seq 1 15); do
  if curl -sf --max-time 2 "http://127.0.0.1:${GW_PORT}/healthz" >/dev/null 2>&1; then
    echo "GATEWAY_READY after ${i}s"
    break
  fi
  sleep 1
done

echo "[START] Launching ngrok static tunnel https://${DOMAIN} -> 127.0.0.1:${GW_PORT}..."
pkill -f "ngrok http" 2>/dev/null || true
sleep 1
nohup "$NGROK_BIN" http --url="$DOMAIN" "127.0.0.1:${GW_PORT}" --log=stdout \
  > "$SCRIPT_DIR/ngrok_${GW_PORT}.log" 2>&1 < /dev/null &

echo "[WAIT] Waiting up to 20s for https://${DOMAIN}/healthz..."
HEALTH=""
for i in $(seq 1 10); do
  HEALTH="$(curl -sf --max-time 5 -H "ngrok-skip-browser-warning: 1" "https://${DOMAIN}/healthz" 2>/dev/null || true)"
  if [ -n "$HEALTH" ]; then
    echo "NGROK_HEALTHZ: $HEALTH"
    break
  fi
  sleep 2
done

if [ -z "$HEALTH" ]; then
  echo "[ERROR] Failed to reach https://${DOMAIN}/healthz. Recent ngrok log:"
  tail -n 25 "$SCRIPT_DIR/ngrok_${GW_PORT}.log" || true
  exit 1
fi

echo "[VERIFY] Public HTTPS auth self-test via https://${DOMAIN}..."
BASE="https://${DOMAIN}"
HDR_NGROK=(-H "ngrok-skip-browser-warning: 1")
HDR_AUTH=(-H "Authorization: Bearer ${LOCAL_API_KEY}" -H "ngrok-skip-browser-warning: 1")

C_MOD_NO="$(curl -s -o /dev/null -w '%{http_code}' --max-time 10 "${HDR_NGROK[@]}" "${BASE}/v1/models" || echo 000)"
C_MOD_OK="$(curl -s -o /dev/null -w '%{http_code}' --max-time 10 "${HDR_AUTH[@]}" "${BASE}/v1/models" || echo 000)"
C_LLM_NO="$(curl -s -o /dev/null -w '%{http_code}' --max-time 10 "${HDR_NGROK[@]}" -H "Content-Type: application/json" -d "{\"model\":\"${LLM_NAME}\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":1}" "${BASE}/v1/chat/completions" || echo 000)"
C_LLM_OK="$(curl -s -o /dev/null -w '%{http_code}' --max-time 20 "${HDR_AUTH[@]}" -H "Content-Type: application/json" -d "{\"model\":\"${LLM_NAME}\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":1}" "${BASE}/v1/chat/completions" || echo 000)"
C_EMB_NO="$(curl -s -o /dev/null -w '%{http_code}' --max-time 10 "${HDR_NGROK[@]}" -H "Content-Type: application/json" -d '{"input":["test"]}' "${BASE}/v1/embeddings" || echo 000)"
C_EMB_OK="$(curl -s -o /dev/null -w '%{http_code}' --max-time 15 "${HDR_AUTH[@]}" -H "Content-Type: application/json" -d '{"input":["test"]}' "${BASE}/v1/embeddings" || echo 000)"
C_RR_NO="$(curl -s -o /dev/null -w '%{http_code}' --max-time 10 "${HDR_NGROK[@]}" -H "Content-Type: application/json" -d '{"query":"a","documents":["b"]}' "${BASE}/v1/rerank" || echo 000)"
C_RR_OK="$(curl -s -o /dev/null -w '%{http_code}' --max-time 15 "${HDR_AUTH[@]}" -H "Content-Type: application/json" -d '{"query":"a","documents":["b"]}' "${BASE}/v1/rerank" || echo 000)"

echo "  /v1/models:           nokey=${C_MOD_NO} goodkey=${C_MOD_OK}"
echo "  /v1/chat/completions: nokey=${C_LLM_NO} goodkey=${C_LLM_OK}"
echo "  /v1/embeddings:       nokey=${C_EMB_NO} goodkey=${C_EMB_OK}"
echo "  /v1/rerank:           nokey=${C_RR_NO} goodkey=${C_RR_OK}"

if [ "$C_MOD_NO" != "401" ] || [ "$C_MOD_OK" != "200" ] || [ "$C_LLM_NO" != "401" ] || [ "$C_LLM_OK" != "200" ] || [ "$C_EMB_NO" != "401" ] || [ "$C_EMB_OK" != "200" ] || [ "$C_RR_NO" != "401" ] || [ "$C_RR_OK" != "200" ]; then
  echo "[ERROR] Public ngrok auth self-test failed!"
  exit 1
fi

echo "ALL_NGROK_GATEWAY_VERIFIED"
echo "RENDER_PRIMARY_BASE_URL=https://${DOMAIN}/v1"
