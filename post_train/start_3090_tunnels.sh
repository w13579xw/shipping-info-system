#!/usr/bin/env bash
# RTX 3090 启动两条 Cloudflare Quick Tunnel（HTTP/2 协议，分别暴露 8008 LLM 与 8009 BGE）
# 启动后通过公网 HTTPS 验证 Bearer API Key 鉴权生效（绝不打印密钥本身）
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CF_BIN="${CF_BIN:-$HOME/bin/cloudflared}"
KEY_FILE="${LOCAL_API_KEY_FILE:-$HOME/shipping_post_train/.local_api_key}"
LLM_PORT="${LLM_PORT:-8008}"
LLM_NAME="${LLM_NAME:-shipping-agent-qwen3-8b}"
BGE_PORT="${BGE_PORT:-8009}"

LLM_LOG="$SCRIPT_DIR/tunnel_llm_${LLM_PORT}.log"
BGE_LOG="$SCRIPT_DIR/tunnel_bge_${BGE_PORT}.log"
URLS_FILE="$SCRIPT_DIR/tunnel_urls.txt"

if [ ! -x "$CF_BIN" ]; then
  echo "[ERROR] cloudflared not found or not executable at $CF_BIN"
  exit 1
fi

if [ ! -s "$KEY_FILE" ]; then
  echo "[ERROR] Missing API key file at $KEY_FILE (run start_3090_services.sh first)"
  exit 1
fi
LOCAL_API_KEY="$(tr -d '\r\n' < "$KEY_FILE")"

echo "[STOP] Stopping existing cloudflared quick tunnels for ports ${LLM_PORT}/${BGE_PORT}..."
pkill -f "cloudflared tunnel --url http://127.0.0.1:${LLM_PORT}" 2>/dev/null || true
pkill -f "cloudflared tunnel --url http://127.0.0.1:${BGE_PORT}" 2>/dev/null || true
sleep 2

: > "$LLM_LOG"
: > "$BGE_LOG"

echo "[START] Launching cloudflared tunnel for LLM (127.0.0.1:${LLM_PORT})..."
nohup "$CF_BIN" tunnel --url "http://127.0.0.1:${LLM_PORT}" --protocol http2 --no-autoupdate > "$LLM_LOG" 2>&1 < /dev/null &

echo "[START] Launching cloudflared tunnel for BGE (127.0.0.1:${BGE_PORT})..."
nohup "$CF_BIN" tunnel --url "http://127.0.0.1:${BGE_PORT}" --protocol http2 --no-autoupdate > "$BGE_LOG" 2>&1 < /dev/null &

echo "[WAIT] Waiting up to 30s for trycloudflare.com URLs..."
LLM_URL=""
BGE_URL=""
for i in $(seq 1 30); do
  if [ -z "$LLM_URL" ]; then
    LLM_URL="$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' "$LLM_LOG" | head -n 1 || true)"
  fi
  if [ -z "$BGE_URL" ]; then
    BGE_URL="$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' "$BGE_LOG" | head -n 1 || true)"
  fi
  if [ -n "$LLM_URL" ] && [ -n "$BGE_URL" ]; then
    break
  fi
  sleep 1
done

if [ -z "$LLM_URL" ] || [ -z "$BGE_URL" ]; then
  echo "[ERROR] Failed to obtain both tunnel URLs within 30s."
  echo "--- LLM LOG ---"
  tail -n 20 "$LLM_LOG" || true
  echo "--- BGE LOG ---"
  tail -n 20 "$BGE_LOG" || true
  exit 1
fi

{
  echo "LLM_TUNNEL_URL=$LLM_URL"
  echo "BGE_TUNNEL_URL=$BGE_URL"
} > "$URLS_FILE"
echo "$URLS_FILE updated:"
cat "$URLS_FILE"

echo "[WAIT] Waiting 4s for tunnel DNS propagation..."
sleep 4

echo "[VERIFY] Public HTTPS auth checks (retries allowed for fresh DNS)..."
probe_code() {
  local code="000"
  for attempt in $(seq 1 5); do
    code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 15 "$@" || echo 000)"
    if [ "$code" != "000" ] && [ "$code" != "530" ] && [ "$code" != "502" ]; then
      echo "$code"
      return 0
    fi
    sleep 2
  done
  echo "$code"
}

C_LLM_NOKEY="$(probe_code -H "Content-Type: application/json" -d "{\"model\":\"${LLM_NAME}\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":1}" "${LLM_URL}/v1/chat/completions")"
C_LLM_GOOD="$(probe_code -H "Authorization: Bearer ${LOCAL_API_KEY}" -H "Content-Type: application/json" -d "{\"model\":\"${LLM_NAME}\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":1}" "${LLM_URL}/v1/chat/completions")"
C_BGE_HEALTH="$(curl -s --max-time 10 "${BGE_URL}/healthz" || echo FAIL)"
C_EMB_NOKEY="$(probe_code -H "Content-Type: application/json" -d '{"input":["test"]}' "${BGE_URL}/v1/embeddings")"
C_EMB_GOOD="$(probe_code -H "Authorization: Bearer ${LOCAL_API_KEY}" -H "Content-Type: application/json" -d '{"input":["test"]}' "${BGE_URL}/v1/embeddings")"
C_RR_NOKEY="$(probe_code -H "Content-Type: application/json" -d '{"query":"a","documents":["b"]}' "${BGE_URL}/v1/rerank")"
C_RR_GOOD="$(probe_code -H "Authorization: Bearer ${LOCAL_API_KEY}" -H "Content-Type: application/json" -d '{"query":"a","documents":["b"]}' "${BGE_URL}/v1/rerank")"

echo "  LLM /v1/chat/completions: nokey=${C_LLM_NOKEY} (expect 400/401/403), goodkey=${C_LLM_GOOD} (expect 200)"
echo "  BGE /healthz: ${C_BGE_HEALTH}"
echo "  BGE /v1/embeddings: nokey=${C_EMB_NOKEY} (expect 401), goodkey=${C_EMB_GOOD} (expect 200)"
echo "  BGE /v1/rerank: nokey=${C_RR_NOKEY} (expect 401), goodkey=${C_RR_GOOD} (expect 200)"

if [[ "$C_LLM_NOKEY" != "400" && "$C_LLM_NOKEY" != "401" && "$C_LLM_NOKEY" != "403" ]] || [ "$C_LLM_GOOD" != "200" ] || [ "$C_EMB_NOKEY" != "401" ] || [ "$C_EMB_GOOD" != "200" ] || [ "$C_RR_NOKEY" != "401" ] || [ "$C_RR_GOOD" != "200" ]; then
  echo "[ERROR] Public tunnel auth check failed!"
  exit 1
fi

echo "ALL_TUNNELS_VERIFIED"
