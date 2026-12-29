#!/bin/sh
# Restarts the Ollama macOS app with the settings the evaluation judge needs: an 8-bit KV cache,
# which needs flash attention. The app reads them at launch, and launchctl setenv does not
# survive a reboot, so run this after one, before scoring.
set -eu

url="${OLLAMA_URL:-http://localhost:11434}"
log="${OLLAMA_LOG:-$HOME/.ollama/logs/server.log}"

launchctl setenv OLLAMA_FLASH_ATTENTION 1
launchctl setenv OLLAMA_KV_CACHE_TYPE q8_0

pkill -x Ollama || true
pkill -x ollama || true
for _ in $(seq 1 15); do
    pgrep -x ollama >/dev/null || break
    sleep 1
done

open -a Ollama
for _ in $(seq 1 30); do
    curl -sf "$url/api/version" >/dev/null && break
    sleep 2
done
if ! curl -sf "$url/api/version" >/dev/null; then
    echo "Ollama did not start at $url" >&2
    exit 1
fi

# The server logs its settings once at startup; the last two lines are from this start.
settings=$(grep -oE 'OLLAMA_(FLASH_ATTENTION|KV_CACHE_TYPE):[^ ]*' "$log" | tail -2)
echo "$settings"
if ! echo "$settings" | grep -q 'OLLAMA_FLASH_ATTENTION:true' \
    || ! echo "$settings" | grep -q 'OLLAMA_KV_CACHE_TYPE:q8_0'; then
    echo "Ollama started without the judge settings" >&2
    exit 1
fi
echo "Ollama is running with the judge settings"
