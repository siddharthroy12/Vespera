#!/bin/bash
# Starts Gemma (llama.cpp) if needed, then the Pipecat voice agent at http://localhost:7860/client
cd "$(dirname "$0")"
if ! curl -s http://127.0.0.1:8081/health >/dev/null; then
  nohup llama-server -hf ggml-org/gemma-4-E2B-it-GGUF:Q4_0 --port 8081 -c 8192 --parallel 1 --reasoning off --no-mmproj > /tmp/llama-server.log 2>&1 &
  until curl -s http://127.0.0.1:8081/health | grep -q ok; do sleep 1; done
fi
exec .venv/bin/python bot.py "$@"
