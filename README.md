# Vespera

A personal voice agent that runs entirely on this Mac.

Pipeline (Pipecat, over WebRTC): Silero VAD → Parakeet TDT 0.6B v3 → Gemma 4 E2B (llama.cpp) → Kokoro-82M.

## Requirements
Apple Silicon Mac, `uv`, and `llama.cpp` (`brew install uv llama.cpp`). Models download on first run.

## Setup
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

## Run
```bash
./run.sh
```
Then open http://localhost:7860/client. `run.sh` starts `llama-server` on port 8081 if it isn't running; it keeps running after you stop the bot (`pkill -f "llama-server.*--port 8081"`).

## Files
- `bot.py`: pipeline and voice choice
- `bot_prompt.py`: system prompt (personality)
- `memory_eval.py`: checks how well the memory step sorts messages into save / forget / none
- `memory.py`: long-term memory (SQLite in `data/memory.db`): saves facts after each reply, handles "forget ...", and summarizes each call
- `services.py`: Parakeet speech-to-text and Kokoro text-to-speech services
