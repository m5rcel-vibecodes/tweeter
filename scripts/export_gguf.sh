#!/usr/bin/env bash
# Convert a trained Tweeter model to GGUF so it runs in llama.cpp, Ollama or LM Studio.
#
#   scripts/export_gguf.sh [MODEL_DIR] [OUTTYPE]
#
# OUTTYPE: q8_0 (default, ~145 MB for 135M params), f16, bf16 or f32.
# For 4-bit (Q4_K_M) build llama.cpp and run its llama-quantize afterwards (see README).
set -euo pipefail

MODEL_DIR="${1:-outputs/tweeter-chat/final}"
OUTTYPE="${2:-q8_0}"
OUT="${MODEL_DIR%/}/tweeter-${OUTTYPE}.gguf"
LLAMA_CPP="${LLAMA_CPP:-llama.cpp}"

if [ ! -d "$LLAMA_CPP" ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA_CPP"
fi
python -m pip install -q "$LLAMA_CPP/gguf-py" sentencepiece safetensors
python "$LLAMA_CPP/convert_hf_to_gguf.py" "$MODEL_DIR" --outtype "$OUTTYPE" --outfile "$OUT"
echo "Wrote $OUT"
echo 'Run it with Ollama:  ollama create tweeter -f Modelfile && ollama run tweeter "write a tweet about #ai"'
