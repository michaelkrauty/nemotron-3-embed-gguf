#!/usr/bin/env bash
# Launch stock llama-server for Nemotron-3-Embed-1B embeddings.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
server="${LLAMA_SERVER:-llama-server}"
model="${MODEL:-$root/artifacts/Nemotron-3-Embed-1B-Q8_0.gguf}"
host="${HOST:-127.0.0.1}"
port="${PORT:-8080}"
ngl="${NGL:-0}"
ctx="${CTX:-4096}"

# Noncausal attention requires the full prefixed input to fit in one physical
# microbatch (-ub). Set NGL=99 (and pass -fa on -nkvo) for CUDA serving.
exec "$server" -m "$model" --alias nemotron --embedding --embd-normalize 2 \
  -ngl "$ngl" -c "$ctx" -b "$ctx" -ub "$ctx" -np 1 \
  --host "$host" --port "$port" "$@"
