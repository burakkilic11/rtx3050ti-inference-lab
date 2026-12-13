#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ( $1 != eager && $1 != graph ) ]]; then
  printf 'Usage: %s {eager|graph}\n' "$0" >&2
  exit 2
fi

model_dir="${MODEL_DIR:-$HOME/vllm-lab/models/AxionML-Qwen3.5-2B-NVFP4}"
if [[ ! -f "$model_dir/config.json" ]]; then
  printf 'Model config not found at %s/config.json. Set MODEL_DIR to the checkpoint directory.\n' "$model_dir" >&2
  exit 1
fi
model_dir="$(cd -- "$model_dir" && pwd -P)"

docker=(docker)
if [[ "${DOCKER_SUDO:-0}" == 1 ]]; then
  docker=(sudo docker)
fi

mode_flags=()
if [[ "$1" == eager ]]; then
  mode_flags+=(--enforce-eager)
fi

exec "${docker[@]}" run --rm --pull=never --name vllm-axion \
  --runtime=nvidia --gpus all --shm-size=1g \
  -p 127.0.0.1:8000:8000 \
  --mount "type=bind,source=$model_dir,target=/model,readonly" \
  vllm/vllm-openai:v0.35.0 \
  --model /model --served-model-name axion-2b \
  --language-model-only --dtype bfloat16 \
  --gpu-memory-utilization 0.75 --kv-cache-memory-bytes 536870912 \
  --max-model-len 1024 --max-num-seqs 1 --max-num-batched-tokens 1024 \
  "${mode_flags[@]}"
