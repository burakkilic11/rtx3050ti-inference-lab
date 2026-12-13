#!/usr/bin/env bash
set -euo pipefail

docker=(docker)
if [[ "${DOCKER_SUDO:-0}" == 1 ]]; then
  docker=(sudo docker)
fi

exec "${docker[@]}" exec vllm-axion vllm bench serve \
  --model axion-2b --tokenizer /model \
  --dataset-name random --random-input-len 256 --random-output-len 128 \
  --num-prompts 3 --max-concurrency 1 --num-warmups 1 --ignore-eos
