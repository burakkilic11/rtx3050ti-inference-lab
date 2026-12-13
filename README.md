# RTX 3050 Ti Inference Optimization Lab

A single-request vLLM lab for Qwen3.5-2B NVFP4 on an NVIDIA GeForce RTX 3050 Ti Laptop GPU. The first experiment compares forced eager execution with the CUDA Graph path selected by vLLM 0.35.0 on WSL 2 Ubuntu.

In the matched benchmark, the CUDA Graph preset delivered **85.07 output tokens/s versus 40.37 in forced eager mode**, a **2.11×** increase. Mean time per output token dropped from **24.41 ms to 11.23 ms**, while mean time to the first token rose from **70.44 ms to 78.30 ms**. Each run measured three 256-token prompts with 128 generated tokens each and one active request. See the [benchmark results](results/benchmarks.md) for the full setup and measurements.

## Run locally

Use Bash on WSL 2 or Linux, Docker with the NVIDIA runtime, and a local copy of the [AxionML Qwen3.5-2B NVFP4 checkpoint](https://huggingface.co/AxionML/Qwen3.5-2B-NVFP4). The scripts default to `~/vllm-lab/models/AxionML-Qwen3.5-2B-NVFP4`. Set `MODEL_DIR` to use a different directory. The model directory is mounted read-only. See the [NVIDIA WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html) and the [vLLM Docker guide](https://docs.vllm.ai/en/v0.35.0/deployment/docker/) for setup.

From the repo directory, pull the pinned server image once if needed.

```bash
docker pull vllm/vllm-openai:v0.35.0
```

Use `sudo docker pull` and prefix the script commands with `DOCKER_SUDO=1` if your Docker setup requires sudo. For a checkpoint in a different location, use `MODEL_DIR=/absolute/path/to/checkpoint bash scripts/serve.sh eager`.

### Run the matched benchmark

1. Start the eager server in the first terminal and wait for `Application startup complete`.

   ```bash
   bash scripts/serve.sh eager
   ```

2. From the repo directory in a second terminal, save the benchmark output.

   ```bash
   mkdir -p runs
   bash scripts/benchmark.sh 2>&1 | tee runs/eager.txt
   ```

3. Press `Ctrl+C` in the first terminal to stop the eager server. Start the graph run in that terminal and wait for startup to complete.

   ```bash
   bash scripts/serve.sh graph
   ```

4. Run the same benchmark in the second terminal.

   ```bash
   bash scripts/benchmark.sh 2>&1 | tee runs/graph.txt
   ```

Each measured run uses three generated prompts of 256 input tokens, 128 output tokens per request, one request at a time, and one explicit warmup. Check for three successes and zero failures. Compare `Mean TPOT (ms)` for decode, `Mean TTFT (ms)` for the first token, and `Output token throughput (tok/s)` for the full request workload. [vLLM benchmark options](https://docs.vllm.ai/en/v0.35.0/cli/bench/serve/)

Both server modes use the same checkpoint, BF16 compute dtype, a 512 MiB cache budget, a 1,024-token context limit and a one-sequence scheduler limit. The eager preset adds `--enforce-eager`. Check the graph run's startup output for the selected `cudagraph_mode` and completed capture. The measured RTX 3050 Ti run captured graphs in `FULL_AND_PIECEWISE` mode with `CompilationMode.NONE`. [vLLM engine flags](https://docs.vllm.ai/en/v0.35.0/cli/serve/#-enforce-eager-no-enforce-eager)

## Model and kernels

The text decoder has 24 layers. Each group of four contains three Gated DeltaNet layers and one full-attention layer. This run used Marlin W4A16 for 114 projections, Triton/FLA for GDN prefill, FlashAttention 2 for full attention, and FlashInfer for top-k/top-p sampling. See the [architecture and inference diagrams](docs/architecture.md).

## Decode profiling

In the 512-output-token experiment, an early and a late decode profile both attributed **about 94% of self CUDA time** to the BF16 output projection and the Marlin projections. Mean TPOT was **11.20 ms** with profiling disabled. See the [early and late kernel timings](results/decode-profile.md#512-output-token-profile) and the [128-versus-512 benchmark](results/benchmarks.md#extended-cuda-graph-baseline).

An isolated LM head test with the checkpoint's BF16 weights measured **187.78 GB/s of DRAM reads** and **98.04% of the sustained DRAM peak** reported by Nsight Compute. See the [three hardware-counter measurements](results/lm-head-counters.md).
