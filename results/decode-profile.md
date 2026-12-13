# CUDA Graph decode profile

The profiles measure how the RTX 3050 Ti spends GPU time after the first token of Qwen3.5-2B NVFP4 on WSL 2 with vLLM 0.35.0 and the CUDA Graph preset. The [extended benchmark](benchmarks.md#extended-cuda-graph-baseline) records end-to-end speed with the profiler disabled.

## 512-output-token profile

The profiling client sent the same 256-token prompt in two separate requests, each of which produced 512 output tokens. It used a fixed sampling seed and skipped 8 engine iterations before the early capture and 384 before the late capture. The late window starts beyond the first 576-token full-attention cache block. Both recorded windows contain **24 single-token decode steps**.

| GPU operation | Calls per window | Early self CUDA total | Late self CUDA total | Early per step | Late per step |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 output projection, attributed to the LM head | 24 | 132.188 ms | 131.250 ms | 5.508 ms | 5.469 ms |
| Marlin W4A16 projections, two kernel variants combined | 2,736 | 123.389 ms | 121.051 ms | 5.141 ms | 5.044 ms |
| Gated DeltaNet recurrent update | 432 | 4.298 ms | 4.077 ms | 0.179 ms | 0.170 ms |
| Full-attention calculation and partial-result merge | 288 | 2.593 ms | 3.420 ms | 0.108 ms | 0.143 ms |
| Write new K/V values to the full-attention cache | 144 | 0.298 ms | 0.269 ms | 0.012 ms | 0.011 ms |
| Gumbel sampling operation | 24 | 0.283 ms | 0.261 ms | 0.012 ms | 0.011 ms |

The BF16 output projection and Marlin account for about **94% of self CUDA time in both windows**. Full-attention calculation and merging take about **35 µs more per step** in the late window. The separate 20-request, 512-output-token benchmark measured **88.09 output tok/s** and **11.20 ms mean TPOT** with the profiler disabled. Each profile window is one sample, and per-step kernel times are averages over the recorded window.

## 64-output-token pilot

The initial profile recorded 24 single-token decode steps from a 256-input-token, 64-output-token request. The benchmark client used one explicit warmup.

`Self CUDA` is the time the profiler attributes directly to the listed operation. For each row, divide its total by 24 to get the time per recorded decode step. The call count includes all layers and all 24 steps.

| GPU operation | Profiler kernel or event | Calls | Self CUDA total | Per decode step | Share of self CUDA |
| --- | --- | ---: | ---: | ---: | ---: |
| BF16 output projection, attributed to the LM head | `gemv2T_kernel_val` | 24 | 130.833 ms | 5.451 ms | 49.28% |
| Marlin W4A16 projections, two kernel variants combined | `marlin::Marlin` | 2,736 | 120.707 ms | 5.029 ms | 45.47% |
| Gated DeltaNet recurrent update | `fused_recurrent_gated_delta_rule_packed_decode_kernel` | 432 | 4.051 ms | 0.169 ms | 1.53% |
| Full-attention calculation and partial-result merge | `flash_fwd_splitkv_kernel` + `flash_fwd_splitkv_combine_kernel` | 288 | 2.312 ms | 0.096 ms | 0.87% |
| Write new K/V values to the full-attention cache | `reshape_and_cache_flash_kernel` | 144 | 0.265 ms | 0.011 ms | 0.10% |
| Gumbel sampling operation | `_gumbel_sample_kernel` | 24 | 0.260 ms | 0.011 ms | 0.10% |

Both tables show selected operations. The `aten::mm` row and its `gemv2T_kernel_val` child describe the same matrix-vector multiply, so each table counts the kernel once. The `execute_context_0(0)_generation_1(1)` range aggregates model work and is also left out of the kernel tables. Shares for grouped rows are sums of the profiler's rounded percentages.

The LM head turns one 2,048-element hidden state into scores for 248,320 possible tokens. The profile shows one BF16 GEMV per step, consistent with the model's output projection. The [isolated hardware-counter test](lm-head-counters.md) ran the matching kernel with the checkpoint's BF16 weights and measured its VRAM traffic. [Checkpoint configuration](https://huggingface.co/AxionML/Qwen3.5-2B-NVFP4/blob/main/config.json) · [vLLM output projection](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/models/qwen3_5.py)

The FlashAttention rows cover the two attention kernels shown in each trace. Their linear projections are counted in the Marlin rows.

## Reproduce the profile

Use the Docker options in [`scripts/serve.sh`](../scripts/serve.sh) for the `graph` preset. Create a writable output directory and add this bind mount **before the image name**.

```bash
mkdir -p "$HOME/vllm-lab/profiles/graph-decode"
```

```bash
--mount "type=bind,source=$HOME/vllm-lab/profiles/graph-decode,target=/profiles"
```

Add this vLLM option **after the image name**, alongside the other server flags. It skips the first eight engine iterations and captures up to 24 after that. [vLLM profiler options](https://docs.vllm.ai/en/v0.35.0/api/vllm/config/profiler/)

```bash
--profiler-config '{"profiler":"torch","torch_profiler_dir":"/profiles","delay_iterations":8,"max_iterations":24,"ignore_frontend":true}'
```

Once the server is ready, run the client and read the kernel summary.

```bash
docker exec vllm-axion vllm bench serve \
  --model axion-2b --tokenizer /model \
  --dataset-name random --random-input-len 256 --random-output-len 64 \
  --num-prompts 1 --max-concurrency 1 --num-warmups 1 --ignore-eos --profile

find "$HOME/vllm-lab/profiles/graph-decode" -maxdepth 1 \
  -name '*profiler_out*.txt' -exec head -n 35 {} \;
```

The instrumented client reported 16.06 output tokens/s and 62.16 ms mean TPOT. Use the uninstrumented baseline of 86.21 output tokens/s and 11.16 ms mean TPOT for performance comparisons. [vLLM profiling guide](https://docs.vllm.ai/en/v0.35.0/contributing/profiling/)

### Capture early and late windows in a longer response

Run the [512-token benchmark](benchmarks.md#extended-cuda-graph-baseline) to warm the profiler-enabled server. From the repo directory, run the profiling client inside the container. It sends the same 256-token prompt and asks for 512 output tokens twice. It skips 8 engine iterations for the early window and 384 for the late window, then captures 24 iterations in each. With the lab's 576-token cache blocks, the late window is beyond the first full-attention block.

```bash
docker exec -i vllm-axion python3 - < scripts/profile-long-decode.py

find "$HOME/vllm-lab/profiles/graph-decode" -maxdepth 1 \
  -name 'out512-*profiler_out*.txt' -print -exec head -n 35 {} \;
```
