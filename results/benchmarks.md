# Benchmark results

Environment reported for this lab was an RTX 3050 Ti Laptop GPU, WSL 2 Ubuntu, the `vllm/vllm-openai:v0.35.0` image, and the AxionML Qwen3.5-2B NVFP4 checkpoint in text-only mode.

## Matched runs

Both runs used `vllm bench serve` with the `random` dataset, seed 0, 256 input tokens per request, 128 requested output tokens, `--ignore-eos`, and one explicit warmup. The client used the same model and tokenizer and left sampling temperature at the server default. See the [matched procedure](../README.md#run-the-matched-benchmark).

| Metric | Forced eager | CUDA Graph preset |
| --- | ---: | ---: |
| Successful requests | 3 | 3 |
| Failed requests | 0 | 0 |
| Configured request concurrency | 1 | 1 |
| Total input tokens | 768 | 768 |
| Total output tokens | 384 | 384 |
| Benchmark duration | 9.51 s | 4.51 s |
| Output token throughput | 40.37 tok/s | 85.07 tok/s |
| Mean time to first token (TTFT) | 70.44 ms | 78.30 ms |
| Mean time per output token (TPOT) | 24.41 ms | 11.23 ms |

In this sample, output throughput was **2.11×** as high with the CUDA Graph preset. Mean TPOT fell **54.0%**, and mean TTFT rose **7.86 ms**. These are point measurements from one run per preset and three measured requests per run.

The graph run came first. Its startup log reported `enforce_eager=False`, `CompilationMode.NONE`, `FULL_AND_PIECEWISE`, and successful graph capture in about 1 second using 0.01 GiB. The eager rerun logged `enforce_eager=True`, `CompilationMode.NONE`, and CUDA Graph mode `NONE`. vLLM also toggled kernel JIT warmup with the preset. The benchmark measures the preset change as a whole. Per-request graph replay would require runtime instrumentation to confirm.

## Extended CUDA Graph baseline

This follow-up used the CUDA Graph preset with profiling disabled, 20 measured requests, three warmups, and the same seed, token lengths, and concurrency limit as the matched runs. Use this baseline when comparing future single-request optimizations. See the [separate decode profile](decode-profile.md) for GPU kernel timings.

| Metric | CUDA Graph preset |
| --- | ---: |
| Successful requests | 20 |
| Failed requests | 0 |
| Configured request concurrency | 1 |
| Total input tokens | 5,120 |
| Total output tokens | 2,560 |
| Benchmark duration | 29.69 s |
| Output token throughput | 86.21 tok/s |
| Mean TTFT | 67.10 ms |
| Mean TPOT | 11.16 ms |

## Historical eager run

An earlier, exploratory eager measurement using a different benchmark script recorded 8 successful requests, 1,178 input tokens, 1,024 output tokens, 41.05 output tok/s, 82.54 ms mean TTFT, and 23.90 ms mean TPOT. The matched comparison uses the eager rerun above.
