# LM head hardware counters

An isolated BF16 LM head projection on the RTX 3050 Ti averaged **187.78 GB/s of DRAM reads** and **98.04% of the sustained DRAM peak** reported by Nsight Compute. Its mean kernel time was **5.461 ms**, close to the **5.469–5.508 ms** per step attributed to the BF16 projection in the [512-output-token vLLM profile](decode-profile.md#512-output-token-profile).

## Measured launches

| Kernel launch | DRAM read (bytes) | DRAM write (bytes) | Kernel duration (ms) | DRAM read bandwidth (GB/s) | Sustained DRAM peak (%) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,025,514,240 | 600,064 | 5.461472 | 187.77 | 98.04 |
| 2 | 1,025,457,152 | 614,144 | 5.461664 | 187.76 | 98.03 |
| 3 | 1,025,642,112 | 522,752 | 5.460896 | 187.82 | 98.05 |
| **Mean** | **1,025,537,835** | **578,987** | **5.461344** | **187.78** | **98.04** |

Read bandwidth is the measured read-byte count divided by the measured kernel duration, expressed in decimal GB/s. The last column is the separate Nsight Compute DRAM throughput metric. Mean byte counts are rounded to whole bytes. [NVIDIA metric guide](https://docs.nvidia.com/nsight-compute/ComputeTriage/)

## Measurement setup

The probe used WSL 2 Ubuntu, the `vllm/vllm-openai:v0.35.0` image, and Nsight Compute 2026.2.1. It loaded the checkpoint's shared token embedding and LM head weight as a `248,320 × 2,048` BF16 tensor. A synthetic `1 × 2,048` BF16 hidden state passed through `torch.nn.functional.linear` to produce `1 × 248,320` logits. After 12 warmup calls, Nsight Compute sampled three launches of the cuBLAS `gemv2T_kernel_val` kernel, which also appeared in the serving profile. The profiler ran with `--clock-control none --cache-control none`.

Counters collected were `dram__bytes_read.sum`, `dram__bytes_write.sum`, `gpu__time_duration.sum`, and `dram__throughput.avg.pct_of_peak_sustained_elapsed`. The table reports this isolated kernel experiment. The [serving benchmark](benchmarks.md#extended-cuda-graph-baseline) reports end-to-end generation.

Each launch read about **1.026 GB** from DRAM. With the kernel reaching about **98%** of the measured GPU's sustained DRAM peak, reducing the amount of weight data read per token is a promising optimization target for this single-token projection.
