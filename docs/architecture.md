# Qwen3.5-2B inference on RTX 3050 Ti

These diagrams describe the text-only route selected in the vLLM 0.35.0 startup logs. The [checkpoint configuration](https://huggingface.co/AxionML/Qwen3.5-2B-NVFP4/blob/main/config.json) supplies the head counts, hidden dimensions, layer types, and tied embeddings.

## Text decoder

The numbered cells follow decoder execution order, from left to right and top to bottom. GDN is Gated DeltaNet, a linear-attention layer with recurrent state. GQA is grouped-query attention, used by the full-attention layers. [Qwen model card](https://huggingface.co/Qwen/Qwen3.5-2B)

![Qwen3.5-2B text decoder architecture and the sequence of GDN and GQA layers](assets/model-architecture.svg)

## Weights and GEMM

On this Ampere GPU, Marlin consumes compressed NVFP4 weights with BF16 activations for the selected linear projections. The 114 modules consist of 54 GDN projections, 12 full-attention projections and 48 MLP projections. The startup backend table lists the token embedding and 18 Conv1D modules with BF16 weights. [vLLM ModelOpt documentation](https://docs.vllm.ai/en/v0.35.0/features/quantization/modelopt/)

![The NVFP4 checkpoint, GPU model memory, and the modules assigned to Marlin or BF16](assets/weight-path.svg)

## Prefill and decode

Prefill processes the uncached prompt and selects the first output token. Decode consumes the previous token and updates both the GDN state and the full-attention K/V cache. Triton/FLA was selected for GDN **prefill**. The decode diagram shows state updates at operation level because the run captured a startup log. [vLLM GDN implementation](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py)

![Prefill route with Triton/FLA and FlashAttention 2 writing their respective states](assets/prefill.svg)

![Decode route reading and updating those states, with a loop for the selected token](assets/decode.svg)
