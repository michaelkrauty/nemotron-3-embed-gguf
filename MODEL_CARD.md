---
license: other
license_name: openmdw-1.1
license_link: LICENSE
base_model: nvidia/Nemotron-3-Embed-1B-BF16
base_model_relation: quantized
pipeline_tag: feature-extraction
library_name: gguf
tags:
  - gguf
  - llama.cpp
  - embeddings
  - text-embeddings
  - retrieval
  - nemotron
  - mistral3
language:
  - multilingual
  - en
  - ar
  - as
  - bn
  - bg
  - zh
  - da
  - nl
  - fi
  - fr
  - de
  - hi
  - id
  - it
  - ja
  - ko
  - ms
  - mr
  - ne
  - "no"
  - fa
  - pt
  - ro
  - ru
  - es
  - sw
  - sv
  - ta
  - te
  - th
  - uk
  - ur
  - vi
---

# Nemotron-3-Embed-1B GGUF

GGUF conversions and quantizations of NVIDIA’s [Nemotron-3-Embed-1B-BF16](https://huggingface.co/nvidia/Nemotron-3-Embed-1B-BF16) (revision `c0c9fea93ea424587517f2c59e20db9f1d6bf615`), a multilingual bidirectional text encoder for retrieval and semantic search. No additional training was performed.

Conversion scripts, tensor audit tooling, embedding validation harness, and optional `llama.cpp` patches are open-sourced at [github.com/michaelkrauty/nemotron-3-embed-gguf](https://github.com/michaelkrauty/nemotron-3-embed-gguf).

Prefix queries with `query: ` and indexed documents with `passage: `. Mean pooling includes the prefix, and outputs are 2,048-dimensional L2-normalized vectors.

## Quickstart (`llama.cpp`)

Requires a stock `llama.cpp` build with Nemotron-3-Embed (`mistral3` noncausal) support (merged in [llama.cpp #30877](https://github.com/ggml-org/llama.cpp/pull/30877), verified on `e0f142d5d`, 0.8.0-dev build 12005).

```sh
llama-server -hf michaelkrauty/Nemotron-3-Embed-1B-GGUF:Q8_0 --embedding \
  -np 1 -c 4096 -b 4096 -ub 4096 -ngl 99 -t 4 -fa on -nkvo \
  --host 127.0.0.1 --port 8080

curl -sS http://127.0.0.1:8080/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"input":"query: How do bees communicate?"}'
```

Or replace `-hf michaelkrauty/Nemotron-3-Embed-1B-GGUF:Q8_0` with `-m Nemotron-3-Embed-1B-Q8_0.gguf` for a pre-downloaded local file.

Because attention is bidirectional (noncausal), the entire prefixed input must fit inside one physical microbatch (`-ub`). Set `-c`, `-b`, and `-ub` to at least your maximum prefixed token count and start with `-np 1`.

## Quantization & Vector Fidelity

Both `F32` and `BF16` passed independent tensor-by-tensor lossless audits against NVIDIA’s source `model.safetensors` (146/146 tensors bit-exact after RoPE row interleaving; all architectural and tokenizer metadata verified). Quantized variants (`Q8_0` through `Q4_K_M`) were produced from `F32` via `llama-quantize` without an importance matrix.

Embeddings below were measured on stock `llama.cpp` `e0f142d5d` (0.8.0-dev build 12005, RTX 4090, `-np 1 -c N -b N -ub N -ngl 99 -t 4 -nkvo`, F16 KV) against Hugging Face FP32 reference embeddings (TF32 disabled, L2-normalized masked mean pooling). Latency covers `/tokenize` and `/v1/embeddings` HTTP calls without warmup; process VRAM was sampled every 250 ms.

### Short suite (28 multilingual & edge inputs, `-c 256`, Flash Attention on)

All 6 formats matched all 28 Hugging Face token-ID sequences exactly; L2 vector norms ranged from `0.999999940` to `1.000000040`.

| Format | Size (GB) | Mean cosine | Min. cosine | Mean time (s) | Sampled peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `F32` | 4.572 | 0.999999822 | 0.999999125 | 0.016 | 4,830 |
| `BF16` | 2.290 | 0.999988525 | 0.999859964 | 0.017 | 2,656 |
| `Q8_0` | 1.220 | 0.999766266 | 0.998883402 | 0.011 | 1,640 |
| `Q6_K` | 0.944 | 0.998946525 | 0.992899218 | 0.012 | 1,376 |
| `Q5_K_M` | 0.844 | 0.996991001 | 0.989784743 | 0.013 | 1,282 |
| `Q4_K_M` | 0.749 | 0.990772550 | 0.966718115 | 0.012 | 1,192 |

`Q8_0` is the recommended default for most workloads; `BF16` matches the native checkpoint precision.

### Long context (4,096 and 32,768 tokens, natural SciFact passages)

Token IDs matched Hugging Face exactly on both long fixtures (`Q8_0` verified via `/tokenize`).

| Format | HF tokens | FA | Cosine | Time (s) | Sampled peak VRAM (MiB) |
| --- | ---: | --- | ---: | ---: | ---: |
| `BF16` | 4,096 | on | 0.999994466 | 0.269 | 3,028 |
| `BF16` | 4,096 | off | 0.999998422 | 20.922 | 3,090 |
| `BF16` | 32,768 | on | 0.997968206 | 4.390 | 8,386 |
| `BF16` | 32,768 | off | aborted (host RAM) | — | — |
| `Q8_0` | 4,096 | on | 0.999776324 | 0.259 | 2,116 |
| `Q8_0` | 4,096 | off | 0.999769643 | 26.680 | 2,068 |
| `Q8_0` | 32,768 | on | 0.997886717 | 3.601 | 7,186 |
| `Q8_0` | 32,768 | off | aborted (host RAM) | — | — |

## Known Limitations

- **Keep Flash Attention enabled at 32K (`-fa on`).** Disabling Flash Attention at 32,768 tokens materializes huge noncausal attention buffers (`BF16` exceeded ~105 GiB host RAM and was aborted).
- **Pre-tokenizer edge cases.** These GGUFs use stock `llama.cpp`'s `pixtral`/`tekken` pre-tokenizer (`tokenizer.ggml.pre = pixtral`). While all 28 short fixtures and both long fixtures matched Hugging Face token IDs, Tekken's regex approximation can differ from NVIDIA’s exact `tokenizer.json` on some contraction boundaries and combining marks (e.g., certain Hindi/Arabic sequences).
- **Scope of testing.** Measurements cover single-slot (`-np 1`) vector parity against HF FP32, not multi-slot ragged batching or full downstream retrieval benchmarks. Validate retrieval quality on your own corpus before migrating an index.

## Attribution and integrity

NVIDIA developed the source checkpoint (`nvidia/Nemotron-3-Embed-1B-BF16`). This distribution converts it to GGUF and adds quantized variants. Model materials are licensed under **NVIDIA OpenMDW 1.1** and incorporate material from Mistral AI’s [Ministral-3-3B-Instruct-2512](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512) under **Apache 2.0**. See the packaged `LICENSE`, `NOTICE`, and `THIRD_PARTY_NOTICES.md`.

Verify file integrity after download:

```sh
sha256sum -c SHA256SUMS
```
