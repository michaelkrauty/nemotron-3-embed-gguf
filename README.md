# Nemotron-3-Embed-1B GGUF

Reproducible GGUF conversion, lossless tensor auditing, quantization evaluation, and reference embedding validation for NVIDIA’s [Nemotron-3-Embed-1B-BF16](https://huggingface.co/nvidia/Nemotron-3-Embed-1B-BF16) on `llama.cpp`.

Pre-converted GGUF weights (`F32`, `BF16`, `Q8_0`, `Q6_K`, `Q5_K_M`, `Q4_K_M`) are published on Hugging Face at [michaelkrauty/Nemotron-3-Embed-1B-GGUF](https://huggingface.co/michaelkrauty/Nemotron-3-Embed-1B-GGUF). See [MODEL_CARD.md](MODEL_CARD.md) for the model card, full 4K/32K results, serving guide, and upstream attribution.

## Highlights

- **Byte-for-byte reproducible conversion:** `convert.py` validates the bidirectional `Ministral3Model` checkpoint, tokenizer schema, and prefix-inclusive mean-pooling config, reproducing the released `BF16` and `F32` GGUFs with identical SHA-256 digests on both `llama.cpp` `f7b384c` and `e0f142d5d` (matching stock upstream `convert_hf_to_gguf.py` after [#30877](https://github.com/ggml-org/llama.cpp/pull/30877) across all 146 tensors and metadata keys except `general.name`).
- **Independent lossless tensor audit:** `audit_tensors.py` verifies all 146 tensors directly against `model.safetensors` (including HF-to-GGML RoPE row interleaving for Q/K projections) and checks all architectural, RoPE/YaRN, pooling, and special-token metadata keys. Both `F32` and `BF16` pass with zero numerical error.
- **End-to-end embedding validation:** `validate.py` compares `llama-server` outputs against Hugging Face FP32 reference embeddings (TF32 disabled), checking token-ID parity, cosine similarity, score/ranking preservation, batch consistency, and empty-input rejection.
- **Optional C++/CUDA runtime patches:** [patches/](patches/README.md) provides three focused opt-in patches for logits suppression, HTTP 400 batch-overflow errors, and FP32-accumulating CUDA Flash Attention kernel selection.

## Short-suite verification (stock `llama.cpp`)

Measured on stock `llama.cpp` `e0f142d5d` (0.8.0-dev build 12005, RTX 4090, `-np 1 -c 256 -b 256 -ub 256 -ngl 99 -t 4 -fa on -nkvo`) over 28 multilingual and edge inputs against Hugging Face FP32 reference embeddings. Sizes are decimal GB; VRAM is a 250 ms sampled process peak. See [MODEL_CARD.md](MODEL_CARD.md) for 4K and 32K measurements.

| Format | GB | Tensor types (count) | Mean cosine | Min cosine | Max abs. error | Peak MiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `F32` | 4.572 | F32 (146) | 0.999999822 | 0.999999125 | 0.000312912 | 4,830 |
| `BF16` | 2.290 | BF16 (113), F32 (33) | 0.999988525 | 0.999859964 | 0.004092399 | 2,656 |
| `Q8_0` | 1.220 | Q8_0 (113), F32 (33) | 0.999766266 | 0.998883402 | 0.015149534 | 1,640 |
| `Q6_K` | 0.944 | Q6_K (113), F32 (33) | 0.998946525 | 0.992899218 | 0.027565688 | 1,376 |
| `Q5_K_M` | 0.844 | Q5_K (96), Q6_K (17), F32 (33) | 0.996991001 | 0.989784743 | 0.034708560 | 1,282 |
| `Q4_K_M` | 0.749 | Q4_K (96), Q6_K (17), F32 (33) | 0.990772550 | 0.966718115 | 0.055192881 | 1,192 |

All formats matched all 28 token-ID sequences with L2 norms between `0.999999940` and `1.000000040`. At 32,768 tokens with Flash Attention on, `BF16` reached `0.997968` cosine (`8,386 MiB` peak) and `Q8_0` reached `0.997887` cosine (`7,186 MiB` peak); disabling Flash Attention at 32K exceeded ~105 GiB host RAM and was aborted. Array inputs matched single-input vectors identically under `-np 1`; concurrent multi-slot batching was not tested.

## Runtime compatibility

[llama.cpp #30877](https://github.com/ggml-org/llama.cpp/pull/30877) merged upstream Nemotron-3/3.5 Embed support (noncausal `Ministral3Model`, pooling metadata, BOS/EOS disabled). The released GGUFs use stock `pixtral` pre-tokenization (mapped to Tekken in `llama.cpp`), which matches all tested fixtures but can diverge from NVIDIA’s `tokenizer.json` on certain contraction boundaries and combining marks.

Because attention is noncausal, the entire prefixed input (`query: ` or `passage: `) must fit in one physical microbatch (`-ub`). Use the CUDA `llama-server` command in [MODEL_CARD.md](MODEL_CARD.md) or `./serve.sh` (configurable via `LLAMA_SERVER`, `MODEL`, `HOST`, `PORT`, `NGL`, `CTX`). If using the `llama-embedding` CLI directly, use `-c 512 -b 512 -ub 512` or larger (`-c 128 -b 128 -ub 128` triggered `GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max)` in stock build `e0f142d5d`).

See [patches/README.md](patches/README.md) for the three optional C++/CUDA patches (not required for standard serving and not used in the stock measurements above).

## Reproduce from source

1. Install Python 3.12 dependencies from [requirements.txt](requirements.txt) in a virtual environment (install a CUDA-enabled PyTorch wheel first if running GPU reference inference).
2. Clone `llama.cpp` into `vendor/llama.cpp` (or pass `--llama-cpp /path/to/llama.cpp`) and download NVIDIA’s pinned revision (`c0c9fea93ea424587517f2c59e20db9f1d6bf615`) to `models/nvidia`. Compare hashes against [provenance.json](provenance.json).

```sh
mkdir -p artifacts
sha256sum models/nvidia/model.safetensors models/nvidia/tokenizer.json

python convert.py models/nvidia artifacts/Nemotron-3-Embed-1B-F32.gguf --outtype f32
python convert.py models/nvidia artifacts/Nemotron-3-Embed-1B-BF16.gguf --outtype bf16

python audit_tensors.py models/nvidia artifacts/Nemotron-3-Embed-1B-F32.gguf \
  --output results/tensor-audit-f32.json
python audit_tensors.py models/nvidia artifacts/Nemotron-3-Embed-1B-BF16.gguf \
  --output results/tensor-audit-bf16.json

llama-quantize artifacts/Nemotron-3-Embed-1B-F32.gguf \
  artifacts/Nemotron-3-Embed-1B-Q8_0.gguf Q8_0 4
```

## Validate embeddings

Generate Hugging Face FP32 reference embeddings before launching `llama-server` to avoid GPU memory contention, then compare against the server endpoint:

```sh
python validate.py reference --model models/nvidia --dtype float32 --subset short \
  --output results/hf-fp32-short

NGL=99 ./serve.sh -fa on -nkvo &
python validate.py compare --reference results/hf-fp32-short \
  --url http://127.0.0.1:8080 --label stock-q8 \
  --report results/stock-q8-short.json

python -m unittest discover -v
```

## License

Project code, patches, and documentation are [MIT-licensed](LICENSE). Model weights and GGUF artifacts are governed by NVIDIA OpenMDW 1.1 and carry Mistral AI Apache 2.0 attribution; see [MODEL_CARD.md](MODEL_CARD.md#attribution-and-integrity) and the `LICENSE`, `NOTICE`, and `THIRD_PARTY_NOTICES.md` files distributed with the weights.
