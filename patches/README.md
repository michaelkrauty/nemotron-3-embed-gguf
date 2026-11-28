# Optional llama.cpp patches

These opt-in C++/CUDA patches were authored against llama.cpp commit `f7b384c1e5c5b2c5b321a4a7cefea04b15b54cb7`. They are not required for standard serving with stock llama.cpp.

| Patch | Purpose | `git apply --check` |
| --- | --- | --- |
| `embedding-only.patch` | Opt in via `LLAMA_MISTRAL3_EMBED_ONLY=1` to skip the unused vocabulary logits matmul for noncausal mean-pooled embeddings. | Clean on `f7b384c` and `e0f142d5d` |
| `embedding-request-error.patch` | Return HTTP 400 (`ERROR_TYPE_INVALID_REQUEST`) instead of HTTP 500 when an input exceeds the physical microbatch (`-ub`). | Clean on `f7b384c` and `e0f142d5d` |
| `vector-fa.patch` | Opt in via `GGML_CUDA_FA_FORCE_VEC=1` to select the FP32-accumulating CUDA Flash Attention vector kernel for eligible head-128, GQA-3, F16-KV tensors. | Clean on `f7b384c` and `e0f142d5d` |

Patch apply checks verified clean application on both `f7b384c` and stock build `e0f142d5d` (0.8.0-dev build 12005); they were not built or benchmarked on `e0f142d5d`. Apply from a llama.cpp checkout with `git apply /path/to/patches/<name>.patch`, inspect, and test before use.
