#!/usr/bin/env python3
"""Reference fidelity checks; these original cases are not a public benchmark.

Reference JSON stores exact texts/IDs; NPZ stores full float32 pooled and normalized
outputs. Compare never loads a GPU model. Thresholds are caller-supplied: establish
the numerical floor with BF16 vs FP32 and/or repeated BF16 references first.
"""

import argparse
from contextlib import nullcontext
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
REVISION = "c0c9fea93ea424587517f2c59e20db9f1d6bf615"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def cases(tokenizer, path, subset, long_tokens=None):
    spec = json.loads(path.read_text())
    if long_tokens is not None:
        spec["long"] = [
            {"id": f"long-{count}", "target_tokens": count} for count in long_tokens
        ]
    rows = []
    if subset != "long":
        for role, prefix in (("query", "query: "), ("passage", "passage: ")):
            rows.extend(
                {
                    "id": f"{role}-{r['id']}",
                    "role": role,
                    "match": r["id"],
                    "text": prefix + r[role],
                }
                for r in spec["retrieval"]
            )
        rows.extend({**r, "role": "edge"} for r in spec["edges"])
    if subset != "short":
        for item in spec["long"]:
            # A deterministic text prefix near the requested token boundary.
            # Token counts need not be monotonic at every character boundary.
            target = item["target_tokens"]
            seed_tokens = len(
                tokenizer.encode(spec["long_seed"], add_special_tokens=False)
            )
            text = "passage: " + spec["long_seed"] * (target // seed_tokens + 2)
            while len(tokenizer.encode(text)) < target:
                text += text
            low, high = 0, len(text)
            while low < high:
                middle = (low + high + 1) // 2
                if len(tokenizer.encode(text[:middle])) <= target:
                    low = middle
                else:
                    high = middle - 1
            text = text[:low]
            actual = len(tokenizer.encode(text))
            if actual != target:
                for suffix in (" ", "\n", ".", "x", " x"):
                    if len(tokenizer.encode(text + suffix)) == target:
                        text += suffix
                        actual = target
                        break
            if actual != target:
                raise ValueError(f"{item['id']}: target {target}, got {actual} tokens")
            rows.append({**item, "role": "long", "text": text})
    for row in rows:
        row["input_ids"] = tokenizer.encode(row["text"], add_special_tokens=True)
        row["embed"] = bool(row["input_ids"])
    return rows


def batches(rows, size):
    # Long sequences run alone to avoid multiplying quadratic attention memory.
    short = [i for i, r in enumerate(rows) if r["role"] != "long" and r["embed"]]
    return [short[i : i + size] for i in range(0, len(short), size)]


def runtime_snapshot():
    snapshot = {
        "unix_time": time.time(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "load_average": list(os.getloadavg()),
    }
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,driver_version,utilization.gpu,utilization.memory,memory.used,memory.free,power.draw",
                "--format=csv,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        snapshot["nvidia_smi_csv"] = result.stdout.strip()
    except (OSError, subprocess.SubprocessError) as error:
        snapshot["nvidia_smi_error"] = str(error)
    return snapshot


def reference(args):
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=True, padding_side="left"
    )
    rows = cases(tokenizer, args.cases, args.subset, args.long_tokens)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    runtime_before = runtime_snapshot()
    cuda_device = torch.device(args.device) if args.device.startswith("cuda") else None
    memory_before = None
    if cuda_device is not None:
        memory_before = list(torch.cuda.mem_get_info(cuda_device))
        torch.cuda.reset_peak_memory_stats(cuda_device)
    dtype = torch.bfloat16 if args.dtype in ("bf16", "bfloat16") else torch.float32
    model = AutoModel.from_pretrained(
        args.model, local_files_only=True, dtype=dtype, attn_implementation="sdpa"
    )
    model.to(args.device).eval()
    if args.sdpa_backend == "efficient":
        # The efficient FP32 backend requires explicit KV head repetition.
        from transformers.integrations import sdpa_attention

        sdpa_attention.use_gqa_in_sdpa = lambda attention_mask, key: False

    def encode(indices):
        encoded = tokenizer(
            [rows[i]["text"] for i in indices],
            padding=True,
            truncation=False,
            return_tensors="pt",
        ).to(args.device)
        # Padding must not move actual tokens across a RoPE scaling boundary.
        encoded["position_ids"] = (encoded.attention_mask.cumsum(-1) - 1).clamp_min(0)
        backend = (
            torch.nn.attention.sdpa_kernel(
                torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION
            )
            if args.sdpa_backend == "efficient"
            else nullcontext()
        )
        with torch.inference_mode(), backend:
            hidden = model(**encoded, use_cache=False).last_hidden_state
            hidden = hidden.masked_fill(~encoded.attention_mask[..., None].bool(), 0)
            # Match NVIDIA's published pooling and normalization in model dtype.
            pooled = hidden.sum(dim=1) / encoded.attention_mask.sum(dim=1)[..., None]
            normalized = torch.nn.functional.normalize(pooled, p=2, dim=-1)
        return (pooled.float().cpu().numpy(), normalized.float().cpu().numpy())

    started = time.monotonic()
    pooled, embeddings = [], []
    embedding_indices = [i for i, r in enumerate(rows) if r["embed"]]
    for i in embedding_indices:
        row = rows[i]
        p, e = encode([i])
        pooled.append(p[0])
        embeddings.append(e[0])
        print(f"{row['id']}: {len(row['input_ids'])} tokens", flush=True)
    embeddings = np.stack(embeddings)
    batch_embeddings = embeddings.copy()
    groups = batches(rows, args.batch_size)
    for indices in groups:
        _, e = encode(indices)
        batch_embeddings[[embedding_indices.index(i) for i in indices]] = e
    metadata = {
        "revision": REVISION,
        "model_path": str(args.model.resolve()),
        "dtype": args.dtype,
        "attention": "sdpa",
        "sdpa_backend": args.sdpa_backend,
        "gqa": "explicit KV repetition"
        if args.sdpa_backend == "efficient"
        else "Transformers default",
        "padding_side": "left",
        "position_ids": "attention_mask.cumsum(-1) - 1 clamped at 0; unpadded main references",
        "pooling": "masked mean in model dtype; L2 normalization in model dtype",
        "device": args.device,
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(cuda_device)
        if cuda_device is not None
        else None,
        "torch_num_threads": torch.get_num_threads(),
        "runtime_before": runtime_before,
        "runtime_after": runtime_snapshot(),
        "cuda_memory_bytes": {
            "free_total_before_load": memory_before,
            "free_total_after_inference": list(torch.cuda.mem_get_info(cuda_device)),
            "peak_allocated": torch.cuda.max_memory_allocated(cuda_device),
            "peak_reserved": torch.cuda.max_memory_reserved(cuda_device),
        }
        if cuda_device is not None
        else None,
        "tf32": False,
        "seed": 0,
        "elapsed_seconds": time.monotonic() - started,
        "files_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in args.model.glob("*.json")
        },
        "cases_sha256": hashlib.sha256(args.cases.read_bytes()).hexdigest(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output.with_suffix(".npz"),
        embeddings=embeddings,
        pooled=np.stack(pooled),
        batch_embeddings=batch_embeddings,
    )
    write_json(
        args.output.with_suffix(".json"),
        {
            "metadata": metadata,
            "rows": rows,
            "batch_groups": groups,
            "embedding_indices": embedding_indices,
        },
    )


def normalized(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Embeddings must be a finite two-dimensional array")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("Zero-norm embedding")
    return values / norms


def metrics(rows, ref, candidate, batch_ref, batch_candidate):
    if ref.shape != candidate.shape:
        raise ValueError(f"Embedding shape mismatch: {ref.shape} vs {candidate.shape}")
    if ref.ndim != 2 or len(rows) != ref.shape[0]:
        raise ValueError("Embedding row count must match cases")
    if batch_ref.shape != ref.shape or batch_candidate.shape != candidate.shape:
        raise ValueError("Batch embedding shape mismatch")
    a, b = normalized(ref), normalized(candidate)
    normalized(batch_ref)
    normalized(batch_candidate)
    cosine = np.sum(a * b, axis=1)
    report = {
        "cases": len(rows),
        "dimensions": ref.shape[1],
        "min_cosine": float(cosine.min()),
        "mean_cosine": float(cosine.mean()),
        "max_abs_error": float(np.max(np.abs(ref - candidate))),
        "max_score_error": float(np.max(np.abs(a @ a.T - b @ b.T))),
        "hf_max_batch_error": float(np.max(np.abs(ref - batch_ref))),
        "max_batch_error": float(np.max(np.abs(candidate - batch_candidate))),
        "per_case_cosine": {r["id"]: float(c) for r, c in zip(rows, cosine)},
    }
    queries = [i for i, r in enumerate(rows) if r["role"] == "query"]
    passages = [i for i, r in enumerate(rows) if r["role"] == "passage"]
    if queries and passages:
        sa, sb = a[queries] @ a[passages].T, b[queries] @ b[passages].T
        ra, rb = (
            np.argsort(-sa, axis=1, kind="stable"),
            np.argsort(-sb, axis=1, kind="stable"),
        )
        ranks_a, ranks_b, rankings = [], [], {}
        for k, i in enumerate(queries):
            correct = next(
                j
                for j, p in enumerate(passages)
                if rows[p]["match"] == rows[i]["match"]
            )
            ranks_a.append(int(np.flatnonzero(ra[k] == correct)[0]) + 1)
            ranks_b.append(int(np.flatnonzero(rb[k] == correct)[0]) + 1)
            rankings[rows[i]["id"]] = {
                "reference": [rows[passages[j]]["id"] for j in ra[k]],
                "candidate": [rows[passages[j]]["id"] for j in rb[k]],
                "reference_relevant_rank": ranks_a[-1],
                "candidate_relevant_rank": ranks_b[-1],
            }
        report.update(
            rankings=rankings,
            ranking_parity=bool(np.array_equal(ra, rb)),
            retrieval_regressions=sum(y > x for x, y in zip(ranks_a, ranks_b)),
            reference_recall_at_1=float(np.mean(np.array(ranks_a) == 1)),
            candidate_recall_at_1=float(np.mean(np.array(ranks_b) == 1)),
            reference_mrr=float(np.mean(1 / np.array(ranks_a))),
            candidate_mrr=float(np.mean(1 / np.array(ranks_b))),
        )
    return report


def compare(args):
    ref_doc = json.loads(args.reference.with_suffix(".json").read_text())
    rows = ref_doc["rows"]
    embedding_indices = ref_doc["embedding_indices"]
    embedding_rows = [rows[i] for i in embedding_indices]
    with np.load(args.reference.with_suffix(".npz")) as saved:
        ref, batch_ref = saved["embeddings"], saved["batch_embeddings"]
    tokens, candidate_metadata = [], {}
    if args.candidate_reference:
        other = json.loads(args.candidate_reference.with_suffix(".json").read_text())
        if [(r["id"], r["text"]) for r in rows] != [
            (r["id"], r["text"]) for r in other["rows"]
        ]:
            raise ValueError("Reference cases/texts differ")
        tokens = [r["input_ids"] for r in other["rows"]]
        candidate_metadata = other["metadata"]
        with np.load(args.candidate_reference.with_suffix(".npz")) as saved:
            candidate, batch_candidate = saved["embeddings"], saved["batch_embeddings"]
    else:
        import requests

        session = requests.Session()
        url = args.url.rstrip("/")

        def post(endpoint, payload):
            response = session.post(url + endpoint, json=payload, timeout=args.timeout)
            response.raise_for_status()
            return response.json()

        def embed(texts):
            result = post(
                "/v1/embeddings",
                {
                    "input": texts,
                    "model": args.server_model,
                    "encoding_format": "float",
                },
            )
            data = sorted(result["data"], key=lambda row: row["index"])
            if [r["index"] for r in data] != list(range(len(texts))):
                raise ValueError("Unexpected embedding response indices")
            return np.asarray([r["embedding"] for r in data], dtype=np.float32)

        for row in rows:
            result = post(
                "/tokenize",
                {"content": row["text"], "add_special": True, "parse_special": True},
            )
            tokens.append(result["tokens"])
        # Fail before embeddings on token mismatch; no numerics can fix wrong IDs.
        mismatches = [r["id"] for r, ids in zip(rows, tokens) if r["input_ids"] != ids]
        if mismatches:
            write_json(
                args.report,
                {
                    "label": args.label,
                    "token_parity": False,
                    "token_mismatches": mismatches,
                    "server_tokens": tokens,
                },
            )
            return 1
        empty_rejections = {}
        for row in rows:
            if row["embed"]:
                continue
            response = session.post(
                url + "/v1/embeddings",
                json={"input": [row["text"]], "model": args.server_model},
                timeout=args.timeout,
            )
            empty_rejections[row["id"]] = {
                "status_code": response.status_code,
                "rejected": 400 <= response.status_code < 500,
            }
        candidate = np.concatenate([embed([r["text"]]) for r in embedding_rows])
        batch_candidate = candidate.copy()
        for indices in ref_doc["batch_groups"]:
            batch_candidate[[embedding_indices.index(i) for i in indices]] = embed(
                [rows[i]["text"] for i in indices]
            )
        candidate_metadata = {
            "url": url,
            "requests": importlib.metadata.version("requests"),
            "server_model": args.server_model,
            "empty_rejections": empty_rejections,
        }
        response = session.get(url + "/props", timeout=args.timeout)
        if response.ok:
            candidate_metadata["props"] = response.json()
    report = metrics(embedding_rows, ref, candidate, batch_ref, batch_candidate)
    report.update(
        label=args.label,
        reference_metadata=ref_doc["metadata"],
        candidate_metadata=candidate_metadata,
        token_parity=all(r["input_ids"] == ids for r, ids in zip(rows, tokens)),
    )
    failures = []
    if not report["token_parity"]:
        failures.append("token_parity")
    if any(
        not r["rejected"]
        for r in candidate_metadata.get("empty_rejections", {}).values()
    ):
        failures.append("empty_input_rejection")
    thresholds = {}
    for name, direction in (
        ("min_cosine", "min"),
        ("mean_cosine", "min"),
        ("max_abs_error", "max"),
        ("max_score_error", "max"),
        ("max_batch_error", "max"),
    ):
        limit = getattr(args, name)
        if limit is not None:
            thresholds[name] = limit
            if report[name] < limit if direction == "min" else report[name] > limit:
                failures.append(name)
    if args.require_ranking_parity and not report.get("ranking_parity", False):
        failures.append("ranking_parity")
    if args.require_retrieval_no_regression and report.get("retrieval_regressions", 1):
        failures.append("retrieval_no_regression")
    report.update(
        thresholds=thresholds,
        failures=failures,
        status="fail"
        if failures
        else (
            "pass"
            if thresholds
            or args.require_ranking_parity
            or args.require_retrieval_no_regression
            else "diagnostic"
        ),
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.report.with_suffix(".npz"),
        embeddings=candidate,
        batch_embeddings=batch_candidate,
    )
    write_json(args.report, report)
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k
                not in (
                    "per_case_cosine",
                    "rankings",
                    "reference_metadata",
                    "candidate_metadata",
                )
            },
            indent=2,
        )
    )
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ref = commands.add_parser("reference")
    ref.add_argument("--model", type=Path, default=ROOT / "models/nvidia")
    ref.add_argument("--cases", type=Path, default=ROOT / "validation-cases.json")
    ref.add_argument("--subset", choices=("short", "long", "all"), default="short")
    ref.add_argument(
        "--long-tokens", type=int, nargs="+", help="Override long-input token lengths"
    )
    ref.add_argument("--sdpa-backend", choices=("auto", "efficient"), default="auto")
    ref.add_argument(
        "--dtype", choices=("bf16", "fp32", "bfloat16", "float32"), default="bf16"
    )
    ref.add_argument("--device", default="cuda")
    ref.add_argument("--batch-size", type=int, default=4)
    ref.add_argument(
        "--output", type=Path, required=True, help="Output stem for JSON/NPZ"
    )
    comp = commands.add_parser("compare")
    comp.add_argument("--reference", type=Path, required=True, help="Reference stem")
    source = comp.add_mutually_exclusive_group(required=True)
    source.add_argument("--url", help="Standalone llama-server base URL")
    source.add_argument(
        "--candidate-reference", type=Path, help="HF precision/repeat control stem"
    )
    comp.add_argument(
        "--label", required=True, help="Artifact identity or HF control label"
    )
    comp.add_argument("--server-model", default="nemotron")
    comp.add_argument("--timeout", type=float, default=1800)
    comp.add_argument("--report", type=Path, required=True)
    for name in (
        "min-cosine",
        "mean-cosine",
        "max-abs-error",
        "max-score-error",
        "max-batch-error",
    ):
        comp.add_argument("--" + name, type=float)
    comp.add_argument("--require-ranking-parity", action="store_true")
    comp.add_argument("--require-retrieval-no-regression", action="store_true")
    args = parser.parse_args()
    if args.command == "reference":
        if args.batch_size < 1:
            parser.error("--batch-size must be positive")
        reference(args)
        return 0
    if args.report.suffix != ".json":
        parser.error("--report must end in .json (full embeddings use the paired .npz)")
    for name in (
        "min_cosine",
        "mean_cosine",
        "max_abs_error",
        "max_score_error",
        "max_batch_error",
    ):
        limit = getattr(args, name)
        if limit is not None and (
            not np.isfinite(limit)
            or (not -1 <= limit <= 1 if name.endswith("cosine") else limit < 0)
        ):
            parser.error(f"Invalid --{name.replace('_', '-')}")
    return compare(args)


if __name__ == "__main__":
    raise SystemExit(main())
