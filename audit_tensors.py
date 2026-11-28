#!/usr/bin/env python3
"""Audit exact NVIDIA tensor values independently of the conversion implementation."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor/llama.cpp/gguf-py"))
import gguf
import numpy as np
from safetensors import safe_open
import torch


LAYER_NAMES = {
    "input_layernorm": "attn_norm",
    "post_attention_layernorm": "ffn_norm",
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
}


def mapped_name(name):
    if name == "embed_tokens.weight":
        return "token_embd.weight"
    if name == "norm.weight":
        return "output_norm.weight"
    match = re.fullmatch(r"layers\.(\d+)\.(.+)\.weight", name)
    if not match or match[2] not in LAYER_NAMES:
        raise ValueError(f"Unmapped source tensor: {name}")
    return f"blk.{match[1]}.{LAYER_NAMES[match[2]]}.weight"


def rotary_rows(heads, head_dim):
    """HF pairs (j, j + d/2); GGML pairs adjacent lanes (2j, 2j+1)."""
    if head_dim % 2:
        raise ValueError("RoPE head dimension must be even")
    rows = []
    for head in range(heads):
        for lane in range(head_dim // 2):
            rows.extend(
                (head * head_dim + lane, head * head_dim + lane + head_dim // 2)
            )
    return torch.tensor(rows, dtype=torch.long)


def tensor_index(reader):
    result = {tensor.name: tensor for tensor in reader.tensors}
    if len(result) != len(reader.tensors):
        raise ValueError("Duplicate GGUF tensor names")
    return result


def values(tensor, start, end):
    # Reader data uses NumPy dimensions; GGUF's declared dimensions are reversed.
    return gguf.dequantize(tensor.data[start:end], tensor.tensor_type).astype(
        np.float32, copy=False
    )


def difference(left, right):
    unequal = left != right
    count = int(np.count_nonzero(unequal))
    finite = np.isfinite(left) & np.isfinite(right)
    maximum = (
        float(
            np.max(
                np.abs(
                    left[finite].astype(np.float64) - right[finite].astype(np.float64)
                )
            )
        )
        if np.any(finite)
        else 0.0
    )
    return count, maximum, int(np.count_nonzero(~finite))


def field_summary(field):
    value = field.contents()
    if isinstance(value, list):
        encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
        return {
            "elements": len(value),
            "sha256_json": hashlib.sha256(encoded).hexdigest(),
        }
    return value


def metadata(reader):
    return {
        key: field_summary(field)
        for key, field in reader.fields.items()
        if not key.startswith("GGUF.")
    }


def compare_metadata(candidate, baseline):
    return {
        key: {
            "candidate": candidate.get(key),
            "baseline": baseline.get(key),
            "candidate_present": key in candidate,
            "baseline_present": key in baseline,
        }
        for key in sorted(candidate.keys() | baseline.keys())
        if candidate.get(key) != baseline.get(key)
        or (key in candidate) != (key in baseline)
    }


def source_metadata(root, config, actual):
    prefix = "mistral3."
    expected = {
        "general.architecture": "mistral3",
        prefix + "block_count": config["num_hidden_layers"],
        prefix + "embedding_length": config["hidden_size"],
        prefix + "feed_forward_length": config["intermediate_size"],
        prefix + "attention.head_count": config["num_attention_heads"],
        prefix + "attention.head_count_kv": config["num_key_value_heads"],
        prefix + "attention.key_length": config["head_dim"],
        prefix + "attention.value_length": config["head_dim"],
        prefix + "attention.causal": config["is_causal"],
        prefix + "context_length": config["max_position_embeddings"],
        prefix + "vocab_size": config["vocab_size"],
        prefix + "pooling_type": 1,
        prefix + "attention.layer_norm_rms_epsilon": float(
            np.float32(config["rms_norm_eps"])
        ),
    }
    rope = config["rope_parameters"]
    for source, target in {
        "rope_type": "rope.scaling.type",
        "factor": "rope.scaling.factor",
        "original_max_position_embeddings": "rope.scaling.original_context_length",
        "beta_fast": "rope.scaling.yarn_beta_fast",
        "beta_slow": "rope.scaling.yarn_beta_slow",
        "rope_theta": "rope.freq_base",
        "mscale_all_dim": "rope.scaling.yarn_log_multiplier",
        "llama_4_scaling_beta": "attention.temperature_scale",
    }.items():
        value = rope[source]
        expected[prefix + target] = (
            float(np.float32(value)) if isinstance(value, float) else value
        )
    tokenizer = json.loads((root / "tokenizer.json").read_text())
    processor = tokenizer.get("post_processor")
    if (
        processor is None
        or processor.get("type") != "TemplateProcessing"
        or processor.get("single") != [{"Sequence": {"id": "A", "type_id": 0}}]
    ):
        raise ValueError(
            "Unexpected NVIDIA tokenizer post-processing; audit special-token assumptions"
        )
    expected.update(
        {
            "tokenizer.ggml.add_bos_token": False,
            "tokenizer.ggml.add_eos_token": False,
            "tokenizer.ggml.bos_token_id": config["bos_token_id"],
            "tokenizer.ggml.eos_token_id": config["eos_token_id"],
            "tokenizer.ggml.padding_token_id": config["pad_token_id"],
        }
    )
    return {
        "checks": {
            key: {
                "expected": value,
                "actual": actual.get(key),
                "present": key in actual,
                "equal": key in actual and actual[key] == value,
            }
            for key, value in expected.items()
        },
        "tokenizer_post_processor": processor,
        "tokenizer_pre_tokenizer": tokenizer.get("pre_tokenizer"),
        "tokenizer_normalizer": tokenizer.get("normalizer"),
        "rope_source": rope,
        "note": "Metadata equality does not certify tokenizer implementation or runtime scaling semantics.",
    }


def audit(source, candidate, baseline=None):
    root = source if source.is_dir() else source.parent
    files = sorted(root.glob("*.safetensors")) if source.is_dir() else [source]
    if not files:
        raise ValueError("No source safetensors files")
    config = json.loads((root / "config.json").read_text())
    if (
        config["num_attention_heads"],
        config["num_key_value_heads"],
        config["head_dim"],
    ) != (24, 8, 128):
        raise ValueError("Expected Nemotron-3-Embed-1B heads: Q=24, K=8, head_dim=128")
    reader = gguf.GGUFReader(candidate)
    tensors = tensor_index(reader)
    base_reader = gguf.GGUFReader(baseline) if baseline else None
    base = tensor_index(base_reader) if base_reader else {}
    source_names, mapped, records = set(), set(), []
    source_dtypes = Counter()
    for path in files:
        with safe_open(path, framework="pt", device="cpu") as handle:
            for name in sorted(handle.keys()):
                if name in source_names:
                    raise ValueError(f"Duplicate source tensor: {name}")
                source_names.add(name)
                target = mapped_name(name)
                if target in mapped:
                    raise ValueError(f"Source mapping collision: {target}")
                mapped.add(target)
                source_tensor = handle.get_tensor(name)
                source_dtypes[str(source_tensor.dtype)] += 1
                record: dict[str, Any] = {
                    "source": name,
                    "candidate": target,
                    "source_dtype": str(source_tensor.dtype),
                    "source_shape": list(source_tensor.shape),
                }
                records.append(record)
                if target not in tensors:
                    record["error"] = "missing_candidate_tensor"
                    continue
                tensor = tensors[target]
                record.update(
                    candidate_dtype=tensor.tensor_type.name,
                    candidate_shape=list(map(int, tensor.shape[::-1])),
                )
                record["released_precision_policy"] = (
                    source_tensor.dtype == torch.bfloat16
                    and tensor.tensor_type
                    in (gguf.GGMLQuantizationType.BF16, gguf.GGMLQuantizationType.F32)
                )
                if record["source_shape"] != record["candidate_shape"]:
                    record["error"] = "shape_mismatch"
                    continue
                rows = None
                if target.endswith((".attn_q.weight", ".attn_k.weight")):
                    heads = 24 if target.endswith(".attn_q.weight") else 8
                    rows = rotary_rows(heads, 128)
                    if source_tensor.shape[0] != len(rows):
                        raise ValueError(f"Unexpected rotary projection shape: {name}")
                record["transform"] = (
                    "half_rotation_to_interleaved_rows"
                    if rows is not None
                    else "identity"
                )
                mismatch, maximum, nonfinite = 0, 0.0, 0
                for start in range(0, source_tensor.shape[0], 512):
                    end = min(start + 512, source_tensor.shape[0])
                    expected = (
                        (
                            source_tensor.index_select(0, rows[start:end])
                            if rows is not None
                            else source_tensor[start:end]
                        )
                        .float()
                        .numpy()
                    )
                    actual = values(tensor, start, end)
                    count, error, invalid = difference(expected, actual)
                    mismatch += count
                    maximum = max(maximum, error)
                    nonfinite += invalid
                record.update(
                    elements=source_tensor.numel(),
                    mismatched_elements=mismatch,
                    max_abs_error_finite=maximum,
                    nonfinite_elements=nonfinite,
                    source_numeric_equal=mismatch == 0 and nonfinite == 0,
                )
    extras, missing = sorted(tensors.keys() - mapped), sorted(mapped - tensors.keys())
    report = {
        "source": str(source),
        "candidate": str(candidate),
        "baseline": str(baseline) if baseline else None,
        "coverage": {
            "source_tensors": len(source_names),
            "candidate_tensors": len(tensors),
            "missing": missing,
            "extra": extras,
            "exact": not missing and not extras,
        },
        "dtype_counts": {
            "source": dict(source_dtypes),
            "candidate": dict(Counter(t.tensor_type.name for t in tensors.values())),
        },
        "source_numeric_all_equal": not missing
        and not extras
        and all(r.get("source_numeric_equal", False) for r in records),
        "released_precision_policy_all_pass": not missing
        and not extras
        and all(r.get("released_precision_policy", False) for r in records),
        "tensors": records,
        "candidate_metadata": metadata(reader),
    }
    report["source_metadata"] = source_metadata(
        root, config, report["candidate_metadata"]
    )
    if base_reader:
        comparisons = []
        for name in sorted(tensors.keys() & base.keys()):
            left, right = tensors[name], base[name]
            record = {
                "name": name,
                "candidate_dtype": left.tensor_type.name,
                "baseline_dtype": right.tensor_type.name,
            }
            comparisons.append(record)
            if not np.array_equal(left.shape, right.shape):
                record.update(numeric_equal=False, error="shape_mismatch")
                continue
            mismatch, maximum, nonfinite = 0, 0.0, 0
            for start in range(0, int(left.shape[-1]), 512):
                end = min(start + 512, int(left.shape[-1]))
                count, error, invalid = difference(
                    values(left, start, end), values(right, start, end)
                )
                mismatch += count
                maximum = max(maximum, error)
                nonfinite += invalid
            record.update(
                numeric_equal=mismatch == 0 and nonfinite == 0,
                mismatched_elements=mismatch,
                max_abs_error_finite=maximum,
                nonfinite_elements=nonfinite,
            )
        report["baseline_comparison"] = {
            "only_candidate": sorted(tensors.keys() - base.keys()),
            "only_baseline": sorted(base.keys() - tensors.keys()),
            "all_numeric_equal": tensors.keys() == base.keys()
            and all(r["numeric_equal"] for r in comparisons),
            "dtype_counts": dict(Counter(t.tensor_type.name for t in base.values())),
            "tensors": comparisons,
            "metadata_differences": compare_metadata(
                report["candidate_metadata"], metadata(base_reader)
            ),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="NVIDIA snapshot directory or safetensors file"
    )
    parser.add_argument("candidate", type=Path)
    parser.add_argument(
        "--output", type=Path, help="Write the complete JSON report here"
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        help="Optional existing GGUF; compared numerically, regardless of storage dtype",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    report = audit(args.source, args.candidate, args.baseline)
    metadata_checks_pass = all(
        check["equal"] for check in report["source_metadata"]["checks"].values()
    )
    encoded = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n")
        print(
            json.dumps(
                {
                    "report": str(args.output),
                    "source_numeric_all_equal": report["source_numeric_all_equal"],
                    "released_precision_policy_all_pass": report[
                        "released_precision_policy_all_pass"
                    ],
                    "baseline_numeric_all_equal": report.get(
                        "baseline_comparison", {}
                    ).get("all_numeric_equal"),
                    "metadata_checks_pass": metadata_checks_pass,
                },
                indent=2,
            )
        )
    else:
        print(encoded)
    return (
        0
        if report["source_numeric_all_equal"]
        and report["released_precision_policy_all_pass"]
        and metadata_checks_pass
        else 1
    )


if __name__ == "__main__":
    sys.exit(main())
