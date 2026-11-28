#!/usr/bin/env python3
"""Convert NVIDIA Nemotron-3-Embed-1B to GGUF with schema and pooling checks."""

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LLAMA = ROOT / "vendor/llama.cpp"

NEMOTRON_REGEX = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
NEMOTRON_ADDED_TOKENS_SHA256 = (
    "ac6e1347395ace4c507203df4d9792750ca5a5fe3360a660866f8367ecce4662"
)


def validate_nemotron_tokenizer(tokenizer):
    """Validate the expected NVIDIA Nemotron-3-Embed-1B tokenizer schema."""
    expected = {
        "version": "1.0",
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": NEMOTRON_REGEX},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": True,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [{"Sequence": {"id": "A", "type_id": 0}}],
            "pair": [
                {"Sequence": {"id": "A", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 1}},
            ],
            "special_tokens": {},
        },
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": True,
            "use_regex": True,
        },
        "truncation": None,
        "padding": None,
    }
    for key, value in expected.items():
        if key not in tokenizer or json.dumps(
            tokenizer[key], sort_keys=True
        ) != json.dumps(value, sort_keys=True):
            raise ValueError(f"Unsupported Nemotron tokenizer {key}")
    model = tokenizer.get("model", {})
    options = {
        "type": "BPE",
        "dropout": None,
        "unk_token": None,
        "continuing_subword_prefix": None,
        "end_of_word_suffix": None,
        "fuse_unk": False,
        "byte_fallback": False,
        "ignore_merges": True,
    }
    if set(model) != set(options) | {"vocab", "merges"}:
        raise ValueError("Unsupported Nemotron tokenizer model schema")
    for key, value in options.items():
        if (
            key not in model
            or type(model[key]) is not type(value)
            or model[key] != value
        ):
            raise ValueError(f"Unsupported Nemotron tokenizer model.{key}")
    added = tokenizer.get("added_tokens", [])
    digest = hashlib.sha256(
        json.dumps(added, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if digest != NEMOTRON_ADDED_TOKENS_SHA256:
        raise ValueError("Unsupported Nemotron tokenizer added_tokens")
    vocab = model.get("vocab", {})
    if any(vocab.get(token["content"]) != token["id"] for token in added):
        raise ValueError("Nemotron special tokens must retain their vocabulary IDs")


def converter_class(llama_cpp, pre_tokenizer):
    """Load the selected llama.cpp converter and build the model adapter."""
    sys.path[:0] = [str(llama_cpp), str(llama_cpp / "gguf-py")]
    import gguf
    from conversion.mistral3 import Mistral3Model

    class NemotronEmbed(Mistral3Model.Ministral3Model):
        model_arch = gguf.MODEL_ARCH.MISTRAL3

        def get_vocab_base_pre(self, tokenizer):
            source = json.loads((self.dir_model / "tokenizer.json").read_text())
            validate_nemotron_tokenizer(source)
            validate_nemotron_tokenizer(json.loads(tokenizer.backend_tokenizer.to_str()))
            return pre_tokenizer

        def set_gguf_parameters(self):
            super().set_gguf_parameters()
            self._try_set_pooling_type()

        def set_vocab(self):
            super().set_vocab()
            self.gguf_writer.add_add_bos_token(False)
            self.gguf_writer.add_add_eos_token(False)

    return NemotronEmbed, gguf


def validate_pooling(pooling):
    modes = {key: value for key, value in pooling.items() if key.startswith("pooling_mode_")}
    if (modes.get("pooling_mode_mean_tokens") is not True
            or any(value is not False for key, value in modes.items()
                   if key != "pooling_mode_mean_tokens")
            or pooling.get("include_prompt") is not True):
        raise ValueError("Expected exclusive mean pooling including the query/passage prefix")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--outtype", choices=["bf16", "f32"], default="bf16")
    parser.add_argument("--llama-cpp", type=Path, default=LLAMA)
    parser.add_argument(
        "--pre-tokenizer",
        default="pixtral",
        help="GGUF tokenizer.ggml.pre identifier (default: pixtral for stock llama.cpp)",
    )
    parser.add_argument(
        "--model-name",
        default="Nemotron-3-Embed-1B-BF16",
        help="GGUF general.name metadata value (default matches released SHA-256)",
    )
    args = parser.parse_args()
    config = json.loads((args.source / "config.json").read_text())
    tokenizer = json.loads((args.source / "tokenizer.json").read_text())
    pooling = json.loads((args.source / "1_Pooling/config.json").read_text())
    if (
        config["architectures"] != ["Ministral3Model"]
        or config["is_causal"] is not False
    ):
        parser.error(
            "This adapter requires the bidirectional Ministral3Model checkpoint"
        )
    try:
        validate_nemotron_tokenizer(tokenizer)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        validate_pooling(pooling)
    except ValueError as exc:
        parser.error(str(exc))
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if not args.output.parent.is_dir():
        parser.error(f"Output directory does not exist: {args.output.parent}")
    llama_cpp = args.llama_cpp.resolve()
    if not (llama_cpp / "conversion/mistral3.py").is_file():
        parser.error(f"Missing llama.cpp converter under: {llama_cpp}")
    import torch

    NemotronEmbed, gguf = converter_class(llama_cpp, args.pre_tokenizer)
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(4)
    dtype = (
        gguf.LlamaFileType.MOSTLY_BF16
        if args.outtype == "bf16"
        else gguf.LlamaFileType.ALL_F32
    )
    with torch.inference_mode():
        NemotronEmbed(
            args.source, dtype, args.output, model_name=args.model_name
        ).write()


if __name__ == "__main__":
    main()
