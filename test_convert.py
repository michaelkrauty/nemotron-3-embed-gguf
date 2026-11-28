"""CPU-only converter schema and tokenizer tests."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tokenizers import Tokenizer, normalizers

import convert

SOURCE_DIR = convert.ROOT / "models/nvidia"
SOURCE_TOKENIZER = SOURCE_DIR / "tokenizer.json"
HAS_LLAMA = (convert.LLAMA / "gguf-py").is_dir()


class PoolingTests(unittest.TestCase):
    def test_pooling_validation(self):
        pooling = {
            "pooling_mode_mean_tokens": True,
            "pooling_mode_cls_token": False,
            "include_prompt": True,
        }
        convert.validate_pooling(pooling)
        for key, value in (
            ("pooling_mode_cls_token", True),
            ("pooling_mode_mean_tokens", False),
            ("include_prompt", False),
            ("pooling_mode_new", True),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                convert.validate_pooling({**pooling, key: value})


@unittest.skipUnless(
    HAS_LLAMA and SOURCE_TOKENIZER.is_file(),
    "requires vendor/llama.cpp checkout and models/nvidia/tokenizer.json",
)
class ConverterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nemotron_embed, _ = convert.converter_class(
            convert.LLAMA, "nemotron-3-embed"
        )
        cls.source = json.loads(SOURCE_TOKENIZER.read_text())
        cls.schema = copy.deepcopy(
            {key: value for key, value in cls.source.items() if key != "model"}
        )
        cls.schema["model"] = {
            **{
                key: value
                for key, value in cls.source["model"].items()
                if key not in ("vocab", "merges")
            },
            "vocab": {
                token["content"]: token["id"] for token in cls.source["added_tokens"]
            },
            "merges": [],
        }

    def test_current_source_and_native_backend(self):
        convert.validate_nemotron_tokenizer(self.source)
        backend = Tokenizer.from_file(str(SOURCE_TOKENIZER))
        model = object.__new__(self.nemotron_embed)
        model.dir_model = SOURCE_DIR
        with patch.object(
            self.nemotron_embed.__bases__[0],
            "get_vocab_base_pre",
            side_effect=AssertionError("Generic probe must remain bypassed"),
        ):
            self.assertEqual(
                model.get_vocab_base_pre(SimpleNamespace(backend_tokenizer=backend)),
                "nemotron-3-embed",
            )

    def test_selector_and_pooling(self):
        model_class, _ = convert.converter_class(convert.LLAMA, "pixtral")
        model = object.__new__(model_class)
        model.dir_model = SOURCE_DIR
        backend = Tokenizer.from_file(str(model.dir_model / "tokenizer.json"))
        self.assertEqual(
            model.get_vocab_base_pre(SimpleNamespace(backend_tokenizer=backend)),
            "pixtral",
        )

    def test_schema_changes_fail_closed(self):
        mutations = [
            (("pre_tokenizer", "pretokenizers", 0, "pattern", "Regex"), r"\p{L}+"),
            (("pre_tokenizer", "pretokenizers", 0, "behavior"), "Removed"),
            (("pre_tokenizer", "pretokenizers", 0, "invert"), True),
            (("pre_tokenizer", "pretokenizers", 1, "use_regex"), True),
            (("pre_tokenizer", "pretokenizers", 1, "add_prefix_space"), True),
            (("pre_tokenizer", "pretokenizers", 1, "trim_offsets"), 1),
            (("normalizer",), {"type": "Lowercase"}),
            (("post_processor", "single"), []),
            (("post_processor", "special_tokens"), {"<s>": {}}),
            (("model", "ignore_merges"), False),
            (("model", "byte_fallback"), True),
            (("model", "dropout"), 0.1),
            (("model", "unk_token"), "<unk>"),
            (("model", "continuing_subword_prefix"), "##"),
            (("model", "end_of_word_suffix"), "</w>"),
            (("model", "fuse_unk"), True),
            (("added_tokens", 0, "lstrip"), True),
            (("added_tokens", 0, "special"), False),
            (("model", "vocab", "<s>"), 42),
            (("decoder", "type"), "WordPiece"),
        ]
        for path, value in mutations:
            with self.subTest(path=path):
                schema = copy.deepcopy(self.schema)
                node = schema
                for key in path[:-1]:
                    node = node[key]
                node[path[-1]] = value
                with self.assertRaises(ValueError):
                    convert.validate_nemotron_tokenizer(schema)
        schema = copy.deepcopy(self.schema)
        schema["pre_tokenizer"]["pretokenizers"].reverse()
        with self.assertRaises(ValueError):
            convert.validate_nemotron_tokenizer(schema)
        for key in ("dropout", "ignore_merges"):
            schema = copy.deepcopy(self.schema)
            del schema["model"][key]
            with self.assertRaises(ValueError):
                convert.validate_nemotron_tokenizer(schema)

    def test_override_rejects_altered_loaded_backend(self):
        backend = Tokenizer.from_file(str(SOURCE_TOKENIZER))
        backend.normalizer = normalizers.Lowercase()
        model = object.__new__(self.nemotron_embed)
        model.dir_model = SOURCE_DIR
        with self.assertRaisesRegex(ValueError, "normalizer"):
            model.get_vocab_base_pre(SimpleNamespace(backend_tokenizer=backend))

    def test_override_rejects_altered_source_even_with_valid_backend(self):
        schema = copy.deepcopy(self.schema)
        schema["model"]["byte_fallback"] = True
        model = object.__new__(self.nemotron_embed)
        with tempfile.TemporaryDirectory() as directory:
            model.dir_model = Path(directory)
            (model.dir_model / "tokenizer.json").write_text(json.dumps(schema))
            with self.assertRaisesRegex(ValueError, "byte_fallback"):
                model.get_vocab_base_pre(None)


if __name__ == "__main__":
    unittest.main()
