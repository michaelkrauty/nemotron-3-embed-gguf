"""CPU-only regression checks for ranking and strict threshold enforcement."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import validate


class ValidationTests(unittest.TestCase):
    def test_runtime_metadata_without_gpu_access(self):
        with patch(
            "validate.subprocess.run",
            return_value=SimpleNamespace(stdout="driver_version\n600.1\n"),
        ):
            snapshot = validate.runtime_snapshot()
        self.assertTrue(snapshot["cpu_affinity"])
        self.assertEqual(len(snapshot["load_average"]), 3)
        self.assertEqual(snapshot["nvidia_smi_csv"], "driver_version\n600.1")
        with patch("validate.subprocess.run", side_effect=FileNotFoundError("missing")):
            self.assertIn("nvidia_smi_error", validate.runtime_snapshot())

    def setUp(self):
        self.rows = [
            {
                "id": "q-a",
                "role": "query",
                "match": "a",
                "text": "qa",
                "input_ids": [1],
                "embed": True,
            },
            {
                "id": "q-b",
                "role": "query",
                "match": "b",
                "text": "qb",
                "input_ids": [2],
                "embed": True,
            },
            {
                "id": "p-a",
                "role": "passage",
                "match": "a",
                "text": "pa",
                "input_ids": [3],
                "embed": True,
            },
            {
                "id": "p-b",
                "role": "passage",
                "match": "b",
                "text": "pb",
                "input_ids": [4],
                "embed": True,
            },
            {
                "id": "empty",
                "role": "edge",
                "text": "",
                "input_ids": [],
                "embed": False,
            },
        ]
        self.embeddings = np.array([[1, 0], [0, 1], [1, 0], [0, 1]], dtype=np.float32)

    def test_shape_mismatches_rejected(self):
        arrays = [self.embeddings] * 4
        for index in range(4):
            with self.subTest(index=index), self.assertRaises(ValueError):
                altered = arrays.copy()
                altered[index] = self.embeddings[:1]
                validate.metrics(self.rows[:4], *altered)
        with self.assertRaises(ValueError):
            validate.metrics(self.rows[:3], *arrays)

    def test_rank_regression_and_nonfinite_rejection(self):
        candidate = self.embeddings.copy()
        candidate[[2, 3]] = candidate[[3, 2]]
        result = validate.metrics(
            self.rows[:4], self.embeddings, candidate, self.embeddings, candidate
        )
        self.assertEqual(result["retrieval_regressions"], 2)
        self.assertFalse(result["ranking_parity"])
        self.assertEqual(result["candidate_recall_at_1"], 0)
        candidate[0, 0] = np.nan
        with self.assertRaises(ValueError):
            validate.metrics(
                self.rows[:4], self.embeddings, candidate, self.embeddings, candidate
            )

    def test_saved_control_thresholds_and_token_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            document = {
                "metadata": {},
                "rows": self.rows,
                "embedding_indices": [0, 1, 2, 3],
                "batch_groups": [[0, 1, 2, 3]],
            }
            for name in ("ref", "other"):
                validate.write_json(root / f"{name}.json", document)
                np.savez(
                    root / f"{name}.npz",
                    embeddings=self.embeddings,
                    batch_embeddings=self.embeddings,
                )
            args = SimpleNamespace(
                reference=root / "ref",
                candidate_reference=root / "other",
                report=root / "report.json",
                label="synthetic",
                min_cosine=1.0,
                mean_cosine=1.0,
                max_abs_error=0.0,
                max_score_error=0.0,
                max_batch_error=0.0,
                require_ranking_parity=True,
                require_retrieval_no_regression=True,
            )
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(validate.compare(args), 0)
                args.min_cosine = (
                    1.01  # Exercise the comparison, not CLI range checking.
                )
                self.assertEqual(validate.compare(args), 1)
                args.min_cosine = 1.0
                document["rows"][0]["input_ids"] = [99]
                validate.write_json(root / "other.json", document)
                self.assertEqual(validate.compare(args), 1)
            report = json.loads(args.report.read_text())
            self.assertEqual(report["failures"], ["token_parity"])


if __name__ == "__main__":
    unittest.main()
