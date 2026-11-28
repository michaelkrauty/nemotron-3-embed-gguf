"""CPU-only regression checks for the audit CLI's metadata acceptance gate."""

import contextlib
import io
import unittest
from unittest.mock import patch

import audit_tensors


class AuditAcceptanceTests(unittest.TestCase):
    def test_metadata_failure_rejects_lossless_tensors(self):
        for present, equal in ((True, True), (True, False), (False, False)):
            with self.subTest(present=present, equal=equal):
                report = {
                    "source_numeric_all_equal": True,
                    "released_precision_policy_all_pass": True,
                    "source_metadata": {
                        "checks": {
                            "mistral3.attention.causal": {
                                "present": present,
                                "equal": equal,
                            }
                        }
                    },
                }
                with (
                    patch("sys.argv", ["audit_tensors.py", "source", "candidate"]),
                    patch("audit_tensors.audit", return_value=report),
                    patch("audit_tensors.torch.set_num_threads"),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    self.assertEqual(audit_tensors.main(), 0 if equal else 1)


if __name__ == "__main__":
    unittest.main()
