"""Unit tests for model distribution inventory and mirror validation."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

CI_DIR = Path(__file__).resolve().parents[1]
if str(CI_DIR) not in sys.path:
    sys.path.insert(0, str(CI_DIR))


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, CI_DIR / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


common = _load_module("manifest_schema_common_test", "manifest_schema_common.py")
inventory_mod = _load_module("generate_model_inventory_test", "generate-model-inventory.py")
validator_mod = _load_module("validate_manifest_schema_test", "validate-manifest-schema.py")

SHA_A = "a" * 64
SHA_B = "b" * 64


class MirrorValidationTests(unittest.TestCase):
    def test_accepts_production_custom_domain_https_url(self) -> None:
        self.assertIsNone(common.validate_mirror_url("https://models.trackdub.com/blobs/sha256"))

    def test_rejects_r2_dev_url(self) -> None:
        error = common.validate_mirror_url("https://pub-123456.r2.dev/blobs/sha256")
        self.assertIsNotNone(error)
        self.assertIn("r2.dev", error)

    def test_rejects_non_https_url(self) -> None:
        error = common.validate_mirror_url("http://models.trackdub.com/blobs/sha256")
        self.assertIsNotNone(error)
        self.assertIn("https", error)

    def test_rejects_mutable_url_markers(self) -> None:
        for url in (
            "https://models.trackdub.com/models/latest",
            "https://models.trackdub.com/models/latest.txt",
            "https://huggingface.co/org/repo/resolve/main/model.onnx",
            "https://huggingface.co/org/repo/resolve/master/model.onnx",
        ):
            with self.subTest(url=url):
                self.assertIsNotNone(common.validate_mirror_url(url))

    def test_validate_download_mirrors_rejects_non_redistributable_model(self) -> None:
        model = {
            "model_id": "org/gated",
            "commercial_allowed": True,
            "redistribution_allowed": False,
            "download_mirrors": [
                {
                    "provider": "r2",
                    "base_url": "https://models.trackdub.com/blobs/sha256",
                    "layout": "content-addressed-sha256",
                }
            ],
        }
        errors = validator_mod.validate_download_mirrors(model, "[org/gated]")
        self.assertTrue(any("forbidden" in e for e in errors))

    def test_validate_download_mirrors_accepts_valid_mirror(self) -> None:
        model = {
            "model_id": "org/ok",
            "commercial_allowed": True,
            "redistribution_allowed": True,
            "download_mirrors": [
                {
                    "provider": "r2",
                    "base_url": "https://models.trackdub.com/blobs/sha256",
                    "layout": "content-addressed-sha256",
                    "priority": 10,
                    "enabled": True,
                }
            ],
        }
        self.assertEqual(validator_mod.validate_download_mirrors(model, "[org/ok]"), [])


class InventoryGeneratorTests(unittest.TestCase):
    def test_deduplicates_bytes_while_preserving_relative_paths(self) -> None:
        catalog = {
            "models": [
                {
                    "model_id": "org/m1",
                    "task": "tts",
                    "engine_family": "demo",
                    "license": "Apache-2.0",
                    "commercial_allowed": True,
                    "redistribution_allowed": True,
                    "commercial_use_verified": True,
                    "requires_attribution": False,
                    "revision": "rev1",
                    "source_url": "https://huggingface.co/org/m1",
                    "benchmark_entry": "talker_prefill.onnx",
                    "download_files": ["talker_prefill.onnx.data", "talker_decode.onnx.data"],
                    "download_file_hashes": {
                        "talker_prefill.onnx": SHA_B,
                        "talker_prefill.onnx.data": SHA_A,
                        "talker_decode.onnx.data": SHA_A,
                    },
                }
            ]
        }
        sizes = {
            ("org/m1", "talker_prefill.onnx"): 100,
            ("org/m1", "talker_prefill.onnx.data"): 5000,
            ("org/m1", "talker_decode.onnx.data"): 5000,
        }
        inv = inventory_mod.build_inventory(catalog, sizes=sizes)
        summary = inv["summary"]
        self.assertEqual(summary["eligible_files"], 3)
        self.assertEqual(summary["unique_eligible_blobs"], 2)
        self.assertEqual(summary["duplicate_blob_groups"], 1)
        self.assertEqual(summary["duplicate_file_references_saved"], 1)
        self.assertEqual(summary["known_raw_bytes"], 10100)
        self.assertEqual(summary["known_unique_bytes"], 5100)
        self.assertEqual(summary["known_dedup_savings_bytes"], 5000)

        rel_paths = [f["relative_path"] for f in inv["models"][0]["files"]]
        self.assertEqual(
            rel_paths,
            ["talker_decode.onnx.data", "talker_prefill.onnx", "talker_prefill.onnx.data"],
        )

    def test_excludes_non_redistributable_and_unhashed_files(self) -> None:
        catalog = {
            "models": [
                {
                    "model_id": "org/gated",
                    "task": "asr",
                    "engine_family": "demo",
                    "license": "custom",
                    "commercial_allowed": True,
                    "redistribution_allowed": False,
                    "commercial_use_verified": True,
                    "revision": "rev1",
                    "benchmark_entry": "model.onnx",
                    "download_file_hashes": {"model.onnx": SHA_A},
                },
                {
                    "model_id": "org/partial-hash",
                    "task": "vad",
                    "engine_family": "demo",
                    "license": "MIT",
                    "commercial_allowed": True,
                    "redistribution_allowed": True,
                    "commercial_use_verified": True,
                    "revision": "rev1",
                    "benchmark_entry": "model.onnx",
                    "download_files": ["model.onnx", "unhashed.bin"],
                    "download_file_hashes": {"model.onnx": SHA_B},
                },
            ]
        }
        inv = inventory_mod.build_inventory(catalog)
        self.assertEqual(inv["summary"]["eligible_models"], 1)
        self.assertEqual(inv["summary"]["ineligible_models"], 1)
        self.assertEqual(inv["summary"]["eligible_files"], 1)
        self.assertEqual(inv["summary"]["missing_hash_count"], 1)
        self.assertEqual(inv["missing_hashes"][0]["relative_path"], "unhashed.bin")

        report = inventory_mod.render_dry_run_report(inv)
        self.assertIn("Model Distribution Dry-Run Report", report)
        self.assertIn("org/gated", report)
        self.assertIn("unhashed.bin", report)


if __name__ == "__main__":
    unittest.main()
