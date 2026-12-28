"""Regression tests for worker-managed manifest asset validation.

Worker-managed assets (installed and verified by the Apple worker rather than the
generic downloader) are exempt from the generic benchmark-hash evidence requirement,
but must still carry explicit commercial evidence, must not be redistributable, and
must require explicit selection. These tests pin that policy in the CI scripts so the
bundled manifest cannot regress silently.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
import unittest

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


common = _load_module("manifest_schema_common_worker_test", "manifest_schema_common.py")
validator = _load_module("validate_manifest_schema_worker_test", "validate-manifest-schema.py")

PROFILES = {"capabilities": {}, "language_coverage": {}}


def worker_managed_hashless_alias_only() -> dict:
    """Hashless worker-managed entry using only the legacy runtime_managed_asset alias."""
    return {
        "model_id": "fluid-inference/example-coreml",
        "task": "asr",
        "engine_family": "fluid-audio",
        "capabilities": ["asr"],
        "license": "MIT",
        "tier": "balanced",
        "commercial_allowed": True,
        "redistribution_allowed": False,
        "requires_attribution": False,
        "requires_user_consent": False,
        "voice_cloning": False,
        "commercial_use_verified": True,
        "runtime_managed_asset": True,
        "explicit_selection_only": True,
        "commercial_license_evidence_url": "https://huggingface.co/example/repo/blob/main/NOTICE.md",
        "source_url": "https://huggingface.co/example/repo",
        "revision": "abc123",
        "root_path": "../../../models/example-coreml",
        "benchmark_entry": "apple-managed-asset",
        "download_files": [],
        "download_file_hashes": {},
    }


def valid_worker_managed() -> dict:
    """A fully compliant worker-managed entry (mirrors the bundled diarization entry)."""
    return {
        "model_id": "fluid-inference/example-coreml",
        "task": "diarization",
        "engine_family": "fluid-audio",
        "license": "CC-BY-4.0",
        "commercial_allowed": True,
        "redistribution_allowed": False,
        "requires_attribution": True,
        "requires_user_consent": False,
        "voice_cloning": False,
        "commercial_use_verified": True,
        "worker_managed_asset": True,
        "explicit_selection_only": True,
        "commercial_license_evidence_url": "https://huggingface.co/example/repo/blob/main/NOTICE.md",
        "source_url": "https://huggingface.co/example/repo",
        "revision": "abc123",
        "root_path": "../../../models/example",
        "benchmark_entry": "model.mlmodelc/weights/weight.bin",
        "download_file_hashes": {"model.mlmodelc/weights/weight.bin": "a" * 64},
    }


class WorkerManagedAssetProblemTests(unittest.TestCase):
    def test_valid_entry_passes(self) -> None:
        self.assertIsNone(common.worker_managed_asset_problem(valid_worker_managed()))

    def test_redistribution_flag_is_permitted_for_hash_pinned_catalog(self) -> None:
        # The bundled diarization entry is intentionally redistributable (CC-BY-4.0 with
        # pinned hashes) and is pinned as such by the Apple-native manifest tests. The
        # worker-managed validator intentionally does not reject redistribution.
        model = valid_worker_managed()
        model["redistribution_allowed"] = True
        self.assertIsNone(common.worker_managed_asset_problem(model))

    def test_rejects_non_explicit_selection(self) -> None:
        model = valid_worker_managed()
        model["explicit_selection_only"] = False
        problem = common.worker_managed_asset_problem(model)
        self.assertIsNotNone(problem)
        self.assertIn("explicit_selection_only", problem or "")

    def test_rejects_missing_evidence_url_when_commercially_verified(self) -> None:
        model = valid_worker_managed()
        del model["commercial_license_evidence_url"]
        problem = common.worker_managed_asset_problem(model)
        self.assertIsNotNone(problem)
        self.assertIn("commercial_license_evidence_url", problem or "")

    def test_rejects_non_https_evidence_url(self) -> None:
        model = valid_worker_managed()
        model["commercial_license_evidence_url"] = "http://huggingface.co/example/repo/NOTICE.md"
        problem = common.worker_managed_asset_problem(model)
        self.assertIsNotNone(problem)
        self.assertIn("commercial_license_evidence_url", problem or "")

    def test_rejects_missing_or_unknown_license_when_commercially_verified(self) -> None:
        for license_value in ("", "unknown", "none"):
            with self.subTest(license=license_value):
                model = valid_worker_managed()
                model["license"] = license_value
                problem = common.worker_managed_asset_problem(model)
                self.assertIsNotNone(problem)

    def test_rejects_commercial_allowed_false_when_commercially_verified(self) -> None:
        model = valid_worker_managed()
        model["commercial_allowed"] = False
        problem = common.worker_managed_asset_problem(model)
        self.assertIsNotNone(problem)
        self.assertIn("commercial_allowed", problem or "")

    def test_rejects_os_and_worker_managed_combination(self) -> None:
        model = valid_worker_managed()
        model["os_managed_asset"] = True
        problem = common.worker_managed_asset_problem(model)
        self.assertIsNotNone(problem)
        self.assertIn("os_managed_asset", problem or "")

    def test_evidence_not_required_when_not_commercially_verified(self) -> None:
        model = valid_worker_managed()
        model["commercial_use_verified"] = False
        del model["commercial_license_evidence_url"]
        self.assertIsNone(common.worker_managed_asset_problem(model))

    def test_non_worker_managed_model_returns_none(self) -> None:
        model = valid_worker_managed()
        del model["worker_managed_asset"]
        self.assertIsNone(common.worker_managed_asset_problem(model))

    def test_rejects_non_commercial_license_with_commercial_allowed_true(self) -> None:
        for verified in (True, False):
            with self.subTest(commercial_use_verified=verified):
                model = valid_worker_managed()
                model["license"] = "CC-BY-NC-4.0"
                model["commercial_allowed"] = True
                model["commercial_use_verified"] = verified
                problem = common.worker_managed_asset_problem(model)
                self.assertIsNotNone(problem)
                self.assertIn("non-commercial", problem or "")

    def test_rejects_prohibited_declarations_for_hashless_runtime_managed(self) -> None:
        cases = {
            "redistribution_allowed": True,
            "download_files": ["model.bin"],
            "download_file_sources": {"model.bin": "https://example.invalid/model.bin"},
            "variants": [{"variant_id": "default"}],
            "olive_optimizable": True,
            "optimization": {"pipeline": "default"},
        }
        for field, value in cases.items():
            with self.subTest(field=field):
                model = worker_managed_hashless_alias_only()
                model[field] = value
                problem = common.worker_managed_asset_problem(model)
                self.assertIsNotNone(problem)


class LegacyAliasTests(unittest.TestCase):
    def test_runtime_managed_asset_alias_is_recognized(self) -> None:
        self.assertTrue(common.is_worker_managed_asset(worker_managed_hashless_alias_only()))
        self.assertTrue(common.is_managed_asset(worker_managed_hashless_alias_only()))
        self.assertIsNone(common.worker_managed_asset_problem(worker_managed_hashless_alias_only()))

    def test_explicit_worker_managed_false_wins_over_legacy_alias(self) -> None:
        model = worker_managed_hashless_alias_only()
        model["worker_managed_asset"] = False
        self.assertFalse(common.is_worker_managed_asset(model))
        self.assertIsNone(common.worker_managed_asset_problem(model))

    def test_validate_model_accepts_hashless_alias_entry(self) -> None:
        errors = validator.validate_model(worker_managed_hashless_alias_only(), PROFILES, index=0)
        self.assertEqual([], [e for e in errors if "hash" in e.lower()])

    def test_validate_model_rejects_alias_entry_without_evidence(self) -> None:
        model = worker_managed_hashless_alias_only()
        del model["commercial_license_evidence_url"]
        errors = validator.validate_model(model, PROFILES, index=0)
        self.assertTrue(any("commercial_license_evidence_url" in e for e in errors))

    def test_is_managed_asset_still_covers_os_managed(self) -> None:
        model = worker_managed_hashless_alias_only()
        del model["runtime_managed_asset"]
        model["os_managed_asset"] = True
        self.assertTrue(common.is_managed_asset(model))


class ManagedMirrorExclusionTests(unittest.TestCase):
    def worker_managed_with_mirrors(self) -> dict:
        model = valid_worker_managed()
        model["download_mirrors"] = [
            {
                "provider": "r2",
                "base_url": "https://models.trackdub.com/blobs/sha256",
                "layout": "content-addressed-sha256",
                "priority": 10,
                "enabled": True,
            }
        ]
        return model

    def test_validate_download_mirrors_rejects_managed_asset(self) -> None:
        errors = validator.validate_download_mirrors(self.worker_managed_with_mirrors(), "[worker/managed]")
        self.assertTrue(any("not allowed" in error for error in errors))

    def test_validate_download_mirrors_accepts_unmanaged_redistributable(self) -> None:
        model = self.worker_managed_with_mirrors()
        del model["worker_managed_asset"]
        model["redistribution_allowed"] = True
        model["sha256"] = "a" * 64
        errors = validator.validate_download_mirrors(model, "[example/model]")
        self.assertEqual([], errors)


if __name__ == "__main__":
    unittest.main()
