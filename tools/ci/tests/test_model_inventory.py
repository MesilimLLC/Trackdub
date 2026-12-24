"""Unit tests for model distribution inventory and mirror validation."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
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
            "org/m1/talker_prefill.onnx": 100,
            "org/m1/talker_prefill.onnx.data": 5000,
            "org/m1/talker_decode.onnx.data": 5000,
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


class MirrorHostTests(unittest.TestCase):
    def test_rejects_r2_dev_host_written_with_trailing_dot(self) -> None:
        error = common.validate_mirror_url("https://pub-123456.r2.dev./blobs/sha256")
        self.assertIsNotNone(error)
        self.assertIn("r2.dev", error)


class MirrorFieldPresenceTests(unittest.TestCase):
    MIRROR = {
        "provider": "r2",
        "base_url": "https://models.trackdub.com/blobs/sha256",
        "layout": "content-addressed-sha256",
    }

    def _model(self, **fields) -> dict:
        model = {"model_id": "org/ok", "commercial_allowed": True, "redistribution_allowed": True}
        model.update(fields)
        return model

    def test_omitted_mirror_fields_are_valid(self) -> None:
        self.assertEqual(validator_mod.validate_download_mirrors(self._model(), "[org/ok]"), [])

    def test_explicit_null_mirror_fields_are_rejected(self) -> None:
        for field in ("download_mirrors", "download_file_mirrors"):
            with self.subTest(field=field):
                errors = validator_mod.validate_download_mirrors(self._model(**{field: None}), "[org/ok]")
                self.assertTrue(any(field in e and "null" in e for e in errors), errors)

    def test_null_or_mistyped_mirror_flags_are_rejected(self) -> None:
        for key, value in (("enabled", None), ("enabled", "yes"), ("priority", None)):
            with self.subTest(key=key, value=value):
                mirror = {**self.MIRROR, key: value}
                errors = validator_mod.validate_download_mirrors(
                    self._model(download_mirrors=[mirror]), "[org/ok]"
                )
                self.assertTrue(any(f".{key} must be" in e for e in errors), errors)

    def test_omitted_mirror_flags_are_valid(self) -> None:
        errors = validator_mod.validate_download_mirrors(
            self._model(download_mirrors=[dict(self.MIRROR)]), "[org/ok]"
        )
        self.assertEqual(errors, [])


class RiskAcceptanceTests(unittest.TestCase):
    RECORD = {
        "decision_record": "docs/legal/MODEL_LICENSE_POLICY.md",
        "owner": "Model owner",
        "date": "2026-12-01",
        "accepted_risks": ["license indemnity"],
    }

    def _model(self, **overrides) -> dict:
        model = {
            "model_id": "org/risky",
            "task": "tts",
            "engine_family": "demo",
            "license": "MIT",
            "commercial_allowed": True,
            "redistribution_allowed": True,
            "commercial_use_verified": False,
            "sha256": SHA_A,
            "risk_acceptance": dict(self.RECORD),
        }
        model.update(overrides)
        return model

    def test_complete_record_clears_unverified_model(self) -> None:
        model = self._model()
        self.assertIsNone(common.risk_acceptance_problem(model))
        self.assertTrue(common.is_commercially_cleared_model(model))

    def test_incomplete_record_does_not_clear_model(self) -> None:
        model = self._model(risk_acceptance={"owner": "x"})
        self.assertIsNotNone(common.risk_acceptance_problem(model))
        self.assertFalse(common.is_commercially_cleared_model(model))

    def test_malformed_dates_are_rejected(self) -> None:
        for date_value in ("2026-1-5", "20261205", "2026-02-30", "", "2026/12/05"):
            with self.subTest(date=date_value):
                model = self._model(risk_acceptance={**self.RECORD, "date": date_value})
                self.assertIsNotNone(common.risk_acceptance_problem(model))

    def test_empty_or_blank_accepted_risks_are_rejected(self) -> None:
        for risks in ([], ["  "], "license indemnity"):
            with self.subTest(risks=risks):
                model = self._model(risk_acceptance={**self.RECORD, "accepted_risks": risks})
                self.assertIsNotNone(common.risk_acceptance_problem(model))

    def test_non_commercial_missing_or_null_license_is_rejected(self) -> None:
        for license_value in ("CC-BY-NC-4.0", "non-commercial", "unknown", "none", None):
            with self.subTest(license=license_value):
                model = self._model(license=license_value)
                self.assertIsNotNone(common.risk_acceptance_problem(model))
                self.assertFalse(common.is_commercially_cleared_model(model))

    def test_verified_model_with_record_is_flagged(self) -> None:
        self.assertIn("not needed", common.risk_acceptance_problem(self._model(commercial_use_verified=True)))

    def test_record_needs_pinned_sha256(self) -> None:
        self.assertIsNotNone(common.risk_acceptance_problem(self._model(sha256="")))

    def test_absent_or_null_record_clears_nothing(self) -> None:
        without_block = {k: v for k, v in self._model().items() if k != "risk_acceptance"}
        for model in (self._model(risk_acceptance=None), without_block):
            with self.subTest(model=model.get("risk_acceptance")):
                self.assertIsNone(common.risk_acceptance_problem(model))
                self.assertFalse(common.is_commercially_cleared_model(model))

    def test_validator_reports_invalid_record(self) -> None:
        profiles = {"capabilities": {}, "language_coverage": {}}
        errors = validator_mod.validate_model(self._model(risk_acceptance={"owner": "x"}), profiles, index=0)
        self.assertTrue(any("risk_acceptance is invalid" in e for e in errors), errors)


class LicenseEligibilityTests(unittest.TestCase):
    def _catalog(self, **fields) -> dict:
        model = {
            "model_id": "org/lic",
            "task": "tts",
            "engine_family": "demo",
            "license": "MIT",
            "commercial_allowed": True,
            "redistribution_allowed": True,
            "commercial_use_verified": True,
            "revision": "rev1",
            "benchmark_entry": "model.onnx",
            "download_file_hashes": {"model.onnx": SHA_A},
        }
        model.update(fields)
        return {"models": [model]}

    def test_missing_license_sentinels_are_never_eligible(self) -> None:
        for license_value in (None, "", "none", "None", "unknown"):
            with self.subTest(license=license_value):
                inv = inventory_mod.build_inventory(self._catalog(license=license_value))
                self.assertEqual(inv["summary"]["eligible_models"], 0)
                self.assertEqual(inv["summary"]["eligible_files"], 0)
                self.assertEqual(inv["missing_licenses"][0]["model_id"], "org/lic")
                self.assertIn("unknown_license", inv["ineligible_models"][0]["reasons"])

    def test_non_commercial_license_is_excluded_with_reason(self) -> None:
        inv = inventory_mod.build_inventory(self._catalog(license="non-commercial"))
        self.assertEqual(inv["summary"]["eligible_models"], 0)
        self.assertIn("non_commercial_license", inv["ineligible_models"][0]["reasons"])

    def test_mit_license_stays_eligible(self) -> None:
        inv = inventory_mod.build_inventory(self._catalog())
        self.assertEqual(inv["summary"]["eligible_models"], 1)

    def test_valid_risk_record_clears_unverified_model(self) -> None:
        catalog = self._catalog(
            commercial_use_verified=False,
            sha256=SHA_A,
            risk_acceptance={
                "decision_record": "decision",
                "owner": "owner",
                "date": "2026-12-01",
                "accepted_risks": ["risk"],
            },
        )
        inv = inventory_mod.build_inventory(catalog)
        self.assertEqual(inv["summary"]["eligible_models"], 1)
        self.assertTrue(inv["models"][0]["risk_accepted"])


class FingerprintSizeTests(unittest.TestCase):
    def test_fingerprint_paths_resolve_against_the_cache_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "model-cache"
            entries = [
                {"Path": str(root / "org" / "model" / "model.onnx"), "SizeBytes": 123},
                {"Path": str(root / "single-model" / "weights.bin"), "SizeBytes": 45},
                {"Path": str(Path(tmp) / "model-cache-old" / "org" / "model" / "stale.onnx"), "SizeBytes": 7},
                {"Path": str(Path(tmp) / "elsewhere" / "org" / "model" / "other.onnx"), "SizeBytes": 9},
                {"Path": str(root / "org" / "model" / "unsized.onnx")},
            ]
            fingerprints = Path(tmp) / "file-fingerprints.json"
            fingerprints.write_text(json.dumps({"Entries": entries}), encoding="utf-8")
            sizes = inventory_mod.load_sizes_from_fingerprints(fingerprints, root)
        self.assertEqual(sizes, {"org/model/model.onnx": 123, "single-model/weights.bin": 45})

    def test_single_segment_model_ids_receive_sizes(self) -> None:
        catalog = {
            "models": [
                {
                    "model_id": "single-model",
                    "task": "asr",
                    "engine_family": "demo",
                    "license": "MIT",
                    "commercial_allowed": True,
                    "redistribution_allowed": True,
                    "commercial_use_verified": True,
                    "revision": "rev1",
                    "benchmark_entry": "weights.bin",
                    "download_file_hashes": {"weights.bin": SHA_A},
                }
            ]
        }
        inv = inventory_mod.build_inventory(catalog, sizes={"single-model/weights.bin": 45})
        self.assertEqual(inv["models"][0]["files"][0]["size_bytes"], 45)


if __name__ == "__main__":
    unittest.main()
