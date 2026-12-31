"""Unit tests for model distribution inventory and mirror validation."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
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
audit_mod = _load_module("audit_bundled_model_manifest_test", "audit-bundled-model-manifest.py")
hash_mod = _load_module("verify_manifest_hashes_test", "verify-manifest-hashes.py")

SHA_A = "a" * 64
SHA_B = "b" * 64


class DerivedArtifactSourceTests(unittest.TestCase):
    def test_pinned_explicit_package_does_not_invent_public_graph_url(self) -> None:
        model = {
            "model_id": "example/derived",
            "source_url": "https://github.com/example/project",
            "revision": "abc123",
            "explicit_selection_only": True,
            "commercial_allowed": True,
            "commercial_use_verified": True,
            "redistribution_allowed": True,
            "license": "MIT",
            "hash_verification": {"mode": "required"},
            "benchmark_entry": "model.onnx",
            "sha256": SHA_A,
            "download_file_hashes": {"model.onnx": SHA_A},
        }
        self.assertIsNone(common.resolve_url(model, "model.onnx"))
        self.assertTrue(common.is_pinned_local_or_mirror_only(model, "model.onnx"))
        self.assertTrue(hash_mod.verify_model_structural(model)[0])
        self.assertFalse(hash_mod.verify_model_structural({**model, "explicit_selection_only": False})[0])
        self.assertFalse(hash_mod.verify_model_structural({**model, "download_file_hashes": {}})[0])
        self.assertIsNone(common.resolve_url(model, "export-report.json"))
        inventory = inventory_mod.build_inventory({"models": [model]})
        self.assertFalse(inventory["models"][0]["eligible_for_public_mirror"])
        self.assertFalse(inventory["models"][0]["files"][0]["eligible_for_public_mirror"])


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

    def test_empty_mirror_collections_do_not_require_redistribution(self) -> None:
        model = self._model(redistribution_allowed=False, download_mirrors=[], download_file_mirrors={})
        self.assertEqual(validator_mod.validate_download_mirrors(model, "[org/ok]"), [])

    def test_nonempty_mirrors_still_require_redistribution(self) -> None:
        model = self._model(redistribution_allowed=False, download_mirrors=[dict(self.MIRROR)])
        errors = validator_mod.validate_download_mirrors(model, "[org/ok]")
        self.assertTrue(any("redistribution_allowed" in e for e in errors), errors)
        file_model = self._model(
            redistribution_allowed=False,
            download_file_mirrors={"model.bin": ["https://models.trackdub.com/blobs/sha256"]},
        )
        file_errors = validator_mod.validate_download_mirrors(file_model, "[org/ok]")
        self.assertTrue(any("redistribution_allowed" in e for e in file_errors), file_errors)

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


class OsManagedAssetValidationTests(unittest.TestCase):
    def _model(self, **fields) -> dict:
        model = {
            "model_id": "apple/speech-analyzer",
            "task": "asr",
            "engine_family": "speech-analyzer",
            "license": "custom",
            "commercial_allowed": True,
            "redistribution_allowed": False,
            "commercial_use_verified": True,
            "os_managed_asset": True,
            "explicit_selection_only": True,
            "commercial_license_evidence_url": "https://example.com/terms",
        }
        model.update(fields)
        return model

    def test_accepts_valid_hashless_os_managed_entry(self) -> None:
        model = self._model()
        self.assertIsNone(common.os_managed_asset_problem(model))
        errors = validator_mod.validate_model(model, {"capabilities": {}, "language_coverage": {}}, index=0)
        self.assertFalse(errors, errors)

    def test_rejects_invalid_os_managed_exemptions(self) -> None:
        invalid_models = (
            self._model(commercial_license_evidence_url=""),
            self._model(commercial_license_evidence_url="http://example.com/terms"),
            self._model(download_files=["model.bin"]),
            self._model(redistribution_allowed=True),
            self._model(redistribution_allowed=None),
            self._model(explicit_selection_only=False),
            self._model(optimization={"olive": {"mode": "ort-genai-builder"}}),
        )
        for model in invalid_models:
            with self.subTest(model=model):
                problem = common.os_managed_asset_problem(model)
                self.assertIsNotNone(problem)
                errors = validator_mod.validate_model(model, {"capabilities": {}, "language_coverage": {}}, index=0)
                self.assertTrue(any("os_managed_asset is invalid" in error for error in errors), errors)

    def test_optimization_shape_matches_runtime_loader(self) -> None:
        profiles = {"capabilities": {}, "language_coverage": {}}
        self.assertIsNone(common.os_managed_asset_problem(self._model(optimization={})))

        for optimization in (None, [], "olive"):
            with self.subTest(optimization=optimization):
                model = self._model(optimization=optimization)
                self.assertIsNotNone(common.os_managed_asset_problem(model))
                errors = validator_mod.validate_model(model, profiles, index=0)
                self.assertTrue(any("os_managed_asset is invalid" in error for error in errors), errors)

    def test_audit_reports_malformed_evidence_and_keeps_checking_models(self) -> None:
        profiles = {"capabilities": {}, "language_coverage": {}}
        unrelated_hash = {
            "model_id": "org/unrelated-hash",
            "task": "asr",
            "engine_family": "demo",
            "license": "MIT",
            "commercial_allowed": True,
            "redistribution_allowed": True,
            "commercial_use_verified": True,
            "benchmark_entry": "model.bin",
            "download_file_hashes": {"unrelated.bin": SHA_A},
        }
        malformed_os_asset = self._model(
            model_id="org/malformed-evidence",
            commercial_license_evidence_url="https://[::1/terms",
        )
        invalid_os_asset = self._model(
            model_id="org/invalid-downloads",
            download_files=["model.bin"],
        )
        invalid_port_asset = self._model(
            model_id="org/invalid-port",
            commercial_license_evidence_url="https://example.com:99999/terms",
        )

        models = (unrelated_hash, malformed_os_asset, invalid_os_asset, invalid_port_asset)
        for index, model in enumerate(models):
            with self.subTest(model=model["model_id"]):
                errors = validator_mod.validate_model(model, profiles, index=index)
                if model["model_id"] == "org/unrelated-hash":
                    self.assertTrue(any("benchmark hash evidence" in error for error in errors), errors)
                else:
                    self.assertTrue(any("os_managed_asset is invalid" in error for error in errors), errors)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path = root / "manifest.json"
            notices_path = root / "THIRD_PARTY_NOTICES.md"
            summary_path = root / "audit-summary.md"
            manifest_path.write_text(
                json.dumps({"models": models}),
                encoding="utf-8",
            )
            notices_path.write_text("", encoding="utf-8")
            old_paths = audit_mod.MANIFEST_PATH, audit_mod.NOTICES_PATH, audit_mod.SUMMARY_PATH
            audit_mod.MANIFEST_PATH, audit_mod.NOTICES_PATH, audit_mod.SUMMARY_PATH = (
                manifest_path,
                notices_path,
                summary_path,
            )
            try:
                output = io.StringIO()
                with redirect_stdout(output):
                    result = audit_mod.main()
                summary = summary_path.read_text(encoding="utf-8")
            finally:
                audit_mod.MANIFEST_PATH, audit_mod.NOTICES_PATH, audit_mod.SUMMARY_PATH = old_paths

        self.assertEqual(result, 1)
        self.assertIn("[org/unrelated-hash]", output.getvalue())
        self.assertIn("[org/malformed-evidence]", output.getvalue())
        self.assertIn("[org/invalid-downloads]", output.getvalue())
        self.assertIn("[org/invalid-port]", output.getvalue())
        self.assertIn("[org/malformed-evidence]", summary)

    def test_null_redistribution_fails_validator_and_audit(self) -> None:
        model = self._model(redistribution_allowed=None, model_id="org/null-redistribution")
        profiles = {"capabilities": {}, "language_coverage": {}}
        errors = validator_mod.validate_model(model, profiles, index=0)
        self.assertTrue(any("os_managed_asset is invalid" in error for error in errors), errors)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path = root / "manifest.json"
            notices_path = root / "THIRD_PARTY_NOTICES.md"
            summary_path = root / "audit-summary.md"
            manifest_path.write_text(json.dumps({"models": [model]}), encoding="utf-8")
            notices_path.write_text("", encoding="utf-8")
            old_paths = audit_mod.MANIFEST_PATH, audit_mod.NOTICES_PATH, audit_mod.SUMMARY_PATH
            audit_mod.MANIFEST_PATH, audit_mod.NOTICES_PATH, audit_mod.SUMMARY_PATH = (
                manifest_path,
                notices_path,
                summary_path,
            )
            try:
                output = io.StringIO()
                with redirect_stdout(output):
                    result = audit_mod.main()
            finally:
                audit_mod.MANIFEST_PATH, audit_mod.NOTICES_PATH, audit_mod.SUMMARY_PATH = old_paths

        self.assertEqual(result, 1)
        self.assertIn("org/null-redistribution", output.getvalue())

    def test_benchmark_hash_is_required_when_top_level_hash_is_absent(self) -> None:
        model = {
            "model_id": "org/hash-evidence",
            "benchmark_entry": "model.bin",
            "download_file_hashes": {"unrelated.bin": SHA_A},
        }
        self.assertFalse(common.has_commercial_use_hash_evidence(model))
        self.assertTrue(
            common.has_commercial_use_hash_evidence(
                {**model, "download_file_hashes": {"MODEL.BIN": SHA_A}}
            )
        )

    def test_benchmark_hash_uses_ordinal_case_insensitive_not_casefold(self) -> None:
        # .NET OrdinalIgnoreCase does not expand 'ß' to 'ss'; Python casefold would.
        model = {
            "model_id": "org/sharp-s",
            "benchmark_entry": "strasse.onnx",
            "download_file_hashes": {"straße.onnx": SHA_A},
        }
        self.assertFalse(common.has_commercial_use_hash_evidence(model))
        accepted = {**model, "download_file_hashes": {"STRASSE.ONNX": SHA_A}}
        self.assertTrue(common.has_commercial_use_hash_evidence(accepted))

    def test_os_managed_asset_rejects_falsey_typed_download_fields(self) -> None:
        def entry(**overrides: object) -> dict:
            model: dict = {
                "model_id": "org/os-managed",
                "os_managed_asset": True,
                "redistribution_allowed": False,
                "explicit_selection_only": True,
                "commercial_use_verified": True,
                "commercial_allowed": True,
                "license": "mit",
                "commercial_license_evidence_url": "https://example.com/license",
            }
            model.update(overrides)
            return model

        self.assertEqual(common.os_managed_asset_problem(entry()), None)
        for field in ("download_files", "download_mirrors", "variants"):
            self.assertIsNotNone(
                common.os_managed_asset_problem(entry(**{field: None})),
                f"{field}: null must be rejected",
            )
        for field in ("download_file_sources", "download_file_hashes", "download_file_mirrors"):
            self.assertIsNotNone(
                common.os_managed_asset_problem(entry(**{field: None})),
                f"{field}: null must be rejected",
            )
        # Absent keys and empty collections remain valid.
        self.assertEqual(
            common.os_managed_asset_problem(entry(download_files=[], variants=[])),
            None,
        )
        self.assertEqual(
            common.os_managed_asset_problem(entry(download_file_hashes={})),
            None,
        )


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
