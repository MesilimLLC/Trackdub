import copy
import contextlib
import hashlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

HERE = Path(__file__).parent

def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

refresh_mod = load("refresh_candidate_inventory", "refresh-candidate-inventory.py")
acquire = load("acquire_candidate", "acquire-candidate.py")
smoke = load("smoke_test", "smoke-test.py")

REV = "a" * 40
SHA_A = hashlib.sha256(b"a").hexdigest()
SHA_B = hashlib.sha256(b"bb").hexdigest()

def model(model_id, status="Pending", files=None):
    return {"modelId": model_id, "revision": REV, "requiredFiles": ["a.bin", "b.bin"],
            "totalBytes": 3, "artifactStatus": status, "verifiedFiles": files or [],
            "shippingStatus": "CandidateOnly"}

def entry(repo, path, data, **extra):
    digest = hashlib.sha256(data).hexdigest()
    return {"repo": repo, "revision": REV, "path": path, "size": len(data),
            "sha256": digest, "expectedSha": digest, "verified": True, **extra}

FULL = lambda repo: [entry(repo, "a.bin", b"a"), entry(repo, "b.bin", b"bb")]

class RefreshTests(unittest.TestCase):
    def test_refresh_preserves_unrelated_verified_model(self):
        verified_files = [{"path": "a.bin", "bytes": 1, "sha256": SHA_A},
                          {"path": "b.bin", "bytes": 2, "sha256": SHA_B}]
        inv = {"models": [model("x/one", "RoundTripVerified", verified_files), model("x/two")]}
        out = refresh_mod.refresh(copy.deepcopy(inv), {"verified": FULL("x/two")})
        self.assertEqual(out["models"][0], inv["models"][0])
        self.assertEqual(out["models"][1]["artifactStatus"], "RoundTripVerified")

    def test_partial_transfer_does_not_downgrade(self):
        verified_files = [{"path": "a.bin", "bytes": 1, "sha256": SHA_A, "upstreamSha256": SHA_A},
                          {"path": "b.bin", "bytes": 2, "sha256": SHA_B, "upstreamSha256": SHA_B}]
        inv = {"models": [model("x/one", "RoundTripVerified", verified_files)]}
        out = refresh_mod.refresh(copy.deepcopy(inv), {"verified": [entry("x/one", "a.bin", b"a")]})
        self.assertEqual(out["models"][0]["artifactStatus"], "RoundTripVerified")
        self.assertEqual(len(out["models"][0]["verifiedFiles"]), 2)
        self.assertEqual(out["models"][0]["verifiedFiles"][0]["sha256"], SHA_A)
        self.assertEqual(out["models"][0]["verifiedFiles"][1]["sha256"], SHA_B)

    def test_partial_transfer_cannot_change_verified_pin(self):
        verified_files = [{"path": "a.bin", "bytes": 1, "sha256": SHA_A, "upstreamSha256": SHA_A},
                          {"path": "b.bin", "bytes": 2, "sha256": SHA_B, "upstreamSha256": SHA_B}]
        inv = {"models": [model("x/one", "RoundTripVerified", verified_files)]}
        with self.assertRaisesRegex(ValueError, "Pinned file changed"):
            refresh_mod.refresh(inv, {"verified": [entry("x/one", "a.bin", b"z")]})

    def test_partial_refresh_downgrades_legacy_pin_without_upstream_hash(self):
        verified_files = [{"path": "a.bin", "bytes": 1, "sha256": SHA_A},
                          {"path": "b.bin", "bytes": 2, "sha256": SHA_B}]
        inv = {"models": [model("x/one", "RoundTripVerified", verified_files)]}
        out = refresh_mod.refresh(inv, {"verified": [entry("x/one", "a.bin", b"a")]})
        self.assertEqual(out["models"][0]["artifactStatus"], "RoundTripOnly")

    def test_partial_transfer_preserves_round_trip_only_provenance(self):
        previous = model("x/one", "RoundTripOnly", [{"path": "a.bin", "bytes": 1, "sha256": SHA_A,
                                                       "hashProvenance": "round-trip-only"},
                                                      {"path": "b.bin", "bytes": 2, "sha256": SHA_B,
                                                       "hashProvenance": "round-trip-only"}])
        out = refresh_mod.refresh({"models": [previous]}, {"verified": [entry("x/one", "a.bin", b"z")]})
        self.assertEqual(out["models"][0]["artifactStatus"], "RoundTripOnly")
        self.assertEqual(out["models"][0]["verifiedFiles"][0]["sha256"], hashlib.sha256(b"z").hexdigest())
        self.assertEqual(out["models"][0]["verifiedFiles"][1], previous["verifiedFiles"][1])

    def test_partial_transfer_stays_pending_for_new_model(self):
        out = refresh_mod.refresh({"models": [model("x/one")]}, {"verified": [entry("x/one", "a.bin", b"a")]})
        self.assertEqual(out["models"][0]["artifactStatus"], "Pending")

    def test_lfs_files_require_and_record_upstream_hash(self):
        state = {"verified": FULL("x/one")}
        del state["verified"][0]["expectedSha"]
        with self.assertRaises(ValueError):
            refresh_mod.refresh({"models": [model("x/one")]}, state)
        out = refresh_mod.refresh({"models": [model("x/one")]}, {"verified": FULL("x/one")})
        self.assertEqual(out["models"][0]["artifactStatus"], "RoundTripVerified")
        self.assertEqual(out["models"][0]["verifiedFiles"][0]["upstreamSha256"], SHA_A)
        self.assertEqual(out["models"][0]["verifiedFiles"][0]["hashProvenance"],
                         "upstream-lfs-sha256+private-round-trip")

    def test_upstream_sha_mismatch(self):
        files = FULL("x/one")
        files[0]["expectedSha"] = SHA_B
        with self.assertRaises(ValueError):
            refresh_mod.refresh({"models": [model("x/one")]}, {"verified": files})

    def test_duplicate_transfer_path_is_rejected(self):
        files = FULL("x/one")
        with self.assertRaisesRegex(ValueError, "Duplicate verified file"):
            refresh_mod.refresh({"models": [model("x/one")]}, {"verified": files + [files[0]]})

    def test_traversal_transfer_path_is_rejected(self):
        files = [entry("x/one", "../escape.bin", b"a")]
        with self.assertRaisesRegex(ValueError, "Unsafe path"):
            refresh_mod.refresh({"models": [model("x/one")]}, {"verified": files})

    def test_size_total_mismatch_is_rejected(self):
        candidate = model("x/one")
        candidate["totalBytes"] = 4
        with self.assertRaisesRegex(ValueError, "File size total disagrees"):
            refresh_mod.refresh({"models": [candidate]}, {"verified": FULL("x/one")})

    def test_inventory_write_is_atomic_on_replace_failure(self):
        with tempfile.TemporaryDirectory() as d:
            inventory_path = Path(d) / "inventory.json"
            inventory_path.write_text("original\n", encoding="utf-8")
            with unittest.mock.patch.object(refresh_mod.os, "replace", side_effect=OSError("test failure")):
                with self.assertRaises(OSError):
                    refresh_mod.write_inventory_atomic(inventory_path, {"models": []})
            self.assertEqual(inventory_path.read_text(encoding="utf-8"), "original\n")
            self.assertEqual(list(Path(d).glob(".inventory.json.*.tmp")), [])

class AcquireTests(unittest.TestCase):
    def test_verify_file_success_and_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "f.bin"
            path.write_bytes(b"a")
            self.assertEqual(acquire.file_sha(path), SHA_A)
            self.assertTrue(acquire.verify_file(path, {"bytes": 1, "sha256": SHA_A}))
            self.assertFalse(acquire.verify_file(path, {"bytes": 1, "sha256": SHA_B}))
            self.assertFalse(acquire.verify_file(path, {"bytes": 2, "sha256": SHA_A}))
            self.assertFalse(acquire.verify_file(Path(d) / "missing", {"bytes": 1, "sha256": SHA_A}))

    def test_verify_only_failure_is_read_only_and_reports_all_invalid_files(self):
        with tempfile.TemporaryDirectory() as d:
            inv = {"models": [{"modelId": "x/one", "revision": REV, "artifactStatus": "RoundTripVerified",
                               "requiredFiles": ["a.bin", "nested/b.bin"],
                               "verifiedFiles": [{"path": "a.bin", "bytes": 1, "sha256": SHA_A,
                                                 "upstreamSha256": SHA_A},
                                                {"path": "nested/b.bin", "bytes": 2, "sha256": SHA_B,
                                                 "upstreamSha256": SHA_B}]}]}
            inv_path = Path(d) / "inv.json"
            inv_path.write_text(json.dumps(inv))
            dest = Path(d) / "dest"
            dest.mkdir()
            (dest / "a.bin").write_bytes(b"zz")
            argv = ["acquire", "--inventory", str(inv_path), "--model", "x/one",
                    "--destination", str(dest), "--verify-only"]
            with unittest.mock.patch.object(sys, "argv", argv):
                with self.assertRaises(SystemExit) as ctx:
                    acquire.main()
            self.assertIn("a.bin, nested/b.bin", str(ctx.exception.code))
            self.assertEqual((dest / "a.bin").read_bytes(), b"zz")
            self.assertFalse((dest / "nested" / "b.bin").exists())

    def test_traversal_inventory_path_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            inv = {"models": [{"modelId": "x/one", "revision": REV, "artifactStatus": "RoundTripVerified",
                               "requiredFiles": ["../escape.bin"],
                               "verifiedFiles": [{"path": "../escape.bin", "bytes": 1, "sha256": SHA_A,
                                                 "upstreamSha256": SHA_A}]}]}
            inv_path = Path(d) / "inv.json"
            inv_path.write_text(json.dumps(inv))
            destination = Path(d) / "dest"
            downloader = unittest.mock.Mock()
            hub = type("Hub", (), {"hf_hub_download": staticmethod(downloader)})
            argv = ["acquire", "--inventory", str(inv_path), "--model", "x/one",
                    "--destination", str(destination)]
            stderr = io.StringIO()
            with unittest.mock.patch.dict(sys.modules, {"huggingface_hub": hub}), \
                    unittest.mock.patch.object(sys, "argv", argv), contextlib.redirect_stderr(stderr):
                with self.assertRaises(SystemExit) as ctx:
                    acquire.main()
            self.assertEqual(ctx.exception.code, 2)
            self.assertIn("Unsafe or unpinned artifact", stderr.getvalue())
            downloader.assert_not_called()

    def test_successful_nested_download_is_installed(self):
        with tempfile.TemporaryDirectory() as d:
            inv = {"models": [{"modelId": "x/one", "revision": REV, "artifactStatus": "RoundTripVerified",
                               "requiredFiles": ["nested/a.bin"],
                               "verifiedFiles": [{"path": "nested/a.bin", "bytes": 1, "sha256": SHA_A,
                                                 "upstreamSha256": SHA_A}]}]}
            inv_path = Path(d) / "inv.json"
            inv_path.write_text(json.dumps(inv))
            destination = Path(d) / "dest"

            def download(**kwargs):
                staged = Path(kwargs["local_dir"]) / kwargs["filename"]
                staged.parent.mkdir(parents=True, exist_ok=True)
                staged.write_bytes(b"a")

            hub = type("Hub", (), {"hf_hub_download": staticmethod(download)})
            argv = ["acquire", "--inventory", str(inv_path), "--model", "x/one",
                    "--destination", str(destination)]
            output = io.StringIO()
            with unittest.mock.patch.dict(sys.modules, {"huggingface_hub": hub}), \
                    unittest.mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(output):
                acquire.main()
            self.assertEqual((destination / "nested" / "a.bin").read_bytes(), b"a")
            self.assertIn("Verified 1 files", output.getvalue())

    def test_bad_download_preserves_previous_artifact(self):
        with tempfile.TemporaryDirectory() as d:
            inv = {"models": [{"modelId": "x/one", "revision": REV, "artifactStatus": "RoundTripVerified",
                               "requiredFiles": ["a.bin"],
                               "verifiedFiles": [{"path": "a.bin", "bytes": 1, "sha256": SHA_A,
                                                 "upstreamSha256": SHA_A}]}]}
            inv_path = Path(d) / "inv.json"
            inv_path.write_text(json.dumps(inv))
            destination = Path(d) / "dest"
            destination.mkdir()
            old_artifact = destination / "a.bin"
            old_artifact.write_bytes(b"previous artifact")

            def download(**kwargs):
                staged = Path(kwargs["local_dir"]) / kwargs["filename"]
                staged.parent.mkdir(parents=True, exist_ok=True)
                staged.write_bytes(b"bad")

            hub = type("Hub", (), {"hf_hub_download": staticmethod(download)})
            argv = ["acquire", "--inventory", str(inv_path), "--model", "x/one",
                    "--destination", str(destination)]
            with unittest.mock.patch.dict(sys.modules, {"huggingface_hub": hub}), \
                    unittest.mock.patch.object(sys, "argv", argv):
                with self.assertRaises(SystemExit) as ctx:
                    acquire.main()
            self.assertIn("verification failed; staged download discarded", str(ctx.exception))
            self.assertEqual(old_artifact.read_bytes(), b"previous artifact")

class SmokeTests(unittest.TestCase):
    def test_transcript_reference_is_normalized_and_enforced(self):
        smoke.check_transcript("The train leaves at noon!", "the train leaves at noon.")
        with self.assertRaisesRegex(SystemExit, "transcript mismatch"):
            smoke.check_transcript("The train leaves at night.", "The train leaves at noon.")

    def test_negative_invocation_requires_the_expected_error(self):
        result = unittest.mock.Mock(returncode=1, stderr="Cannot open WAV\n", stdout="")
        with unittest.mock.patch.object(smoke.subprocess, "run", return_value=result) as run_mock:
            smoke.invoke("worker", "bad.wav", expected_error="Cannot open WAV")
            with self.assertRaisesRegex(SystemExit, "expected stderr"):
                smoke.invoke("worker", "bad.wav", expected_error="Requested device unavailable")
            self.assertTrue(all(call.kwargs.get("errors") == "replace" for call in run_mock.call_args_list))

    def test_worker_timeout_exits_cleanly_with_partial_stderr(self):
        error = smoke.subprocess.TimeoutExpired(["worker"], 12, stderr=b"model still loading")
        with unittest.mock.patch.object(smoke.subprocess, "run", side_effect=error):
            with self.assertRaisesRegex(SystemExit, "timed out after 12 seconds: model still loading"):
                smoke.invoke("worker", "probe", timeout=12)

    def test_invalid_worker_json_exits_cleanly_with_output_context(self):
        result = unittest.mock.Mock(returncode=0, stdout="not json", stderr="worker diagnostic")
        with unittest.mock.patch.object(smoke.subprocess, "run", return_value=result):
            with self.assertRaisesRegex(SystemExit, "invalid JSON.*not json.*worker diagnostic"):
                smoke.invoke("worker", "probe")

class ManifestCoverageTests(unittest.TestCase):
    def test_verified_candidates_match_commercial_safe_bundled_entries(self):
        root = HERE.parents[2]
        candidate_inventory = json.loads((HERE / "model-candidates.json").read_text(encoding="utf-8"))
        bundled_manifest = json.loads((root / "src/Trackdub.Inference/Runtime/ModelManifest/bundled-models.manifest.json").read_text(encoding="utf-8"))
        entries = {entry["model_id"]: entry for entry in bundled_manifest["models"]}

        self.assertEqual(len(candidate_inventory["models"]), 10)
        for candidate in candidate_inventory["models"]:
            with self.subTest(model=candidate["modelId"]):
                entry = entries[candidate["modelId"]]
                candidate_hashes = {file["path"]: file["sha256"] for file in candidate["verifiedFiles"]}
                self.assertEqual(candidate["artifactStatus"], "RoundTripVerified")
                self.assertEqual(entry["revision"], candidate["revision"])
                self.assertEqual(entry["source_url"], candidate["sourceUrl"])
                self.assertEqual(entry["license"].lower(), candidate["upstreamLicense"])
                self.assertEqual(candidate["upstreamLicense"], candidate["baseLicenseEvidence"]["license"])
                self.assertTrue(entry["commercial_allowed"])
                self.assertTrue(entry["redistribution_allowed"])
                self.assertTrue(entry["commercial_use_verified"])
                self.assertTrue(entry["explicit_selection_only"])
                self.assertEqual(entry["lane"], "experimental")
                self.assertEqual(entry["download_files"], candidate["requiredFiles"])
                self.assertEqual(entry["download_file_hashes"], candidate_hashes)
                self.assertEqual(entry["sha256"], entry["download_file_hashes"][entry["benchmark_entry"]])
                for path in candidate["requiredFiles"]:
                    expected_source = f"https://huggingface.co/{candidate['modelId']}/resolve/{candidate['revision']}/{path}"
                    self.assertEqual(entry["download_file_sources"][path], expected_source)


if __name__ == "__main__":
    unittest.main()
