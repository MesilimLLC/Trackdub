import copy
import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).parent

def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

refresh_mod = load("refresh_candidate_inventory", "refresh-candidate-inventory.py")
acquire = load("acquire_candidate", "acquire-candidate.py")

REV = "a" * 40
SHA_A = hashlib.sha256(b"a").hexdigest()
SHA_B = hashlib.sha256(b"bb").hexdigest()

def model(model_id, status="Pending", files=None):
    return {"modelId": model_id, "revision": REV, "requiredFiles": ["a.bin", "b.bin"],
            "totalBytes": 3, "artifactStatus": status, "verifiedFiles": files or [],
            "shippingStatus": "CandidateOnly"}

def entry(repo, path, data, **extra):
    return {"repo": repo, "revision": REV, "path": path, "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(), "verified": True, **extra}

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
        verified_files = [{"path": "a.bin", "bytes": 1, "sha256": SHA_A},
                          {"path": "b.bin", "bytes": 2, "sha256": SHA_B}]
        inv = {"models": [model("x/one", "RoundTripVerified", verified_files)]}
        out = refresh_mod.refresh(copy.deepcopy(inv), {"verified": [entry("x/one", "a.bin", b"a")]})
        self.assertEqual(out["models"][0]["artifactStatus"], "RoundTripVerified")
        self.assertEqual(len(out["models"][0]["verifiedFiles"]), 2)

    def test_partial_transfer_stays_pending_for_new_model(self):
        out = refresh_mod.refresh({"models": [model("x/one")]}, {"verified": [entry("x/one", "a.bin", b"a")]})
        self.assertEqual(out["models"][0]["artifactStatus"], "Pending")

    def test_require_upstream_hash(self):
        state = {"verified": FULL("x/one")}
        refresh_mod.refresh({"models": [model("x/one")]}, copy.deepcopy(state))
        with self.assertRaises(ValueError):
            refresh_mod.refresh({"models": [model("x/one")]}, copy.deepcopy(state), require_upstream_hash=True)
        for f in state["verified"]:
            f["expectedSha"] = f["sha256"]
        refresh_mod.refresh({"models": [model("x/one")]}, state, require_upstream_hash=True)

    def test_upstream_sha_mismatch(self):
        files = FULL("x/one")
        files[0]["expectedSha"] = SHA_B
        with self.assertRaises(ValueError):
            refresh_mod.refresh({"models": [model("x/one")]}, {"verified": files})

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

    def test_verify_only_failure_exits_cleanly(self):
        import json, sys
        from unittest import mock
        with tempfile.TemporaryDirectory() as d:
            inv = {"models": [{"modelId": "x/one", "revision": REV, "artifactStatus": "RoundTripVerified",
                               "requiredFiles": ["a.bin"],
                               "verifiedFiles": [{"path": "a.bin", "bytes": 1, "sha256": SHA_A}]}]}
            inv_path = Path(d) / "inv.json"
            inv_path.write_text(json.dumps(inv))
            dest = Path(d) / "dest"
            dest.mkdir()
            (dest / "a.bin").write_bytes(b"zz")
            argv = ["acquire", "--inventory", str(inv_path), "--model", "x/one",
                    "--destination", str(dest), "--verify-only"]
            with mock.patch.object(sys, "argv", argv):
                with self.assertRaises(SystemExit) as ctx:
                    acquire.main()
            self.assertIn("mismatched", str(ctx.exception.code))

if __name__ == "__main__":
    unittest.main()
