"""Tests for the overlap rescue developer benchmark's scoring and fail-closed input checks."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import wavfile

spec = importlib.util.spec_from_file_location(
    "overlap_campaign", Path(__file__).resolve().parents[1] / "overlap-rescue-campaign.py")
campaign = importlib.util.module_from_spec(spec)
spec.loader.exec_module(campaign)


class OverlapCampaignTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(10)
        self.a = rng.normal(0, .05, 2000).astype(np.float32)
        self.b = rng.normal(0, .05, 2000).astype(np.float32)
        self.mix = self.a + self.b

    def test_blind_assignment_and_targeted_assignment_are_distinct(self):
        blind = campaign.score([self.b, self.a], [self.a, self.b], self.mix, False)
        targeted = campaign.score([self.b, self.a], [self.a, self.b], self.mix, True)
        self.assertEqual(blind["assignment"], (1, 0))
        self.assertEqual(targeted["assignment"], (0, 1))
        self.assertGreater(blind["meanSiSdriDb"], targeted["meanSiSdriDb"])

    def test_wrong_count_is_not_scored(self):
        self.assertEqual(campaign.score([self.a], [self.a, self.b], self.mix, False)["status"],
                         "CountMismatch")

    def test_silent_or_nonfinite_estimates_rejected(self):
        self.assertEqual(campaign.score([np.zeros_like(self.a), self.b], [self.a, self.b],
                                        self.mix, True)["status"], "InvalidOutput")
        self.assertEqual(campaign.score([np.full_like(self.a, 0.125), self.b], [self.a, self.b],
                                        self.mix, True)["status"], "InvalidOutput")
        invalid = self.a.copy()
        invalid[0] = np.nan
        self.assertEqual(campaign.score([invalid, self.b], [self.a, self.b], self.mix, True)["status"],
                         "InvalidOutput")

    def test_si_sdr_scale_invariant(self):
        self.assertAlmostEqual(campaign.si_sdr(self.mix, self.a),
                               campaign.si_sdr(2 * self.mix, self.a), places=5)

    def test_reject_silent_reference(self):
        with self.assertRaises(ValueError):
            campaign.si_sdr(self.a, np.zeros_like(self.a))

    def test_preparation_rejects_overlapping_enrollment_and_reference(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audio = root / "source.wav"
            wavfile.write(audio, campaign.SR, np.tile(self.a, 80))
            doc = root / "spec.json"
            doc.write_text(json.dumps([{"path": str(audio), "sha256": campaign.digest(audio),
                                        "startSeconds": 2, "enrollSeconds": 0}]))
            with self.assertRaisesRegex(ValueError, "Enrollment"):
                campaign.prepare(doc, root / "fixtures")

    def test_source_hash_required(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audio = root / "source.wav"
            wavfile.write(audio, campaign.SR, self.a)
            doc = root / "spec.json"
            doc.write_text(json.dumps([{"path": str(audio), "sha256": "0" * 64,
                                        "startSeconds": 4, "enrollSeconds": 0}]))
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                campaign.prepare(doc, root / "fixtures")

    def test_unqualified_references_are_blocked_before_weights_are_opened(self):
        for model in ("voxlock-int8", "voxlock-fp32", "libri3", "falcon", "mossformer", "trelis", "unknown"):
            with self.subTest(model=model), self.assertRaisesRegex(ValueError, "manifest and license governance"):
                campaign.require_model_governance(model, Path("not-present"))

    def test_legacy_sepformer_requires_exact_manifest_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "sepformer.onnx"
            path.write_bytes(b"not the pinned model")
            with self.assertRaisesRegex(ValueError, "manifest-pinned model SHA-256"):
                campaign.require_model_governance("sepformer", path)
    def test_out_of_bounds_rejected(self):
        with self.assertRaisesRegex(ValueError, "bounds"):
            campaign.checked_slice(self.a, 0, campaign.LENGTH)


if __name__ == "__main__":
    unittest.main()
