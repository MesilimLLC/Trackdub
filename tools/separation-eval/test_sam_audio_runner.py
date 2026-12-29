import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import torch
except ImportError:  # the repo venv has no torch; run these with the candidates venv
    torch = None

from candidates import sam_audio_runner as sam

import run_eval


class WindowTests(unittest.TestCase):
    def test_short_input_is_one_window(self):
        self.assertEqual(sam.window_starts(100, 300, 50), [0])
        self.assertEqual(sam.window_starts(300, 300, 50), [0])

    def test_windows_cover_the_input_and_end_at_its_end(self):
        starts = sam.window_starts(1000, 300, 50)
        self.assertEqual(starts[0], 0)
        self.assertEqual(starts[-1] + 300, 1000)
        for a, b in zip(starts, starts[1:]):
            self.assertLessEqual(b - a, 250)

    def test_aligned_final_window_occurs_once(self):
        self.assertEqual(sam.window_starts(550, 50, 0), list(range(0, 550, 50)))

    @unittest.skipIf(torch is None, "needs torch")
    def test_crossfade_join_reconstructs_a_signal_split_into_windows(self):
        n, window, overlap = 1000, 300, 50
        x = torch.randn(2, n)
        starts = sam.window_starts(n, window, overlap)
        pieces = [x[:, s:s + window] for s in starts]
        torch.testing.assert_close(sam.crossfade_join(pieces, starts, n, overlap), x)

    @unittest.skipIf(torch is None, "needs torch")
    def test_single_window_passes_through(self):
        x = torch.randn(2, 120)
        torch.testing.assert_close(sam.crossfade_join([x], [0], 120, 50), x)


@unittest.skipIf(torch is None, "needs torch")
class SeparateWindowTests(unittest.TestCase):
    def separator(self, output_length):
        sep = sam.Separator.__new__(sam.Separator)
        sep.torch = torch
        sep.device = torch.device("cpu")
        sep.processor = mock.Mock(audio_hop_length=1920)
        target = torch.full((output_length,), 1.0)
        residual = torch.full((output_length,), 2.0)
        sep.model = mock.Mock()
        sep.model.separate.return_value = SimpleNamespace(target=[target], residual=[residual])
        return sep

    def test_averages_all_channels_and_runs_one_mono_model_stream(self):
        sep = self.separator(48480)
        left = torch.full((48480,), 0.5)
        right = torch.full((48480,), -0.25)
        stems = sep.separate_window(torch.stack([left, right]))
        audios = sep.processor.call_args.kwargs["audios"]
        self.assertEqual(len(audios), 1)
        self.assertEqual(audios[0].shape, (1, 48480))
        torch.testing.assert_close(audios[0][0], torch.full((48480,), 0.125))
        self.assertEqual(sep.processor.call_args.kwargs["descriptions"], [sam.PROMPT])
        expected = torch.stack([torch.full((48480,), 1.0), torch.full((48480,), 2.0)])
        torch.testing.assert_close(stems, expected)

    def test_crops_codec_padding_from_target_and_residual(self):
        stems = self.separator(49920).separate_window(torch.zeros(2, 48480))
        expected = torch.tensor([1.0, 2.0])[:, None].expand(2, 48480)
        torch.testing.assert_close(stems, expected)

    def test_rejects_truncated_or_unexpectedly_padded_output(self):
        for length in (48479, 49921):
            with self.subTest(length=length):
                with self.assertRaises(sam.rc.RunnerError):
                    self.separator(length).separate_window(torch.zeros(2, 48480))

    def test_rejects_one_output_per_input_channel_instead_of_one_mono_stream(self):
        sep = self.separator(48480)
        sep.model.separate.return_value = SimpleNamespace(
            target=[torch.zeros(48480), torch.zeros(48480)],
            residual=[torch.zeros(48480), torch.zeros(48480)])
        with self.assertRaisesRegex(sam.rc.RunnerError, "one mono"):
            sep.separate_window(torch.zeros(2, 48480))


@unittest.skipIf(torch is None, "needs torch")
class EstimateTests(unittest.TestCase):
    """The model is replaced by a fake that returns half the mean stream, so plumbing is tested without weights."""

    def separator(self):
        sep = sam.Separator.__new__(sam.Separator)
        sep.torch = torch
        sep.bed = "residual"
        sep.separate_window = lambda chunk: torch.cat([0.5 * chunk, 0.25 * chunk])  # target, then residual
        return sep

    def test_model_windows_are_one_mean_channel_stream(self):
        import torchaudio

        t = torch.arange(sam.rc.SEPARATOR_SR * 3) / sam.rc.SEPARATOR_SR
        mix = torch.stack([0.1 * torch.sin(2 * torch.pi * 440 * t),
                           0.2 * torch.sin(2 * torch.pi * 660 * t)])
        calls = []
        sep = self.separator()
        inner = sep.separate_window
        sep.separate_window = lambda chunk: calls.append(chunk.clone()) or inner(chunk)
        sep.estimate(mix)
        expected = torchaudio.functional.resample(mix, sam.rc.SEPARATOR_SR, sam.NATIVE_SR).mean(0, keepdim=True)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].shape[0], 1)
        torch.testing.assert_close(calls[0], expected)

    def test_native_bed_is_the_model_residual(self):
        t = torch.arange(sam.rc.SEPARATOR_SR * 3) / sam.rc.SEPARATOR_SR
        mix = 0.1 * torch.stack([torch.sin(2 * torch.pi * 440 * t), torch.sin(2 * torch.pi * 660 * t)])
        sep = self.separator()
        sep.bed = "native"
        dialogue, bed = sep.estimate(mix)
        expected_dialogue = 0.5 * mix.mean(0, keepdim=True).repeat(2, 1)
        expected_bed = 0.25 * mix.mean(0, keepdim=True).repeat(2, 1)
        torch.testing.assert_close(bed, expected_bed, atol=2e-3, rtol=0)
        torch.testing.assert_close(dialogue, expected_dialogue, atol=2e-3, rtol=0)

    def test_custom_bed_is_the_mixture_minus_the_mono_target_and_lengths_match(self):
        # A tone well inside the band, so the 44.1 -> 48 -> 44.1 kHz round trip is close to exact.
        t = torch.arange(sam.rc.SEPARATOR_SR * 3) / sam.rc.SEPARATOR_SR
        mix = 0.1 * torch.stack([torch.sin(2 * torch.pi * 440 * t), torch.sin(2 * torch.pi * 660 * t)])
        dialogue, bed = self.separator().estimate(mix)
        self.assertEqual(dialogue.shape, mix.shape)
        torch.testing.assert_close(dialogue + bed, mix)
        expected_dialogue = 0.5 * mix.mean(0, keepdim=True).repeat(2, 1)
        torch.testing.assert_close(dialogue, expected_dialogue, atol=2e-3, rtol=0)

    def test_long_input_is_windowed(self):
        sep = self.separator()
        calls = []
        inner = sep.separate_window
        sep.separate_window = lambda chunk: calls.append(chunk.shape) or inner(chunk)
        with mock.patch.object(sam, "WINDOW_SECONDS", 1.0), mock.patch.object(sam, "OVERLAP_SECONDS", 0.25):
            sep.estimate(0.1 * torch.randn(2, int(sam.rc.SEPARATOR_SR * 3.5)))
        self.assertGreater(len(calls), 3)
        self.assertTrue(all(c == (1, sam.NATIVE_SR) for c in calls))


class XformersTests(unittest.TestCase):
    def test_stand_ins_import_and_refuse_to_run(self):
        import sys
        import types
        saved = {k: sys.modules.pop(k) for k in ("xformers", "xformers.ops") if k in sys.modules}
        try:
            with mock.patch.dict(sys.modules, {"xformers": types.ModuleType("xformers"),
                                               "xformers.ops": types.ModuleType("xformers.ops")}):
                self.assertTrue(sam.prepare_xformers().startswith("stand-in"))
                from xformers.ops import AttentionBias, fmha
                self.assertTrue(isinstance(AttentionBias, type))
                with self.assertRaises(sam.rc.RunnerError):
                    fmha.memory_efficient_attention(None, None, None)
        finally:
            sys.modules.update(saved)


class ProfileTests(unittest.TestCase):
    def test_candidates_have_float_full_band_profiles(self):
        for name in sam.MODELS:
            self.assertEqual(run_eval.CANDIDATE_PROFILES[name],
                             {"band_limit_hz": None, "output_bits": 32, "output_rounding": "nearest"})

    @unittest.skipIf(torch is None, "needs torch")
    def test_cpu_provider_is_refused(self):
        with self.assertRaises(sam.rc.RunnerError):
            sam.Separator(Path("unused"), "cpu")

    def test_native_and_custom_residual_profiles_are_distinguished(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.pt"
            checkpoint.write_bytes(b"test")
            native = sam.metadata(Path(directory), "sam-audio-small-native", "test")
            custom = sam.metadata(Path(directory), "sam-audio-small-residual", "test")
        self.assertEqual(native["residual_semantics"], "native-residual")
        self.assertEqual(native["input_channel_mixing"], "mean-all-channels")
        self.assertEqual(native["model_streams"], "1")
        self.assertEqual(custom["residual_semantics"], "custom-mix-minus-target")
        self.assertIn("not product", custom["bed"])


if __name__ == "__main__":
    unittest.main()
