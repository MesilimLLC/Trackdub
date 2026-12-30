"""Short-read diagnostics for the developer-only FFmpeg frame stream."""
import importlib.util
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch


class FrameTests(unittest.TestCase):
    def test_partial_frame_reports_decoder_status_before_reshape(self):
        path = Path(__file__).resolve().parents[1] / "automatic_av.py"
        spec = importlib.util.spec_from_file_location("automatic_av", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        metadata = {"streams": [{"width": 2, "height": 1}],
                    "frames": [{"best_effort_timestamp_time": 0}]}
        with patch.object(module.subprocess, "check_output", return_value=json.dumps(metadata)), \
                patch.object(module.subprocess, "Popen") as popen:
            process = popen.return_value.__enter__.return_value
            process.stdout = io.BytesIO(b"abc")
            process.wait.return_value = 7
            with self.assertRaisesRegex(ValueError, "frame 0: got 3 of 6 bytes .*exit 7"):
                list(module.frames("control.mp4"))
            process.wait.assert_called_once()


if __name__ == "__main__":
    unittest.main()
