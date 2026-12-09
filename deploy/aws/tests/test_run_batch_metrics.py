"""Validate the worker's local CloudWatch payload without opening a socket."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest


class CloudWatchPayloadTests(unittest.TestCase):
    def test_payload_routes_to_the_stack_log_group(self):
        script = Path(__file__).resolve().parents[1] / "run-batch.sh"
        source = script.read_text(encoding="utf-8")
        emitter = re.search(r"(?ms)^emit_metric\(\) \{.*?^\}", source)
        self.assertIsNotNone(emitter)
        socket = "> /dev/udp/127.0.0.1/25888"
        function = emitter.group(0)
        self.assertEqual(1, function.count(socket))
        function = function.replace(socket, "")
        with tempfile.TemporaryDirectory() as temp:
            fixture = Path(temp) / "emit.sh"
            fixture.write_bytes((function + '\nemit_metric ClipsFailed Count 1\n').encode())
            result = subprocess.run(
                [shutil.which("bash") or "bash", "./emit.sh"], cwd=temp,
                env={**os.environ, "CW_AGENT_PARAM": "/testing/config",
                     "CW_LOG_GROUP": "/trackdub/fixture/render-worker",
                     "INSTANCE_TYPE_NAME": "g6.xlarge"},
                capture_output=True, text=True, check=True,
            )
        event = json.loads(result.stdout)
        self.assertEqual("/trackdub/fixture/render-worker", event["_aws"]["LogGroupName"])
        self.assertEqual(1, event["ClipsFailed"])
        self.assertEqual("Trackdub/Render", event["_aws"]["CloudWatchMetrics"][0]["Namespace"])


if __name__ == "__main__":
    unittest.main()
