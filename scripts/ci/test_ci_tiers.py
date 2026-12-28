import importlib.util
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


scope = load("ci_native_scope")
runner = load("run_ci_tests")


class ScopeTests(unittest.TestCase):
    def assert_tiers(self, paths, windows, linux, mac, event="pull_request"):
        self.assertEqual(scope.classify(paths, event), dict(zip(scope.PLATFORMS, (windows, linux, mac))))

    def test_cloud_only(self):
        self.assert_tiers(["src/Trackdub.Cloud.Aws/Queue.cs"], "skip", "skip", "skip")

    def test_pure_core_smoke(self):
        self.assert_tiers(["src/Trackdub.Domain/Entity.cs"], "smoke", "smoke", "smoke")

    def test_apple_worker(self):
        self.assert_tiers(["workers/apple/Sources/Worker.swift"], "skip", "skip", "full")

    def test_openvino(self):
        self.assert_tiers(["src/Trackdub.Inference.OpenVino/Backend.cs"], "full", "full", "smoke")

    def test_platform_specific_backend(self):
        self.assert_tiers(["src/Trackdub.Inference.Onnx/ExecutionProviders/Windows/Bootstrapper.cs"],
                          "full", "skip", "skip")
        self.assert_tiers(["src/Trackdub.Inference.Onnx/ExecutionProviders/Linux/Bootstrapper.cs"],
                          "skip", "full", "skip")
        self.assert_tiers(["src/Trackdub.Inference.Onnx/ExecutionProviders/Mac/Bootstrapper.cs"],
                          "skip", "skip", "full")

    def test_shared_native_contract_and_cloud_pin_full(self):
        self.assert_tiers(["src/Trackdub.Contracts/Hardware/Api.cs"], "full", "full", "full")
        self.assert_tiers(["src/Trackdub.Cloud/packages.lock.json"], "full", "full", "full")

    def test_shared_inference_full(self):
        self.assert_tiers(["src/Trackdub.Inference/Runtime/Foo.cs"], "full", "full", "full")

    def test_unknown_and_empty_fail_closed(self):
        self.assert_tiers(["new/unknown.file"], "full", "full", "full")
        self.assert_tiers([], "full", "full", "full")

    def test_union_and_global_configuration(self):
        self.assert_tiers(["workers/apple/main.swift", "src/Trackdub.Domain/Thing.cs"],
                          "smoke", "smoke", "full")
        self.assert_tiers(["src/Trackdub.Domain/Thing.cs", "Directory.Build.targets"],
                          "full", "full", "full")
        self.assert_tiers(["src/Trackdub.Domain/packages.lock.json"], "full", "full", "full")

    def test_push_schedule_release_manual_full(self):
        for event in ("push", "schedule", "workflow_dispatch"):
            self.assert_tiers(["src/Trackdub.Cloud/A.cs"], "full", "full", "full", event)


class SplitTests(unittest.TestCase):
    def test_all_projects_preserved_exactly_once(self):
        source = ROOT.parent.parent / "Trackdub.slnx"
        def projects(path):
            return {p.attrib["Path"] for p in ET.parse(path).iter("Project")}
        with tempfile.TemporaryDirectory() as directory:
            safe = Path(directory) / "safe.slnx"
            serial = Path(directory) / "serial.slnx"
            runner.split_solution(source, safe, serial)
            a, b = projects(safe), projects(serial)
            self.assertTrue(a)
            self.assertTrue(b)
            self.assertEqual(a | b, projects(source))
            self.assertFalse(a & b)
            self.assertEqual({Path(p.replace("\\\\", "/")).stem for p in a}, runner.PARALLEL)


if __name__ == "__main__":
    unittest.main()
