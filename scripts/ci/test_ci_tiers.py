import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
import re
import subprocess
from unittest.mock import patch, MagicMock

ROOT = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


scope = load("ci_native_scope")
runner = load("run_ci_tests")
sdk_check = load("check_dotnet_sdk")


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
        projects = [f"tests/{name}/{name}.csproj" for name in sorted(runner.PARALLEL)]
        projects += ["tests/Trackdub.Sdk.Tests/Trackdub.Sdk.Tests.csproj",
                     "tests/NewBackend.Tests/NewBackend.Tests.csproj", "src/Trackdub.Domain/Trackdub.Domain.csproj"]
        safe, serial = runner.project_groups(projects)
        self.assertEqual(set(safe) | set(serial), set(projects))
        self.assertFalse(set(safe) & set(serial))
        self.assertEqual({Path(p).stem for p in safe}, runner.PARALLEL)
        self.assertIn("tests/NewBackend.Tests/NewBackend.Tests.csproj", serial)

    def test_split_uses_sdk_and_checks_membership(self):
        original = ["tests/Trackdub.Domain.Tests/Trackdub.Domain.Tests.csproj",
                    "tests/Trackdub.Sdk.Tests/Trackdub.Sdk.Tests.csproj"]
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.slnx"
            source.write_text("<Solution />", encoding="utf-8")
            safe, serial = Path(directory) / "safe.slnx", Path(directory) / "serial.slnx"
            with patch.object(runner, "solution_projects", side_effect=[original, original[:1], original[1:]]), patch.object(runner.subprocess, "run") as run:
                runner.split_solution(source, safe, serial)
                self.assertEqual(run.call_args_list[0].args[0], ["dotnet", "sln", str(safe), "remove", original[1]])
                self.assertEqual(run.call_args_list[1].args[0], ["dotnet", "sln", str(serial), "remove", original[0]])
            with patch.object(runner, "solution_projects", side_effect=[original, []]), patch.object(runner.subprocess, "run"):
                with self.assertRaises(ValueError):
                    runner.split_solution(source, safe, serial)


class SmokeTests(unittest.TestCase):
    def test_every_filter_matches_a_declared_test_class(self):
        for project, pattern in runner.COMMON_SMOKE + sum(runner.SMOKE.values(), []):
            directory = ROOT.parent.parent / "tests" / project
            target = pattern.lstrip("*")
            self.assertTrue(any(re.search(r"\bclass\s+" + re.escape(target) + r"\b", path.read_text(encoding="utf-8-sig"))
                                for path in directory.rglob("*.cs") if "obj" not in path.parts),
                            f"Missing smoke class {project}/{target}")

    def test_windows_smoke_uses_built_native_tfms_and_no_duplicate_common_modules(self):
        for platform in ("windows_arm64", "linux_arm64", "macos"):
            with self.subTest(platform=platform), patch("sys.argv", ["run_ci_tests.py", "--tier", "smoke", "--platform", platform]), patch.object(runner, "execute") as execute, patch.object(runner, "configure_console"):
                runner.main()
            selected = []
            for call in execute.call_args_list:
                args = call.args[0]
                if "--filter-class" not in args:
                    continue
                project = args[args.index("--project") + 1]
                pattern = args[args.index("--filter-class") + 1]
                framework = args[args.index("-f") + 1]
                selected.append((project, pattern))
                if platform == "windows_arm64" and (pattern.startswith("*Windows") or pattern == "*ResourceTelemetryRegistrationTests"):
                    self.assertEqual(framework, "net11.0-windows10.0.19041.0")
                    self.assertNotIn("/Trackdub.Inference.Tests/", project)
                    # The project clears the inherited single TFM, so the
                    # native executable exists after solution compilation.
                    text = (ROOT.parent.parent / project).read_text(encoding="utf-8")
                    self.assertIn('<TargetFramework Condition=', text)
                else:
                    self.assertEqual(framework, "net11.0")
            self.assertEqual(len(selected), len(set(selected)))
            self.assertEqual(sum(pattern == "*ResourceTelemetryRegistrationTests" for _, pattern in selected), 1)

    def test_x64_smoke_rejected_explicitly(self):
        for platform in ("windows", "linux"):
            with patch("sys.argv", ["run_ci_tests.py", "--tier", "smoke", "--platform", platform]), patch.object(runner, "configure_console"):
                with self.assertRaises(SystemExit) as error:
                    runner.main()
                self.assertEqual(error.exception.code, 2)

    def test_diff_uses_merge_base_and_includes_renames(self):
        base = "a" * 40
        with patch.object(scope.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, b"old.cs\0new.cs\0")) as run:
            self.assertEqual(scope.changed_paths(base), ["old.cs", "new.cs"])
            command = run.call_args.args[0]
            self.assertIn(f"{base}...HEAD", command)
            self.assertIn("--no-renames", command)

    @staticmethod
    def process(lines, code):
        process = MagicMock()
        process.stdout = iter(lines)
        process.wait.return_value = code
        wrapper = MagicMock()
        wrapper.__enter__.return_value = process
        return wrapper

    def test_handshake_retries_combined_output_only(self):
        failure = self.process(["Test process did not return valid JSON\n"], 1)
        success = self.process(["passed: 1\n"], 0)
        with patch.object(runner.subprocess, "Popen", side_effect=[failure, success]) as popen, patch.object(runner.time, "sleep"):
            runner.execute(["test"], True)
            self.assertEqual(popen.call_count, 2)
            self.assertEqual(popen.call_args.kwargs["stderr"], subprocess.STDOUT)

    def test_redirected_windows_console_preserves_utf8_test_log(self):
        stdout_raw, stderr_raw = io.BytesIO(), io.BytesIO()
        with io.TextIOWrapper(stdout_raw, encoding="cp1252", errors="strict", newline="\n") as stdout, io.TextIOWrapper(stderr_raw, encoding="cp1252", errors="strict", newline="\n") as stderr:
            # A real Windows CI test emitted this arrow. Verify both streams
            # without mutating the process's actual stdout or stderr.
            diagnostic = "provider \u2192 cpu\n"
            with patch.object(runner.sys, "stdout", stdout), patch.object(runner.sys, "stderr", stderr):
                runner.configure_console()
                print(diagnostic, end="", flush=True)
                print(diagnostic, end="", flush=True, file=runner.sys.stderr)
            self.assertEqual(stdout_raw.getvalue(), diagnostic.encode("utf-8"))
            self.assertEqual(stderr_raw.getvalue(), diagnostic.encode("utf-8"))

    def test_assertion_failure_never_retried(self):
        failure = self.process(["Catastrophic failure in assertion message\n", "\x1b[m  failed: 1\n"], 1)
        with patch.object(runner.subprocess, "Popen", return_value=failure) as popen, patch.object(runner.time, "sleep"):
            with self.assertRaises(subprocess.CalledProcessError):
                runner.execute(["test"], True)
            self.assertEqual(popen.call_count, 1)


class SdkTests(unittest.TestCase):
    def test_exact_and_explicit_latest_patch_only(self):
        policy = {"version": "11.0.100", "rollForward": "latestPatch"}
        for version in ("11.0.100", "11.0.101", "11.0.199"):
            self.assertTrue(sdk_check.compatible(version, policy))
        for version in ("11.0.099", "11.0.200", "10.0.900", "11.1.100", "11.0.101-preview"):
            self.assertFalse(sdk_check.compatible(version, policy))
        self.assertFalse(sdk_check.compatible("11.0.101", {"version":"11.0.100","rollForward":"disable"}))


if __name__ == "__main__":
    unittest.main()
