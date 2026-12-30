"""Regression tests for the portable benchmark lane selector."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import portable_kit_scope as scope


class PortableKitScopeTests(unittest.TestCase):
    def test_all_non_pr_events_qualify_all_artifacts(self):
        for event in ("push", "schedule", "workflow_dispatch", "unknown"):
            self.assertEqual(scope.select(["docs/guide.md"], event), scope.ALL)

    def test_unknown_or_failed_diff_runs_full_matrix(self):
        self.assertEqual(scope.select(None, "pull_request"), scope.ALL)
        self.assertEqual(scope.select([], "pull_request"), scope.ALL)
        self.assertEqual(scope.select(["new-unclassified-file"], "pull_request"), scope.ALL)
        with patch.object(scope.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "git")):
            self.assertIsNone(scope.changed_paths("a" * 40))
        self.assertIsNone(scope.changed_paths("not-a-sha"))

    def test_apple_native_changes_only_require_mac_archive(self):
        for path in (
            "workers/apple/Sources/TrackdubAppleWorker/main.swift",
            "workers/apple/Package.resolved",
            "scripts/benchmark-kit/build-apple-worker.sh",
            "src/Trackdub.Inference.Apple/AppleNativeRuntimePlanContributor.cs",
        ):
            self.assertEqual(scope.select([path], "pull_request"), scope.MAC)

    def test_windows_provider_changes_only_require_windows_archives(self):
        self.assertEqual(
            scope.select(["src/Trackdub.Inference.Onnx/ExecutionProviders/Windows/Bootstrapper.cs"], "pull_request"),
            scope.WINDOWS,
        )

    def test_linux_provider_changes_require_linux_archives_and_images(self):
        self.assertEqual(
            scope.select(["src/Trackdub.Inference.Onnx/ExecutionProviders/Linux/Bootstrapper.cs"], "pull_request"),
            scope.LINUX | scope.DOCKER,
        )

    def test_shared_project_pins_and_deferred_implementations_fail_closed(self):
        for path in (
            "src/Trackdub.Inference.Apple/Trackdub.Inference.Apple.csproj",
            "src/Trackdub.Inference.Apple/packages.lock.json",
            "src/Trackdub.Inference.Onnx/WindowsMl/WindowsMlExecutionProviderBootstrapper.Deferred.cs",
            "src/Trackdub.Inference.Onnx/OnnxExecutionSessionFactory.CudaOptions.cs",
            "src/Trackdub.Inference/Runtime/ModelManifest/bundled-models.manifest.json",
            "Directory.Packages.props",
            "tests/Fixtures/cloud-poc/source.wav",
            ".github/workflows/portable-benchmark-kit.yml",
            ".github/actions/build-portable-kit/action.yml",
        ):
            self.assertEqual(scope.select([path], "pull_request"), scope.ALL)

    def test_dockerfile_only_selects_its_image(self):
        self.assertEqual(scope.select(["Dockerfile.benchmark-cpu"], "pull_request"), {"docker_cpu"})
        self.assertEqual(scope.select(["Dockerfile.benchmark-cuda.dockerignore"], "pull_request"), {"docker_cuda"})

    def test_script_changes_match_the_artifacts_they_build(self):
        cases = (
            ("build-portable-kit.ps1", scope.WINDOWS),
            ("build-portable-kit.sh", scope.LINUX | scope.MAC),
            ("upload-evidence-run.ps1", scope.ARCHIVES),
        )
        for script, lanes in cases:
            self.assertEqual(scope.select([f"scripts/benchmark-kit/{script}"], "pull_request"), lanes)

    def test_docs_and_test_source_do_not_build_artifacts(self):
        self.assertFalse(scope.select([
            "README.md", "docs/guide.md", "tests/Trackdub.Sdk.Tests/SomeTests.cs",
            ".github/workflows/ci.yml", "src/Trackdub.Cloud.Aws/Queue.cs",
        ], "pull_request"))

    def test_portable_code_builds_primary_archives_and_the_platforms_it_names(self):
        path = "src/Trackdub.Application/Projects/Store.cs"
        cases = (
            ("return x + 1;", scope.PRIMARY),
            ("OperatingSystem.IsWindows()", scope.PRIMARY | scope.WINDOWS),
            ("OSPlatform.Linux", scope.PRIMARY | scope.LINUX | scope.DOCKER),
            ("OperatingSystem.IsMacOS()", scope.PRIMARY | scope.MAC),
            ("CudaProviderOptions", scope.PRIMARY | scope.CUDA),
        )
        for contents, lanes in cases:
            self.assertEqual(scope.select([path], "pull_request", lambda _: contents), lanes)

    def test_unreadable_portable_code_and_shared_contracts_fail_closed(self):
        self.assertEqual(scope.select(["src/Trackdub.Benchmarks/Gone.cs"], "pull_request", lambda _: None), scope.ALL)
        self.assertEqual(
            scope.select(["src/Trackdub.Contracts/Hardware/Api.cs"], "pull_request", lambda _: "record Api;"),
            scope.ALL,
        )

    def test_projects_outside_the_kit_host_and_repo_tooling_build_nothing(self):
        self.assertFalse(scope.select([
            "src/Trackdub.Cli/Program.cs", "src/Trackdub.Sdk/PresetStore.cs", "src/DubBench/App.cs",
            ".agents/skills/x/SKILL.md", "REVIEW_RULES.yaml", ".gitignore",
        ], "pull_request", lambda _: "OperatingSystem.IsWindows()"))

    def test_mixed_diff_unions_affected_lanes(self):
        self.assertEqual(
            scope.select(["workers/apple/Package.swift", "Dockerfile.benchmark-cpu"], "pull_request"),
            scope.MAC | {"docker_cpu"},
        )

    def test_diff_makes_renames_visible_in_both_directions(self):
        result = subprocess.CompletedProcess([], 0, b"workers/apple/Old.swift\0src/Foo/New.cs\0", b"")
        with patch.object(scope.subprocess, "run", return_value=result) as run:
            paths = scope.changed_paths("a" * 40)
        self.assertIn("--no-renames", run.call_args.args[0])
        self.assertIn("-z", run.call_args.args[0])
        self.assertEqual(scope.select(paths, "pull_request"), scope.ALL)

    def test_outputs_include_false_for_every_unaffected_lane(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp, "output.txt")
            with patch.dict(os.environ, {"GITHUB_EVENT_NAME": "pull_request", "GITHUB_OUTPUT": str(output)}):
                with patch.object(scope, "changed_paths", return_value=["workers/apple/Package.swift"]):
                    scope.main()
            values = dict(line.split("=") for line in output.read_text().splitlines())
            self.assertEqual(set(values), scope.ALL)
            self.assertEqual({k for k, v in values.items() if v == "true"}, scope.MAC)


if __name__ == "__main__":
    unittest.main()
