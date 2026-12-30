"""Regression tests for the Container Image PR selector."""

import os
import re
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

import container_image_scope as scope

ROOT = Path(__file__).resolve().parents[2]


class ContainerImageScopeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cwd = os.getcwd()
        os.chdir(ROOT)
        try:
            cls.projects = scope.image_projects(scope.source_projects())
        finally:
            os.chdir(cwd)

    def test_triggers_match_the_workflow_pull_request_paths(self):
        workflow = (ROOT / ".github/workflows/container-image.yml").read_text(encoding="utf-8")
        block = workflow.split("  pull_request:\n    paths:\n", 1)[1].split("\n  workflow_dispatch:", 1)[0]
        self.assertEqual(tuple(re.findall(r"- '([^']+)'", block)), scope.TRIGGERS)

    def test_a_failed_scope_job_still_builds_the_images(self):
        workflow = (ROOT / ".github/workflows/container-image.yml").read_text(encoding="utf-8")
        self.assertIn("if: ${{ !cancelled() && (needs.scope.result != 'success' || "
                      "needs.scope.outputs.build == 'true') }}", workflow)

    def test_image_projects_follow_references_and_build_files(self):
        for name in ("Trackdub.Cli", "Trackdub.Api", "Trackdub.CloudJobAdapter", "Trackdub.Cloud.Aws",
                     "Trackdub.Inference.Onnx", "Trackdub.OnnxRuntime.Dnnl.Native", "Trackdub.Analyzers"):
            self.assertIn(name, self.projects)
        for name in ("Trackdub.Benchmarks", "Trackdub.Benchmarks.DevHost", "Trackdub.Benchmarks.Micro",
                     "Trackdub.Tools", "DubBench", "DubBench.DevHost"):
            self.assertNotIn(name, self.projects)

    def test_a_new_reference_pulls_a_project_into_the_image(self):
        files = {
            "src/Trackdub.Cli/Trackdub.Cli.csproj": '<ProjectReference Include="..\\Trackdub.Tools\\Trackdub.Tools.csproj" />',
            "src/Trackdub.Tools/Trackdub.Tools.csproj": "",
        }
        projects = scope.image_projects(["Trackdub.Cli", "Trackdub.Tools", "DubBench"], files.get)
        self.assertIn("Trackdub.Tools", projects)
        self.assertNotIn("DubBench", projects)

    def test_only_a_path_names_a_project(self):
        self.assertTrue(scope.names_path("Trackdub.Tools", "$(Root)src/Trackdub.Tools/bin"))
        self.assertTrue(scope.names_path("Trackdub.Tools", "..\\Trackdub.Tools.csproj"))
        self.assertFalse(scope.names_path("Trackdub.Tools", '<InternalsVisibleTo Include="Trackdub.Tools" />'))
        self.assertFalse(scope.names_path("Trackdub.Tools", "src/Trackdub.Tools.Tests/"))

    def test_non_pr_events_and_unknown_diffs_build(self):
        for event in ("push", "workflow_dispatch", "unknown"):
            self.assertTrue(scope.needs_image(["docs/guide.md"], event, self.projects))
        self.assertTrue(scope.needs_image(None, "pull_request", self.projects))
        self.assertTrue(scope.needs_image([], "pull_request", self.projects))
        self.assertIsNone(scope.changed_paths("not-a-sha"))
        with patch.object(scope.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "git")):
            self.assertIsNone(scope.changed_paths("a" * 40))

    def test_projects_outside_the_image_skip(self):
        self.assertFalse(scope.needs_image(
            ["src/Trackdub.Benchmarks/Portable/PortableBenchmarkModels.cs",
             "tests/Trackdub.Benchmarks.Tests/PortableTests.cs", "docs/benchmarks/guide.md"],
            "pull_request", self.projects))

    def test_image_code_and_build_inputs_build(self):
        for path in ("src/Trackdub.Cli/Program.cs", "src/Trackdub.Inference.Onnx/OnnxSession.cs",
                     "src/Trackdub.OnnxRuntime.Dnnl.Native/Trackdub.OnnxRuntime.Dnnl.Native.csproj",
                     "src/Directory.Build.props", "Dockerfile",
                     "Directory.Packages.props", "scripts/docker/verify-runtime.sh",
                     ".github/workflows/container-image.yml"):
            self.assertTrue(scope.needs_image([path, "src/Trackdub.Tools/Tool.cs"], "pull_request", self.projects), path)


if __name__ == "__main__":
    unittest.main()
