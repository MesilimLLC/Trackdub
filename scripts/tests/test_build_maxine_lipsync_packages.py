import hashlib
import io
import json
import os
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_maxine_lipsync_packages as pkg  # noqa: E402

MANIFEST = (
    REPO_ROOT
    / "src/Trackdub.Inference/Runtime/ModelManifest/bundled-models.manifest.json"
)
FEATURES = (pkg.LIPSYNC, *pkg.DEPENDENCIES)
LIB_NAMES = {
    "nvarlipsync": "nvARLipSync",
    "nvarfaceboxdetection": "nvARFaceBoxDetection",
    "nvarlandmarkdetection": "nvARLandmarkDetection",
}


def version_of(feature: str) -> str:
    return (
        pkg.DEFAULT_VERSION
        if feature == pkg.LIPSYNC
        else pkg.DEFAULT_DEPENDENCY_VERSION
    )


def write_zip(path: Path, files: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)


def write_tgz(
    path: Path, files: dict[str, bytes], links: dict[str, str] | None = None
) -> None:
    with tarfile.open(path, "w:gz") as tf:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
        for name, target in (links or {}).items():
            info = tarfile.TarInfo(name)
            info.type = tarfile.SYMTYPE
            info.linkname = target
            tf.addfile(info)


def make_ngc_dir(
    root: Path,
    skip: str | None = None,
    size: int = 256,
    core_links: dict[str, str] | None = None,
) -> None:
    """A synthetic --ngc-dir with every download the script reads, in the layouts NGC ships."""
    blob = lambda: os.urandom(size)  # noqa: E731
    for tag in ("windows", "woa"):
        folder = root / f"ar_sdk_core_v{pkg.DEFAULT_CORE_VERSION}_{tag}"
        if folder.name == skip:
            continue
        folder.mkdir()
        write_zip(
            folder / f"ARSDK_{tag}_{pkg.DEFAULT_CORE_VERSION}.zip",
            {
                "ARSDK/bin/nvARPose.dll": blob(),
                "ARSDK/bin/models/face_model3.nvf": blob(),
                "ARSDK/features/install_feature.ps1": b"ps1",
            },
        )
    linux_core = root / f"ar_sdk_core_v{pkg.DEFAULT_CORE_VERSION}_linux"
    if linux_core.name != skip:
        linux_core.mkdir()
        write_tgz(
            linux_core / f"ARSDK_linux_{pkg.DEFAULT_CORE_VERSION}.tgz",
            {
                "ARSDK/lib/libnvARPose.so.1.2.1": blob(),
                "ARSDK/lib/models/face_model3.nvf": blob(),
                "ARSDK/external/tensorrt/lib/libnvinfer.so.10.9.0": blob(),
            },
            (
                core_links
                if core_links is not None
                else {
                    "ARSDK/lib/libnvARPose.so": "libnvARPose.so.1.2.1",
                    "ARSDK/external/tensorrt/lib/libnvinfer.so.10": "libnvinfer.so.10.9.0",
                }
            ),
        )
        write_tgz(
            linux_core / f"ARSDK_triton_{pkg.DEFAULT_CORE_VERSION}.tgz",
            {"ARSDK/triton.txt": b"ignored"},
        )
    for feature in FEATURES:
        version = version_of(feature)
        lib = LIB_NAMES[feature]
        for tag in ("windows", "woa", "linux"):
            folder = root / f"{feature}_v{version}_lib_{tag}"
            if folder.name == skip:
                continue
            folder.mkdir()
            if tag == "linux":
                write_tgz(
                    folder / f"{version}_lib_linux.tar.gz",
                    {
                        f"{feature}/lib/lib{lib}.so": blob(),
                        f"{feature}/{lib}_models.txt": b"#",
                    },
                )
            else:
                write_zip(
                    folder / f"{version}_lib_{tag}.zip",
                    {
                        f"{feature}/bin/{lib}.dll": blob(),
                        f"{feature}/{lib}_models.txt": b"#",
                    },
                )
        for spec in pkg.PACKAGES:
            if spec.role != "models":
                continue
            folder = root / f"{feature}_v{version}_{spec.model_tag}"
            if folder.name == skip:
                continue
            folder.mkdir()
            stem = "lipsync_fp16" if feature == pkg.LIPSYNC else feature
            (folder / f"{stem}_{spec.sm}.engine.trtpkg").write_bytes(blob())


def run_main(ngc: Path, out: Path, *extra: str) -> int:
    return pkg.main(["--ngc-dir", str(ngc), "--output", str(out), *extra])


def load_snippet(out: Path) -> dict[str, dict]:
    snippet = json.loads((out / "packages.snippet.json").read_text(encoding="utf-8"))
    return {e["package_id"]: e for e in snippet}


class BuildPackagesTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.ngc = self.tmp / "ngc"
        self.out = self.tmp / "out"
        self.ngc.mkdir()

    def test_windows_libs_package_is_the_core_plus_three_features_in_nvidias_layout(
        self,
    ):
        make_ngc_dir(self.ngc)
        self.assertEqual(0, run_main(self.ngc, self.out, "--only", "libs-windows-x64"))
        with zipfile.ZipFile(self.out / "libs-windows-x64.zip") as zf:
            names = zf.namelist()
        self.assertIn("bin/nvARPose.dll", names)
        self.assertIn("features/install_feature.ps1", names)
        for feature in FEATURES:
            self.assertIn(f"features/{feature}/bin/{LIB_NAMES[feature]}.dll", names)
        self.assertFalse(any(n.startswith("ARSDK/") for n in names))

    def test_linux_libs_package_is_a_tar_gz_that_keeps_symlinks_and_skips_triton(self):
        make_ngc_dir(self.ngc)
        self.assertEqual(0, run_main(self.ngc, self.out, "--only", "libs-linux-x64"))
        entry = load_snippet(self.out)["libs-linux-x64"]
        self.assertTrue(entry["download_url"].endswith("/libs-linux-x64.tar.gz"))
        self.assertEqual(pkg.SOFTWARE_LICENSE_URL, entry["license_url"])
        with tarfile.open(self.out / "libs-linux-x64.tar.gz") as tf:
            members = {m.name: m for m in tf.getmembers()}
        self.assertTrue(members["lib/libnvARPose.so"].issym())
        self.assertEqual("libnvARPose.so.1.2.1", members["lib/libnvARPose.so"].linkname)
        self.assertTrue(members["external/tensorrt/lib/libnvinfer.so.10"].issym())
        self.assertIn("features/nvarlipsync/lib/libnvARLipSync.so", members)
        self.assertNotIn("triton.txt", members)
        self.assertTrue(all(m.mtime == 0 for m in members.values()))

    def test_models_package_holds_every_features_models_flat_in_the_platform_model_folder(
        self,
    ):
        make_ngc_dir(self.ngc)
        self.assertEqual(
            0,
            run_main(
                self.ngc,
                self.out,
                "--only",
                "models-linux-x64-sm86",
                "--only",
                "models-windows-x64-sm86",
            ),
        )
        with zipfile.ZipFile(self.out / "models-linux-x64-sm86.zip") as zf:
            self.assertEqual(
                sorted(
                    [
                        "lib/models/lipsync_fp16_86.engine.trtpkg",
                        "lib/models/nvarfaceboxdetection_86.engine.trtpkg",
                        "lib/models/nvarlandmarkdetection_86.engine.trtpkg",
                    ]
                ),
                zf.namelist(),
            )
        with zipfile.ZipFile(self.out / "models-windows-x64-sm86.zip") as zf:
            self.assertTrue(all(n.startswith("bin/models/") for n in zf.namelist()))
        entry = load_snippet(self.out)["models-linux-x64-sm86"]
        data = (self.out / "models-linux-x64-sm86.zip").read_bytes()
        self.assertEqual(entry["sha256"], hashlib.sha256(data).hexdigest())
        self.assertEqual(entry["size_bytes"], len(data))
        self.assertEqual(pkg.MODEL_LICENSE_URL, entry["license_url"])

    def test_windows_sm100_models_also_serve_sm120(self):
        make_ngc_dir(self.ngc)
        self.assertEqual(
            0, run_main(self.ngc, self.out, "--only", "models-windows-x64-sm100")
        )
        self.assertEqual(
            [120], load_snippet(self.out)["models-windows-x64-sm100"]["compatible_sms"]
        )

    def test_build_is_reproducible(self):
        make_ngc_dir(self.ngc)
        self.assertEqual(
            0,
            run_main(
                self.ngc,
                self.out,
                "--only",
                "libs-linux-x64",
                "--only",
                "libs-windows-x64",
            ),
        )
        first = load_snippet(self.out)
        self.assertEqual(
            0,
            run_main(
                self.ngc,
                self.tmp / "again",
                "--only",
                "libs-linux-x64",
                "--only",
                "libs-windows-x64",
            ),
        )
        second = load_snippet(self.tmp / "again")
        for package_id in first:
            self.assertEqual(
                first[package_id]["sha256"], second[package_id]["sha256"], package_id
            )

    def test_parts_split_to_part_size_and_rejoin_to_the_hashed_archive(self):
        make_ngc_dir(self.ngc, size=12000)
        part_size = 5000
        self.assertEqual(
            0,
            run_main(
                self.ngc,
                self.out,
                "--only",
                "libs-windows-x64",
                "--part-size",
                str(part_size),
            ),
        )
        entry = load_snippet(self.out)["libs-windows-x64"]
        self.assertGreater(entry["part_count"], 1)
        parts = sorted(self.out.glob("libs-windows-x64.zip.part*"))
        self.assertEqual(entry["part_count"], len(parts))
        self.assertEqual("libs-windows-x64.zip.part001", parts[0].name)
        self.assertFalse((self.out / "libs-windows-x64.zip").exists())
        for part in parts[:-1]:
            self.assertEqual(part_size, part.stat().st_size)
        joined = b"".join(p.read_bytes() for p in parts)
        self.assertEqual(entry["size_bytes"], len(joined))
        self.assertEqual(entry["sha256"], hashlib.sha256(joined).hexdigest())

    def test_rerun_removes_parts_left_by_an_earlier_larger_split(self):
        archive = self.tmp / "pkg.zip"
        archive.write_bytes(os.urandom(100))
        self.assertEqual(pkg.split_file(archive, 30), 4)
        archive.write_bytes(os.urandom(100))
        self.assertEqual(pkg.split_file(archive, 60), 2)
        parts = sorted(p.name for p in self.tmp.glob("pkg.zip.part*"))
        self.assertEqual(parts, ["pkg.zip.part001", "pkg.zip.part002"])

    def test_snippet_matches_manifest_package_schema(self):
        make_ngc_dir(self.ngc)
        self.assertEqual(0, run_main(self.ngc, self.out))
        snippet = load_snippet(self.out)
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        lipsync = next(
            e
            for e in manifest["models"]
            if e["model_id"] == "nvidia/maxine-arsdk-lipsync"
        )
        catalog = {p["package_id"]: p for p in lipsync["component_package"]["packages"]}
        self.assertEqual(set(catalog), set(snippet))
        for package_id, entry in snippet.items():
            expected = catalog[package_id]
            self.assertEqual(list(expected.keys()), list(entry.keys()), package_id)
            for key in (
                "role",
                "os",
                "arch",
                "runtime_version",
                "license_url",
                "ngc_ref",
                "download_url",
            ):
                self.assertEqual(expected[key], entry[key], f"{package_id}.{key}")
            self.assertEqual(expected.get("sm"), entry.get("sm"))
            self.assertEqual(
                expected.get("compatible_sms"), entry.get("compatible_sms")
            )
            self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$")
            self.assertGreater(entry["size_bytes"], 0)

    def test_missing_dependency_download_fails_before_writing_any_package(self):
        make_ngc_dir(
            self.ngc,
            skip=f"nvarlandmarkdetection_v{pkg.DEFAULT_DEPENDENCY_VERSION}_models_linux_sm90",
        )
        self.assertEqual(1, _run_quiet(self.ngc, self.out))
        self.assertFalse(list(self.out.glob("*.zip*")))
        self.assertFalse((self.out / "packages.snippet.json").exists())

    def test_missing_core_names_the_ngc_tag(self):
        make_ngc_dir(self.ngc, skip=f"ar_sdk_core_v{pkg.DEFAULT_CORE_VERSION}_woa")
        with self.assertRaisesRegex(pkg.PackagingError, "ar_sdk_core:1.2.1.0_woa"):
            pkg.check_sources(
                self.ngc,
                pkg.Versions(
                    pkg.DEFAULT_VERSION,
                    pkg.DEFAULT_CORE_VERSION,
                    pkg.DEFAULT_DEPENDENCY_VERSION,
                ),
            )

    def test_symlink_that_leaves_the_package_is_rejected(self):
        make_ngc_dir(
            self.ngc, core_links={"ARSDK/lib/libnvARPose.so": "../../../etc/passwd"}
        )
        self.assertEqual(1, _run_quiet(self.ngc, self.out, "--only", "libs-linux-x64"))

    def test_models_without_the_generic_lipsync_model_are_rejected(self):
        make_ngc_dir(self.ngc)
        folder = self.ngc / f"nvarlipsync_v{pkg.DEFAULT_VERSION}_models_linux_sm75"
        for model in folder.iterdir():
            model.rename(folder / model.name.replace("lipsync_fp16", "lipsync_DE_fp16"))
        self.assertEqual(
            1, _run_quiet(self.ngc, self.out, "--only", "models-linux-x64-sm75")
        )

    def test_host_exe_lands_at_the_root_of_the_matching_windows_libs_package_only(self):
        make_ngc_dir(self.ngc)
        host = self.tmp / "host.exe"
        host.write_bytes(b"MZ")
        self.assertEqual(
            0,
            run_main(
                self.ngc,
                self.out,
                "--host-exe",
                str(host),
                "--only",
                "libs-windows-x64",
                "--only",
                "libs-windows-arm64",
            ),
        )
        with zipfile.ZipFile(self.out / "libs-windows-x64.zip") as zf:
            self.assertIn("trackdub-maxine-lipsync-host.exe", zf.namelist())
        with zipfile.ZipFile(self.out / "libs-windows-arm64.zip") as zf:
            self.assertNotIn("trackdub-maxine-lipsync-host.exe", zf.namelist())


class _quiet_stderr:
    def __enter__(self):
        self._old = sys.stderr
        sys.stderr = io.StringIO()
        return self

    def __exit__(self, *exc):
        sys.stderr = self._old
        return False


def _run_quiet(ngc: Path, out: Path, *extra: str) -> int:
    with _quiet_stderr():
        return run_main(ngc, out, *extra)


if __name__ == "__main__":
    unittest.main()
