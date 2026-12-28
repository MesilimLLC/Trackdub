import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_maxine_lipsync_packages as pkg  # noqa: E402

MANIFEST = REPO_ROOT / "src/Trackdub.Inference/Runtime/ModelManifest/bundled-models.manifest.json"


def make_ngc_dir(root: Path, version: str = "1.2.1.0", skip: str | None = None, size: int = 256) -> None:
    for _, role, _, _, _, suffix in pkg.PACKAGES:
        if suffix == skip:
            continue
        folder = root / f"nvarlipsync_v{version}_{suffix}"
        if role == "libs":
            (folder / "bin").mkdir(parents=True)
            (folder / "bin" / "nvARPose.dll").write_bytes(os.urandom(size))
        else:
            (folder / "models").mkdir(parents=True)
            (folder / "models" / "lipsync.trtpkg").write_bytes(os.urandom(size))


def run_main(ngc: Path, out: Path, *extra: str) -> int:
    return pkg.main(["--ngc-dir", str(ngc), "--output", str(out), *extra])


class BuildPackagesTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.ngc = self.tmp / "ngc"
        self.out = self.tmp / "out"
        self.ngc.mkdir()

    def test_unsplit_zip_hash_size_and_layout(self):
        make_ngc_dir(self.ngc)
        self.assertEqual(0, run_main(self.ngc, self.out))
        snippet = json.loads((self.out / "packages.snippet.json").read_text(encoding="utf-8"))
        by_id = {e["package_id"]: e for e in snippet}
        self.assertEqual(15, len(snippet))
        entry = by_id["models-linux-x64-sm86"]
        data = (self.out / "models-linux-x64-sm86.zip").read_bytes()
        self.assertEqual(entry["sha256"], hashlib.sha256(data).hexdigest())
        self.assertEqual(entry["size_bytes"], len(data))
        self.assertEqual(1, entry["part_count"])
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            self.assertEqual(["bin/models/lipsync.trtpkg"], zf.namelist())
        with zipfile.ZipFile(self.out / "libs-windows-x64.zip") as zf:
            self.assertEqual(["bin/nvARPose.dll"], zf.namelist())

    def test_parts_split_to_part_size_and_rejoin_to_the_hashed_zip(self):
        make_ngc_dir(self.ngc, size=12000)
        part_size = 5000
        self.assertEqual(0, run_main(self.ngc, self.out, "--part-size", str(part_size)))
        snippet = json.loads((self.out / "packages.snippet.json").read_text(encoding="utf-8"))
        entry = next(e for e in snippet if e["package_id"] == "libs-windows-x64")
        self.assertGreater(entry["part_count"], 1)
        parts = sorted(self.out.glob("libs-windows-x64.zip.part*"))
        self.assertEqual(entry["part_count"], len(parts))
        self.assertEqual("libs-windows-x64.zip.part001", parts[0].name)
        self.assertFalse((self.out / "libs-windows-x64.zip").exists())
        for part in parts[:-1]:
            self.assertEqual(part_size, part.stat().st_size)
        self.assertLessEqual(parts[-1].stat().st_size, part_size)
        joined = b"".join(p.read_bytes() for p in parts)
        self.assertEqual(entry["size_bytes"], len(joined))
        self.assertEqual(entry["sha256"], hashlib.sha256(joined).hexdigest())

    def test_rerun_removes_parts_left_by_an_earlier_larger_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            zip_path = Path(tmp) / "pkg.zip"
            zip_path.write_bytes(os.urandom(100))
            self.assertEqual(pkg.split_file(zip_path, 30), 4)
            zip_path.write_bytes(os.urandom(100))
            self.assertEqual(pkg.split_file(zip_path, 60), 2)
            parts = sorted(p.name for p in Path(tmp).glob("pkg.zip.part*"))
            self.assertEqual(parts, ["pkg.zip.part001", "pkg.zip.part002"])

    def test_snippet_matches_manifest_package_schema(self):
        make_ngc_dir(self.ngc)
        run_main(self.ngc, self.out)
        snippet = json.loads((self.out / "packages.snippet.json").read_text(encoding="utf-8"))
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        entries = manifest["models"] if isinstance(manifest, dict) else manifest
        lipsync = next(e for e in entries if e["model_id"] == "nvidia/maxine-arsdk-lipsync")
        catalog = {p["package_id"]: p for p in lipsync["component_package"]["packages"]}
        self.assertEqual(set(catalog), {e["package_id"] for e in snippet})
        for entry in snippet:
            expected = catalog[entry["package_id"]]
            self.assertEqual(list(expected.keys()), list(entry.keys()))
            for key in ("role", "os", "arch", "runtime_version", "license_url", "ngc_ref", "download_url"):
                self.assertEqual(expected[key], entry[key], key)
            self.assertEqual(expected.get("sm"), entry.get("sm"))
            self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$")
            self.assertNotEqual("0" * 64, entry["sha256"])
            self.assertGreater(entry["size_bytes"], 0)
            self.assertTrue(entry["download_url"].startswith("https://"))

    def test_missing_tag_fails_before_writing_any_package(self):
        make_ngc_dir(self.ngc, skip="models_linux_sm90")
        self.assertEqual(1, _run_quiet(self.ngc, self.out))
        self.assertFalse(list(self.out.glob("*.zip*")))
        self.assertFalse((self.out / "packages.snippet.json").exists())

    def test_find_source_names_the_missing_tag(self):
        make_ngc_dir(self.ngc, skip="lib_woa")
        with self.assertRaisesRegex(pkg.PackagingError, "nvarlipsync:1.2.1.0_lib_woa"):
            pkg.find_source(self.ngc, "1.2.1.0", "lib_woa")

    def test_unrecognized_layout_fails(self):
        make_ngc_dir(self.ngc)
        bad = self.ngc / "nvarlipsync_v1.2.1.0_models_linux_sm75"
        for f in list(bad.rglob("*")):
            if f.is_file():
                f.unlink()
        (bad / "models").rmdir()
        (bad / "weird").mkdir()
        (bad / "weird" / "x.bin").write_bytes(b"x")
        (bad / "other").mkdir()
        (bad / "other" / "y.bin").write_bytes(b"y")
        self.assertEqual(1, _run_quiet(self.ngc, self.out))

    def test_archive_source_and_host_exe(self):
        make_ngc_dir(self.ngc)
        folder = self.ngc / "nvarlipsync_v1.2.1.0_lib_windows"
        for f in list(folder.rglob("*")):
            if f.is_file():
                f.unlink()
        (folder / "bin").rmdir()
        folder.rmdir()
        with zipfile.ZipFile(self.ngc / "nvarlipsync_v1.2.1.0_lib_windows.zip", "w") as zf:
            zf.writestr("wrapper/bin/nvARPose.dll", b"dll")
        host = self.tmp / "host.exe"
        host.write_bytes(b"MZ")
        self.assertEqual(0, run_main(self.ngc, self.out, "--host-exe", str(host)))
        with zipfile.ZipFile(self.out / "libs-windows-x64.zip") as zf:
            self.assertEqual(["bin/nvARPose.dll", "trackdub-maxine-lipsync-host.exe"], zf.namelist())
        with zipfile.ZipFile(self.out / "libs-linux-x64.zip") as zf:
            self.assertEqual(["bin/nvARPose.dll"], zf.namelist())


class _quiet_stderr:
    def __enter__(self):
        self._old = sys.stderr
        sys.stderr = io.StringIO()
        return self

    def __exit__(self, *exc):
        sys.stderr = self._old
        return False


def _run_quiet(ngc: Path, out: Path) -> int:
    with _quiet_stderr():
        return run_main(ngc, out)


if __name__ == "__main__":
    unittest.main()
