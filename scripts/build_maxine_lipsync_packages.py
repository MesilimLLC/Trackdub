"""
Build the Trackdub-hosted NVIDIA Maxine AR SDK LipSync packages from NGC downloads.

Maintainer tool, stdlib only. Run from repo root:

    python scripts/build_maxine_lipsync_packages.py --ngc-dir <downloads> --output <out>

--ngc-dir holds one directory or archive (.zip, .tar.gz, .tgz, .tar) per NGC tag, as written by
`ngc registry model download-version nvidia/maxine/nvarlipsync:<version>_<suffix>`. A source is
matched by name: the name (without extension) must equal the tag suffix (for example
`models_linux_sm86`) or end with `_<suffix>`, and must contain the version.

For each package id this writes `<id>.zip` (or `<id>.zip.part001`, `.part002`, ... when the zip
exceeds --part-size, the layout the component installer expects), lays the files out so that
extracting a libs package and a models package into one folder gives `bin/` and `bin/models/`, and
writes `packages.snippet.json` with the `packages` array for the catalog entry
(`nvidia/maxine-arsdk-lipsync` in bundled-models.manifest.json). SHA-256 and size describe the
unsplit zip. Upload the files to --base-url, then paste the snippet into the manifest.

Fails loudly on a missing tag, an ambiguous match or a layout it does not recognize.
"""
import argparse
import hashlib
import json
import shutil
import stat
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

DEFAULT_VERSION = "1.2.1.0"
DEFAULT_PART_SIZE = 268435456
DEFAULT_BASE_URL = "https://downloads.trackdub.com/maxine-lipsync/{version}"
NGC_REPO = "nvidia/maxine/nvarlipsync"
LICENSE_URL = "https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/"
HOST_NAME = "trackdub-maxine-lipsync-host"
ARCHIVE_SUFFIXES = (".zip", ".tar.gz", ".tgz", ".tar")
ZIP_EPOCH = (1980, 1, 1, 0, 0, 0)

# (package_id, role, os, arch, sm, ngc tag suffix)
PACKAGES = [
    ("libs-windows-x64", "libs", "windows", "x64", None, "lib_windows"),
    ("libs-windows-arm64", "libs", "windows", "arm64", None, "lib_woa"),
    ("libs-linux-x64", "libs", "linux", "x64", None, "lib_linux"),
    ("models-windows-x64-sm75", "models", "windows", "x64", 75, "models_windows_sm75"),
    ("models-windows-x64-sm86", "models", "windows", "x64", 86, "models_windows_sm86"),
    ("models-windows-x64-sm89", "models", "windows", "x64", 89, "models_windows_sm89"),
    ("models-windows-x64-sm100", "models", "windows", "x64", 100, "models_windows_sm100"),
    ("models-windows-arm64-sm121", "models", "windows", "arm64", 121, "models_woa_sm121"),
    ("models-linux-x64-sm75", "models", "linux", "x64", 75, "models_linux_sm75"),
    ("models-linux-x64-sm80", "models", "linux", "x64", 80, "models_linux_sm80"),
    ("models-linux-x64-sm86", "models", "linux", "x64", 86, "models_linux_sm86"),
    ("models-linux-x64-sm89", "models", "linux", "x64", 89, "models_linux_sm89"),
    ("models-linux-x64-sm90", "models", "linux", "x64", 90, "models_linux_sm90"),
    ("models-linux-x64-sm100", "models", "linux", "x64", 100, "models_linux_sm100"),
    ("models-linux-x64-sm120", "models", "linux", "x64", 120, "models_linux_sm120"),
]


class PackagingError(Exception):
    pass


def strip_archive_suffix(name: str) -> str:
    for suffix in ARCHIVE_SUFFIXES:
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]
    return name


def find_source(ngc_dir: Path, version: str, tag_suffix: str) -> Path:
    matches = []
    for entry in sorted(ngc_dir.iterdir()):
        if entry.is_file() and not entry.name.lower().endswith(ARCHIVE_SUFFIXES):
            continue
        stem = strip_archive_suffix(entry.name)
        if version in stem and (stem == tag_suffix or stem.endswith("_" + tag_suffix)):
            matches.append(entry)
    if not matches:
        raise PackagingError(
            f"missing NGC download for {NGC_REPO}:{version}_{tag_suffix} in {ngc_dir} "
            f"(expected a directory or archive named like 'nvarlipsync_v{version}_{tag_suffix}')"
        )
    if len(matches) > 1:
        names = ", ".join(m.name for m in matches)
        raise PackagingError(f"ambiguous NGC downloads for tag suffix {tag_suffix}: {names}")
    return matches[0]


def extract_archive(archive: Path, destination: Path) -> None:
    root = destination.resolve()

    def check(member_name: str) -> None:
        target = (destination / member_name).resolve()
        if root != target and root not in target.parents:
            raise PackagingError(f"unsafe path '{member_name}' in {archive}")

    name = archive.name.lower()
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            for member in zf.namelist():
                check(member)
            zf.extractall(destination)
    else:
        with tarfile.open(archive) as tf:
            for member in tf.getmembers():
                check(member.name)
                if member.issym() or member.islnk():
                    raise PackagingError(f"links are not supported: '{member.name}' in {archive}")
            tf.extractall(destination)


def descend_wrappers(root: Path) -> Path:
    """Skip single-folder wrappers (NGC writes <name>/ around the payload)."""
    known = {"bin", "models", "features"}
    while True:
        children = list(root.iterdir())
        if len(children) == 1 and children[0].is_dir() and children[0].name.lower() not in known:
            root = children[0]
        else:
            return root


def collect_files(root: Path):
    return sorted(p for p in root.rglob("*") if p.is_file())


def layout_prefix(payload: Path, role: str, source_name: str) -> str:
    """Archive prefix to apply to the payload so libs land in bin/ and models in bin/models/."""
    names = {c.name.lower(): c for c in payload.iterdir()}
    has_files = any(c.is_file() for c in payload.iterdir())
    if not names:
        raise PackagingError(f"{source_name}: empty download")
    if role == "libs":
        if "bin" in names and names["bin"].is_dir():
            return ""
        if has_files and not any(c.is_dir() for c in payload.iterdir()):
            return "bin/"
        raise PackagingError(
            f"{source_name}: unrecognized libs layout (expected bin/ or flat files, found {sorted(names)})"
        )
    if "bin" in names and names["bin"].is_dir():
        if (names["bin"] / "models").is_dir():
            return ""
        raise PackagingError(f"{source_name}: unrecognized models layout (bin/ without bin/models/)")
    if "models" in names and names["models"].is_dir():
        return "bin/"
    if has_files and not any(c.is_dir() for c in payload.iterdir()):
        return "bin/models/"
    raise PackagingError(
        f"{source_name}: unrecognized models layout (expected bin/models/, models/ or flat files, found {sorted(names)})"
    )


def build_zip(zip_path: Path, entries) -> None:
    """entries: iterable of (archive_name, source_path). Sorted, fixed timestamps: reproducible output."""
    names = set()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for arcname, src in sorted(entries, key=lambda e: e[0]):
            if arcname in names:
                raise PackagingError(f"duplicate archive entry '{arcname}'")
            names.add(arcname)
            info = zipfile.ZipInfo(arcname, ZIP_EPOCH)
            mode = stat.S_IMODE(src.stat().st_mode) or 0o644
            info.external_attr = (stat.S_IFREG | mode) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            with open(src, "rb") as fin, zf.open(info, "w") as fout:
                shutil.copyfileobj(fin, fout, 1024 * 1024)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def remove_stale_parts(zip_path: Path) -> None:
    """Delete <zip>.partNNN files left by an earlier run, so the output holds only this run's parts."""
    for stale in zip_path.parent.glob(f"{zip_path.name}.part*"):
        stale.unlink()


def split_file(zip_path: Path, part_size: int) -> int:
    """Split into <zip>.part001... when larger than part_size; return the part count."""
    remove_stale_parts(zip_path)
    size = zip_path.stat().st_size
    if size <= part_size:
        return 1
    count = 0
    with open(zip_path, "rb") as fin:
        while True:
            chunk = fin.read(part_size)
            if not chunk:
                break
            count += 1
            with open(zip_path.with_name(f"{zip_path.name}.part{count:03d}"), "wb") as fout:
                fout.write(chunk)
    zip_path.unlink()
    return count


def host_destination(os_name: str) -> str:
    return HOST_NAME + (".exe" if os_name == "windows" else "")


def build_package(spec, ngc_dir: Path, version: str, base_url: str, output: Path, part_size: int,
                  host_exe: Path | None, host_arch: str) -> dict:
    package_id, role, os_name, arch, sm, tag_suffix = spec
    source = find_source(ngc_dir, version, tag_suffix)
    with tempfile.TemporaryDirectory(prefix="maxine-pkg-") as tmp:
        if source.is_dir():
            payload_root = source
        else:
            payload_root = Path(tmp) / "x"
            payload_root.mkdir()
            extract_archive(source, payload_root)
        payload = descend_wrappers(payload_root)
        prefix = layout_prefix(payload, role, source.name)
        entries = [(prefix + p.relative_to(payload).as_posix(), p) for p in collect_files(payload)]
        if role == "libs" and host_exe is not None and arch == host_arch and (
            host_exe.suffix.lower() == ".exe") == (os_name == "windows"):
            entries.append((host_destination(os_name), host_exe))
        if not entries:
            raise PackagingError(f"{source.name}: no files to package")
        zip_path = output / f"{package_id}.zip"
        build_zip(zip_path, entries)
        sha256 = sha256_file(zip_path)
        size_bytes = zip_path.stat().st_size
        part_count = split_file(zip_path, part_size)
    entry = {
        "package_id": package_id,
        "role": role,
        "os": os_name,
        "arch": arch,
    }
    if sm is not None:
        entry["sm"] = sm
    entry.update({
        "download_url": f"{base_url.rstrip('/')}/{package_id}.zip",
        "sha256": sha256,
        "size_bytes": size_bytes,
        "part_count": part_count,
        "runtime_version": version,
        "license_url": LICENSE_URL,
        "ngc_ref": f"{NGC_REPO}:{version}_{tag_suffix}",
    })
    return entry


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build Trackdub-hosted Maxine LipSync packages from NGC downloads.")
    parser.add_argument("--ngc-dir", required=True, type=Path, help="Folder with one directory/archive per NGC tag")
    parser.add_argument("--version", default=DEFAULT_VERSION, help="NGC nvarlipsync version (default %(default)s)")
    parser.add_argument("--base-url", help="Public folder URL the packages will be uploaded to "
                                           "(default https://downloads.trackdub.com/maxine-lipsync/<version>)")
    parser.add_argument("--output", required=True, type=Path, help="Output folder for packages and packages.snippet.json")
    parser.add_argument("--part-size", type=int, default=DEFAULT_PART_SIZE, help="Split size in bytes (default %(default)s)")
    parser.add_argument("--host-exe", type=Path, help="Optional Trackdub LipSync host binary to bundle at the root of the matching libs package")
    parser.add_argument("--host-arch", default="x64", choices=["x64", "arm64"], help="CPU architecture of --host-exe (default %(default)s)")
    args = parser.parse_args(argv)

    if args.part_size <= 0:
        parser.error("--part-size must be positive")
    if not args.ngc_dir.is_dir():
        parser.error(f"--ngc-dir is not a directory: {args.ngc_dir}")
    if args.host_exe is not None and not args.host_exe.is_file():
        parser.error(f"--host-exe is not a file: {args.host_exe}")
    base_url = args.base_url or DEFAULT_BASE_URL.format(version=args.version)

    try:
        # Resolve every source first so a missing tag fails before any large zip is written.
        for spec in PACKAGES:
            find_source(args.ngc_dir, args.version, spec[5])
        args.output.mkdir(parents=True, exist_ok=True)
        snippet = []
        for spec in PACKAGES:
            print(f"Building {spec[0]} ...")
            entry = build_package(spec, args.ngc_dir, args.version, base_url, args.output,
                                  args.part_size, args.host_exe, args.host_arch)
            print(f"  {entry['size_bytes']} bytes, {entry['part_count']} part(s), sha256 {entry['sha256']}")
            snippet.append(entry)
    except PackagingError as ex:
        print(f"ERROR: {ex}", file=sys.stderr)
        return 1

    snippet_path = args.output / "packages.snippet.json"
    snippet_path.write_text(json.dumps(snippet, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {snippet_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
