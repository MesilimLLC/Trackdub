"""
Build the Trackdub-hosted NVIDIA Maxine AR SDK LipSync packages from NGC downloads.

Maintainer tool, stdlib only. Run from repo root:

    python scripts/build_maxine_lipsync_packages.py --ngc-dir <downloads> --output <out>

--ngc-dir holds one directory or archive per NGC download, named as the NGC CLI writes them:

    ar_sdk_core_v1.2.1.0_<windows|woa|linux>/          nvidia/maxine/ar_sdk_core:1.2.1.0_<tag>
        ARSDK_<tag>_1.2.1.0.zip | .tgz                  (Triton builds are ignored)
    <feature>_v<version>_lib_<windows|woa|linux>/       nvidia/maxine/<feature>:<version>_lib_<tag>
    <feature>_v<version>_models_<os>_sm<N>/             nvidia/maxine/<feature>:<version>_models_<os>_sm<N>

for the features nvarlipsync 1.2.1.0 and its dependencies nvarfaceboxdetection and
nvarlandmarkdetection 1.2.0.1 (nvARLipSync_dependencies.txt).

Each libs package (one per OS/CPU) is the AR SDK core plus the three features in NVIDIA's install
layout: Windows `bin/nvARPose.dll`, `features/<name>/bin/`; Linux `lib/libnvARPose.so`,
`features/<name>/lib/`, `external/*/lib/`. Windows libs packages are zips; the Linux one is a
.tar.gz so the shared-library symlinks survive. Each models package (one per OS/CPU/GPU SM) holds
the three features' models in `bin/models/` (Windows) or `lib/models/` (Linux). Extracting a libs
and a models package into one folder gives the AR SDK root Trackdub's LipSync engine expects.

For each package this writes `<id>.<ext>` (or `<id>.<ext>.part001`, ... when it exceeds
--part-size, the layout the component installer expects) and `packages.snippet.json` with the
`packages` array for the catalog entry `nvidia/maxine-arsdk-lipsync` in
bundled-models.manifest.json. SHA-256 and size describe the unsplit archive. Upload the files to
--base-url, then paste the snippet into the manifest.

Fails loudly on a missing download, an ambiguous match, an unsafe path, or a package that would not
contain the files the LipSync engine checks for.
"""

import argparse
import gzip
import hashlib
import json
import os
import shutil
import stat
import sys
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Callable, Iterable, Iterator

DEFAULT_VERSION = "1.2.1.0"
DEFAULT_CORE_VERSION = "1.2.1.0"
DEFAULT_DEPENDENCY_VERSION = "1.2.0.1"
DEFAULT_PART_SIZE = 268435456
DEFAULT_BASE_URL = "https://downloads.trackdub.com/maxine-lipsync/{version}"
NGC_TEAM = "nvidia/maxine"
LIPSYNC = "nvarlipsync"
DEPENDENCIES = ("nvarfaceboxdetection", "nvarlandmarkdetection")
MODEL_LICENSE_URL = "https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/"
SOFTWARE_LICENSE_URL = "https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-software-license-agreement/"
HOST_NAME = "trackdub-maxine-lipsync-host"
ARCHIVE_SUFFIXES = (".zip", ".tar.gz", ".tgz", ".tar")
ZIP_EPOCH = (1980, 1, 1, 0, 0, 0)

# NGC platform tag -> (os, arch)
PLATFORMS = {
    "windows": ("windows", "x64"),
    "woa": ("windows", "arm64"),
    "linux": ("linux", "x64"),
}


@dataclass(frozen=True)
class PackageSpec:
    package_id: str
    role: str  # "libs" or "models"
    platform: str  # NGC platform tag: windows, woa, linux
    sm: int | None = None
    compatible_sms: tuple[int, ...] = ()

    @property
    def os(self) -> str:
        return PLATFORMS[self.platform][0]

    @property
    def arch(self) -> str:
        return PLATFORMS[self.platform][1]

    @property
    def is_tar(self) -> bool:
        return self.role == "libs" and self.os == "linux"

    @property
    def extension(self) -> str:
        return ".tar.gz" if self.is_tar else ".zip"

    @property
    def library_folder(self) -> str:
        return "bin" if self.os == "windows" else "lib"

    @property
    def model_tag(self) -> str:
        return f"models_{self.platform}_sm{self.sm}"


def _models(platform: str, sm: int, compatible: tuple[int, ...] = ()) -> PackageSpec:
    os_name, arch = PLATFORMS[platform]
    return PackageSpec(
        f"models-{os_name}-{arch}-sm{sm}", "models", platform, sm, compatible
    )


PACKAGES = [
    PackageSpec("libs-windows-x64", "libs", "windows"),
    PackageSpec("libs-windows-arm64", "libs", "woa"),
    PackageSpec("libs-linux-x64", "libs", "linux"),
    _models("windows", 75),
    _models("windows", 86),
    _models("windows", 89),
    # NVIDIA's install_feature.ps1 installs the sm100 models for sm120 (RTX 50) GPUs.
    _models("windows", 100, (120,)),
    _models("woa", 121),
    _models("linux", 75),
    _models("linux", 80),
    _models("linux", 86),
    _models("linux", 89),
    _models("linux", 90),
    _models("linux", 100),
    _models("linux", 120),
]


class PackagingError(Exception):
    pass


@dataclass(frozen=True)
class Versions:
    lipsync: str
    core: str
    dependency: str

    def of(self, feature: str) -> str:
        return self.lipsync if feature == LIPSYNC else self.dependency


# ---------------------------------------------------------------------------------------------
# Locating NGC downloads


def strip_archive_suffix(name: str) -> str:
    for suffix in ARCHIVE_SUFFIXES:
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]
    return name


def find_source(ngc_dir: Path, repo: str, version: str, tag: str) -> Path:
    """The directory or archive downloaded for <repo>:<version>_<tag> (NGC names it <repo>_v<version>_<tag>)."""
    wanted = f"{repo}_v{version}_{tag}".lower()
    matches = [
        entry
        for entry in sorted(ngc_dir.iterdir())
        if (entry.is_dir() or entry.name.lower().endswith(ARCHIVE_SUFFIXES))
        and strip_archive_suffix(entry.name).lower() == wanted
    ]
    if not matches:
        raise PackagingError(
            f"missing NGC download for {NGC_TEAM}/{repo}:{version}_{tag} in {ngc_dir} "
            f"(expected a directory or archive named '{repo}_v{version}_{tag}')"
        )
    if len(matches) > 1:
        raise PackagingError(
            f"ambiguous NGC downloads for {repo}:{version}_{tag}: {', '.join(m.name for m in matches)}"
        )
    return matches[0]


def single_archive(
    source: Path, describe: str, accept: Callable[[str], bool] = lambda _: True
) -> Path:
    """The one archive a download directory holds (NGC writes the payload as one zip/tgz)."""
    if source.is_file():
        return source
    archives = [
        p
        for p in sorted(source.iterdir())
        if p.is_file() and p.name.lower().endswith(ARCHIVE_SUFFIXES) and accept(p.name)
    ]
    if len(archives) != 1:
        raise PackagingError(
            f"{describe}: expected exactly one archive in {source}, found {[a.name for a in archives]}"
        )
    return archives[0]


# ---------------------------------------------------------------------------------------------
# Entries: files and symlinks read from directories, zips and tars


@dataclass(frozen=True)
class Entry:
    name: str  # POSIX path inside the package
    mode: int
    size: int = 0
    open: Callable[[], object] | None = None  # file entries
    link: str | None = None  # symlink entries: target relative to the link's folder


def safe_name(name: str, origin: str) -> str:
    path = PurePosixPath(name.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise PackagingError(f"unsafe path '{name}' in {origin}")
    return path.as_posix()


def strip_wrapper(name: str, wrapper: str | None) -> str | None:
    """Drop a leading wrapper folder; None for the wrapper itself or names outside it."""
    if wrapper is None:
        return name
    prefix = wrapper.rstrip("/") + "/"
    if not name.startswith(prefix):
        return None
    return name[len(prefix) :] or None


def read_entries(source: Path, wrapper: str | None = None) -> Iterator[Entry]:
    """Files and symlinks of a directory or archive, with <wrapper>/ removed from every name."""
    origin = str(source)
    if source.is_dir():
        for path in sorted(source.rglob("*")):
            rel = strip_wrapper(path.relative_to(source).as_posix(), wrapper)
            if rel is None or (path.is_dir() and not path.is_symlink()):
                continue
            rel = safe_name(rel, origin)
            if path.is_symlink():
                yield Entry(rel, 0o777, link=os.readlink(path))
            else:
                info = path.stat()
                yield Entry(
                    rel,
                    stat.S_IMODE(info.st_mode) or 0o644,
                    info.st_size,
                    open=lambda p=path: open(p, "rb"),
                )
        return
    lower = source.name.lower()
    if lower.endswith(".zip"):
        zf = zipfile.ZipFile(source)
        for info in zf.infolist():
            rel = strip_wrapper(info.filename, wrapper)
            if rel is None or info.is_dir():
                continue
            rel = safe_name(rel, origin)
            unix_mode = info.external_attr >> 16
            if stat.S_ISLNK(unix_mode):
                yield Entry(rel, 0o777, link=zf.read(info).decode("utf-8"))
            else:
                yield Entry(
                    rel,
                    stat.S_IMODE(unix_mode) or 0o644,
                    info.file_size,
                    open=lambda i=info: zf.open(i),
                )
        return
    tf = tarfile.open(source)
    for member in tf.getmembers():
        rel = strip_wrapper(member.name.removeprefix("./"), wrapper)
        if rel is None or member.isdir():
            continue
        rel = safe_name(rel, origin)
        if member.islnk():
            raise PackagingError(
                f"hard links are not supported: '{member.name}' in {origin}"
            )
        if member.issym():
            yield Entry(rel, 0o777, link=member.linkname)
        elif member.isfile():
            yield Entry(
                rel,
                member.mode or 0o644,
                member.size,
                open=lambda m=member: tf.extractfile(m),
            )
        else:
            raise PackagingError(
                f"unsupported tar member type: '{member.name}' in {origin}"
            )


def prefixed(entries: Iterable[Entry], prefix: str) -> Iterator[Entry]:
    for entry in entries:
        yield Entry(prefix + entry.name, entry.mode, entry.size, entry.open, entry.link)


def check_links(entries: list[Entry]) -> None:
    """Every symlink must be relative and point at a file inside the package."""
    files = {e.name for e in entries if e.link is None}
    links = {e.name: e.link for e in entries if e.link is not None}
    for name, target in links.items():
        if target.startswith("/") or "\\" in target:
            raise PackagingError(
                f"symlink '{name}' -> '{target}' must be a relative POSIX path"
            )
        resolved, seen = name, set()
        while resolved in links:
            if resolved in seen:
                raise PackagingError(f"symlink loop at '{name}'")
            seen.add(resolved)
            joined = PurePosixPath(resolved).parent / links[resolved]
            parts: list[str] = []
            for part in joined.parts:
                if part == "..":
                    if not parts:
                        raise PackagingError(
                            f"symlink '{name}' -> '{target}' leaves the package"
                        )
                    parts.pop()
                elif part != ".":
                    parts.append(part)
            resolved = "/".join(parts)
        if resolved not in files:
            raise PackagingError(
                f"symlink '{name}' -> '{target}' does not point at a file in the package"
            )


# ---------------------------------------------------------------------------------------------
# Package contents


def core_entries(ngc_dir: Path, spec: PackageSpec, versions: Versions) -> list[Entry]:
    source = find_source(ngc_dir, "ar_sdk_core", versions.core, spec.platform)
    archive = single_archive(
        source,
        f"ar_sdk_core {spec.platform}",
        lambda name: name.upper().startswith("ARSDK_") and "triton" not in name.lower(),
    )
    return list(read_entries(archive, wrapper="ARSDK"))


def feature_lib_entries(
    ngc_dir: Path, spec: PackageSpec, feature: str, versions: Versions
) -> list[Entry]:
    source = find_source(ngc_dir, feature, versions.of(feature), f"lib_{spec.platform}")
    archive = single_archive(source, f"{feature} lib_{spec.platform}")
    entries = list(read_entries(archive))
    outside = sorted({e.name.split("/")[0] for e in entries} - {feature})
    if outside:
        raise PackagingError(
            f"{archive.name}: expected everything under '{feature}/', found {outside}"
        )
    return list(prefixed(entries, "features/"))


def feature_model_entries(
    ngc_dir: Path, spec: PackageSpec, feature: str, versions: Versions
) -> list[Entry]:
    source = find_source(ngc_dir, feature, versions.of(feature), spec.model_tag)
    entries = [
        e
        for e in read_entries(
            source if source.is_dir() else single_archive(source, feature)
        )
        if e.name.lower().endswith(".trtpkg")
    ]
    if not entries:
        raise PackagingError(f"{source.name}: no .trtpkg models")
    nested = [e.name for e in entries if "/" in e.name]
    if nested:
        raise PackagingError(
            f"{source.name}: expected flat model files, found {nested[:3]}"
        )
    return list(prefixed(entries, f"{spec.library_folder}/models/"))


def host_entry(spec: PackageSpec, host_exe: Path | None, host_arch: str) -> list[Entry]:
    if (
        host_exe is None
        or spec.arch != host_arch
        or (host_exe.suffix.lower() == ".exe") != (spec.os == "windows")
    ):
        return []
    name = HOST_NAME + (".exe" if spec.os == "windows" else "")
    return [Entry(name, 0o755, host_exe.stat().st_size, open=lambda: open(host_exe, "rb"))]


def required_names(spec: PackageSpec) -> list[str]:
    """Files the LipSync engine's readiness check needs from this package."""
    if spec.role == "models":
        return []
    if spec.os == "windows":
        return ["bin/nvARPose.dll", "features/nvarlipsync/bin/nvARLipSync.dll"]
    return ["lib/libnvARPose.so", "features/nvarlipsync/lib/libnvARLipSync.so"]


def package_entries(
    ngc_dir: Path,
    spec: PackageSpec,
    versions: Versions,
    host_exe: Path | None,
    host_arch: str,
) -> list[Entry]:
    features = (LIPSYNC, *DEPENDENCIES)
    if spec.role == "libs":
        entries = core_entries(ngc_dir, spec, versions)
        for feature in features:
            entries += feature_lib_entries(ngc_dir, spec, feature, versions)
        entries += host_entry(spec, host_exe, host_arch)
    else:
        entries = [
            e
            for feature in features
            for e in feature_model_entries(ngc_dir, spec, feature, versions)
        ]
        if not any(
            PurePosixPath(e.name).name.startswith("lipsync_fp16_") for e in entries
        ):
            raise PackagingError(
                f"{spec.package_id}: no lipsync_fp16_* model, which the LipSync engine requires"
            )
    names = [e.name for e in entries]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise PackagingError(f"{spec.package_id}: duplicate entries {duplicates[:5]}")
    missing = [n for n in required_names(spec) if n not in set(names)]
    if missing:
        raise PackagingError(f"{spec.package_id}: missing {missing}")
    if spec.is_tar:
        check_links(entries)
    elif any(e.link is not None for e in entries):
        raise PackagingError(f"{spec.package_id}: zip packages cannot hold symlinks")
    return sorted(entries, key=lambda e: e.name)


def check_sources(ngc_dir: Path, versions: Versions) -> None:
    """Fail on a missing download before any large archive is written."""
    for spec in PACKAGES:
        if spec.role == "libs":
            find_source(ngc_dir, "ar_sdk_core", versions.core, spec.platform)
            for feature in (LIPSYNC, *DEPENDENCIES):
                find_source(
                    ngc_dir, feature, versions.of(feature), f"lib_{spec.platform}"
                )
        else:
            for feature in (LIPSYNC, *DEPENDENCIES):
                find_source(ngc_dir, feature, versions.of(feature), spec.model_tag)


# ---------------------------------------------------------------------------------------------
# Writing


def write_zip(path: Path, entries: list[Entry]) -> None:
    """Sorted entries, fixed timestamps: reproducible output."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for entry in entries:
            info = zipfile.ZipInfo(entry.name, ZIP_EPOCH)
            info.external_attr = (stat.S_IFREG | entry.mode) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            with entry.open() as fin, zf.open(info, "w", force_zip64=True) as fout:
                shutil.copyfileobj(fin, fout, 1024 * 1024)


def write_tar_gz(path: Path, entries: list[Entry]) -> None:
    """Sorted entries, zero mtimes and owners, gzip mtime 0: reproducible output."""
    with open(path, "wb") as raw, gzip.GzipFile(
        fileobj=raw, mode="wb", compresslevel=6, mtime=0
    ) as gz, tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tf:
        for entry in entries:
            info = tarfile.TarInfo(entry.name)
            info.mtime = 0
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            if entry.link is not None:
                info.type = tarfile.SYMTYPE
                info.linkname = entry.link
                info.mode = 0o777
                tf.addfile(info)
                continue
            info.mode = entry.mode
            info.size = entry.size
            with entry.open() as fin:
                tf.addfile(info, fin)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def remove_stale_parts(archive: Path) -> None:
    """Delete <archive>.partNNN files left by an earlier run, so the output holds only this run's parts."""
    for stale in archive.parent.glob(f"{archive.name}.part*"):
        stale.unlink()


def split_file(archive: Path, part_size: int) -> int:
    """Split into <archive>.part001... when larger than part_size; return the part count."""
    remove_stale_parts(archive)
    size = archive.stat().st_size
    if size <= part_size:
        return 1
    count = 0
    with open(archive, "rb") as fin:
        while True:
            chunk = fin.read(part_size)
            if not chunk:
                break
            count += 1
            with open(
                archive.with_name(f"{archive.name}.part{count:03d}"), "wb"
            ) as fout:
                fout.write(chunk)
    archive.unlink()
    return count


def ngc_ref(spec: PackageSpec, versions: Versions) -> str:
    tag = f"lib_{spec.platform}" if spec.role == "libs" else spec.model_tag
    return f"{NGC_TEAM}/{LIPSYNC}:{versions.lipsync}_{tag}"


def build_package(
    spec: PackageSpec,
    ngc_dir: Path,
    versions: Versions,
    base_url: str,
    output: Path,
    part_size: int,
    host_exe: Path | None,
    host_arch: str,
) -> dict:
    entries = package_entries(ngc_dir, spec, versions, host_exe, host_arch)
    archive = output / f"{spec.package_id}{spec.extension}"
    remove_stale_parts(archive)
    (write_tar_gz if spec.is_tar else write_zip)(archive, entries)
    sha256 = sha256_file(archive)
    size_bytes = archive.stat().st_size
    part_count = split_file(archive, part_size)
    entry: dict = {
        "package_id": spec.package_id,
        "role": spec.role,
        "os": spec.os,
        "arch": spec.arch,
    }
    if spec.sm is not None:
        entry["sm"] = spec.sm
    if spec.compatible_sms:
        entry["compatible_sms"] = list(spec.compatible_sms)
    entry.update(
        {
            "download_url": f"{base_url.rstrip('/')}/{spec.package_id}{spec.extension}",
            "sha256": sha256,
            "size_bytes": size_bytes,
            "part_count": part_count,
            "runtime_version": versions.lipsync,
            "license_url": (
                SOFTWARE_LICENSE_URL if spec.role == "libs" else MODEL_LICENSE_URL
            ),
            "ngc_ref": ngc_ref(spec, versions),
        }
    )
    return entry


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Build Trackdub-hosted Maxine LipSync packages from NGC downloads."
    )
    parser.add_argument(
        "--ngc-dir",
        required=True,
        type=Path,
        help="Folder with the NGC downloads (one directory or archive each)",
    )
    parser.add_argument(
        "--version",
        default=DEFAULT_VERSION,
        help="nvarlipsync version (default %(default)s)",
    )
    parser.add_argument(
        "--core-version",
        default=DEFAULT_CORE_VERSION,
        help="ar_sdk_core version (default %(default)s)",
    )
    parser.add_argument(
        "--dependency-version",
        default=DEFAULT_DEPENDENCY_VERSION,
        help="nvarfaceboxdetection / nvarlandmarkdetection version (default %(default)s)",
    )
    parser.add_argument(
        "--base-url",
        help="Public folder URL the packages will be uploaded to "
        "(default https://downloads.trackdub.com/maxine-lipsync/<version>)",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Output folder for packages and packages.snippet.json",
    )
    parser.add_argument(
        "--part-size",
        type=int,
        default=DEFAULT_PART_SIZE,
        help="Split size in bytes (default %(default)s)",
    )
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        metavar="PACKAGE_ID",
        help="Build only this package (repeatable); the snippet then holds only these",
    )
    parser.add_argument(
        "--host-exe",
        type=Path,
        help="Optional Trackdub LipSync host binary to bundle at the root of the matching libs package",
    )
    parser.add_argument(
        "--host-arch",
        default="x64",
        choices=["x64", "arm64"],
        help="CPU architecture of --host-exe (default %(default)s)",
    )
    args = parser.parse_args(argv)

    if args.part_size <= 0:
        parser.error("--part-size must be positive")
    if not args.ngc_dir.is_dir():
        parser.error(f"--ngc-dir is not a directory: {args.ngc_dir}")
    if args.host_exe is not None and not args.host_exe.is_file():
        parser.error(f"--host-exe is not a file: {args.host_exe}")
    known = {spec.package_id for spec in PACKAGES}
    unknown = sorted(set(args.only) - known)
    if unknown:
        parser.error(f"unknown --only package ids: {unknown}")
    selected = [
        spec for spec in PACKAGES if not args.only or spec.package_id in args.only
    ]
    base_url = args.base_url or DEFAULT_BASE_URL.format(version=args.version)
    versions = Versions(args.version, args.core_version, args.dependency_version)

    try:
        check_sources(args.ngc_dir, versions)
        args.output.mkdir(parents=True, exist_ok=True)
        snippet = []
        for spec in selected:
            print(f"Building {spec.package_id} ...", flush=True)
            entry = build_package(
                spec,
                args.ngc_dir,
                versions,
                base_url,
                args.output,
                args.part_size,
                args.host_exe,
                args.host_arch,
            )
            print(
                f"  {entry['size_bytes']} bytes, {entry['part_count']} part(s), sha256 {entry['sha256']}",
                flush=True,
            )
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
