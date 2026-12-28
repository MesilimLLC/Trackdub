"""Shared bundled manifest validation helpers for CI scripts."""

from __future__ import annotations

from datetime import date
import re
from typing import Iterable
from urllib.parse import urlparse

SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
ALLOWED_TIERS = frozenset({"fast", "balanced", "quality", "accurate"})
ALLOWED_HASH_MODES = frozenset({"none", "required", "verify-if-sha-present"})
ALLOWED_MIRROR_PROVIDERS = frozenset({"r2", "s3", "gcs", "http"})
ALLOWED_MIRROR_LAYOUTS = frozenset({"content-addressed-sha256", "flat-sha256"})
MUTABLE_MIRROR_PATH_MARKERS = ("/latest", "latest.txt", "/resolve/main/", "/resolve/master/")
ALLOWED_VARIANT_PROVIDER_TOKENS = frozenset(
    {"cpu", "dml", "directml", "cuda", "tensorrt", "trt-rtx", "tensorrt-rtx", "migraphx", "rocm"}
)

_PROVIDER_ALIASES = {
    "directml": "dml",
    "dml": "dml",
    "tensorrt-rtx": "trt-rtx",
    "trt-rtx": "trt-rtx",
    "rocm": "migraphx",
    "migraphx": "migraphx",
}


def is_valid_sha256(value: str) -> bool:
    return bool(value and SHA256_RE.fullmatch(value))


def normalize_relative_path(path: str) -> str:
    normalized = path.replace("\\", "/").strip("/")
    parts = normalized.split("/")
    if not normalized or any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"unsafe relative path: {path}")
    return normalized


def hash_required_paths(model: dict) -> list[str]:
    paths: list[str] = []
    seen: set[str] = set()

    def add(path: str | None) -> None:
        if not path:
            return
        normalized = normalize_relative_path(path)
        if normalized not in seen:
            seen.add(normalized)
            paths.append(normalized)

    for download_file in model.get("download_files") or []:
        add(download_file)

    for variant in model.get("variants") or []:
        alias = str(variant.get("alias", ""))
        if variant.get("is_default") or alias.lower() == "default":
            add(variant.get("entry_path"))
            for download_file in variant.get("download_files") or []:
                add(download_file)

    add(model.get("benchmark_entry"))
    return paths


def resolve_url(model: dict, file_path: str) -> str | None:
    sources = model.get("download_file_sources") or {}
    if file_path in sources:
        return sources[file_path]

    revision = model.get("revision")
    source_url = str(model.get("source_url", "")).strip()
    if not revision or revision == "cache-installed" or not source_url:
        return None

    return f"{source_url.rstrip('/')}/resolve/{revision}/{file_path}"


def iter_audited_family_model_ids(family_models: dict[str, list[str]]) -> list[str]:
    ids: list[str] = []
    for family in sorted(family_models):
        ids.extend(family_models[family])
    return ids


def normalized_provider_token(token: str) -> str:
    normalized = token.strip().lower()
    return _PROVIDER_ALIASES.get(normalized, normalized)


def is_managed_asset(model: dict) -> bool:
    return model.get("os_managed_asset") is True or model.get("runtime_managed_asset") is True


NON_COMMERCIAL_LICENSES = frozenset(
    {"non-commercial", "noncommercial", "cc-by-nc-4.0", "cc-by-nc-4", "ccbync-4.0", "ccby-nc-4.0", "ccbync4", "ccbync40"}
)
MISSING_LICENSES = frozenset({"", "unknown", "none"})


def license_text(model: dict) -> str:
    value = model.get("license")
    return "" if value is None else str(value).strip()


def managed_asset_problem(model: dict) -> str | None:
    """Return why a runtime-managed asset entry violates its constraints, or None.

    OS-managed assets are validated separately by os_managed_asset_problem.
    """
    if model.get("os_managed_asset") is True:
        if model.get("runtime_managed_asset") is True:
            return "os_managed_asset and runtime_managed_asset cannot both be true"
        return None
    if model.get("runtime_managed_asset") is not True:
        return None
    forbidden = ("download_files", "download_file_sources", "download_file_hashes",
                 "download_mirrors", "download_file_mirrors", "variants", "sha256", "olive_optimizable")
    hash_mode = str((model.get("hash_verification") or {}).get("mode", "none")).lower()
    if (model.get("redistribution_allowed") is not False
            or model.get("explicit_selection_only") is not True
            or any(model.get(field) for field in forbidden)
            or hash_mode == "required"):
        return "managed assets must be explicit, non-redistributable, and omit file-backed distribution metadata"
    if model.get("commercial_use_verified") is True:
        evidence = urlparse(str(model.get("commercial_license_evidence_url", "")))
        if (model.get("commercial_allowed") is not True
                or license_text(model).lower() in NON_COMMERCIAL_LICENSES | MISSING_LICENSES
                or evidence.scheme != "https" or not evidence.hostname):
            return "verified managed assets require commercial permission, a known commercial license and HTTPS evidence"
    return None


def audited_manifest_model_ids(catalog: dict) -> list[str]:
    ids: list[str] = []
    for model in catalog.get("models", []):
        if not isinstance(model, dict):
            continue
        hash_mode = str((model.get("hash_verification") or {}).get("mode", "none")).lower()
        if model.get("commercial_use_verified") is True or hash_mode == "required":
            model_id = str(model.get("model_id", "")).strip()
            if model_id:
                ids.append(model_id)
    return ids


def commercial_verified_models(catalog: dict) -> list[dict]:
    return [model for model in catalog.get("models", []) if model.get("commercial_use_verified") is True]


_ISO_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def is_missing_license(name: str) -> bool:
    return name.lower() in MISSING_LICENSES


def _is_iso_date(value: str) -> bool:
    if _ISO_DATE_RE.fullmatch(value) is None:
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def risk_acceptance_problem(model: dict) -> str | None:
    """Return why a present risk_acceptance block is unusable, or None.

    Mirrors ModelRiskAcceptanceReader in the runtime loader so CI and the app agree on which
    accepted-risk records clear a model for mirroring.
    """
    block = model.get("risk_acceptance")
    if block is None:
        return None
    if not isinstance(block, dict):
        return "must be an object"

    decision_record, owner, date_text = (block.get(field) for field in ("decision_record", "owner", "date"))
    risks = block.get("accepted_risks")
    well_formed = (
        all(isinstance(text, str) and text.strip() for text in (decision_record, owner, date_text))
        and _is_iso_date(date_text.strip())
        and isinstance(risks, list)
        and bool(risks)
        and all(isinstance(risk, str) and risk.strip() for risk in risks)
    )
    if not well_formed:
        return (
            "requires 'decision_record', 'owner', a 'date' in yyyy-MM-dd form "
            "and a non-empty 'accepted_risks' list"
        )

    name = license_text(model)
    checks = (
        (
            name.lower() in NON_COMMERCIAL_LICENSES or is_missing_license(name),
            "the license is non-commercial, unknown or missing",
        ),
        (model.get("commercial_allowed") is not True, "'commercial_allowed' is not true"),
        (model.get("redistribution_allowed") is not True, "'redistribution_allowed' is not true"),
        (
            model.get("commercial_use_verified") is True,
            "'commercial_use_verified' is true, so the exception is not needed",
        ),
        (
            not is_valid_sha256(str(model.get("sha256") or "").strip()),
            "'sha256' does not pin the shipped artifact",
        ),
    )
    return next((message for failed, message in checks if failed), None)


def is_commercially_cleared_model(model: dict) -> bool:
    if not model.get("commercial_allowed"):
        return False
    if model.get("commercial_use_verified") is True:
        return True
    return model.get("risk_acceptance") is not None and risk_acceptance_problem(model) is None


def os_managed_asset_problem(model: dict) -> str | None:
    """Return why an OS-managed asset entry violates its constraints, or None.

    Mirrors ModelManifestLoader.ReadManifest OS-managed validation so CI and the
    runtime app agree on which entries qualify for the hash-evidence exemption.
    """
    if model.get("os_managed_asset") is not True:
        return None

    problems: list[str] = []
    if model.get("redistribution_allowed") is True:
        problems.append("'redistribution_allowed' must be false")
    if model.get("explicit_selection_only") is not True:
        problems.append("'explicit_selection_only' must be true")
    for field in (
        "download_files",
        "download_file_sources",
        "download_file_hashes",
        "download_mirrors",
        "download_file_mirrors",
        "variants",
    ):
        if model.get(field):
            problems.append(f"'{field}' must be empty for OS-managed assets")
    if model.get("olive_optimizable") is True or model.get("optimization") is not None:
        problems.append("optimization profile is not allowed for OS-managed assets")
    if str(model.get("sha256") or "").strip():
        problems.append("'sha256' must be empty for OS-managed assets")
    if model.get("commercial_use_verified") is True:
        if model.get("commercial_allowed") is not True:
            problems.append("'commercial_allowed' must be true when 'commercial_use_verified' is true")
        if is_missing_license(license_text(model)):
            problems.append("license must not be unknown/missing when 'commercial_use_verified' is true")
        evidence_url = str(model.get("commercial_license_evidence_url") or "").strip()
        parsed = urlparse(evidence_url)
        if parsed.scheme.lower() != "https" or not parsed.hostname:
            problems.append(
                "'commercial_license_evidence_url' must be a valid HTTPS URL when 'commercial_use_verified' is true"
            )
    return "; ".join(problems) if problems else None


def validate_mirror_url(url: str) -> str | None:
    """Return an error message if url is unsafe for a model mirror, else None."""
    if not isinstance(url, str) or not url.strip():
        return "mirror URL must be a non-empty string."
    parsed = urlparse(url.strip())
    if parsed.scheme.lower() != "https":
        return f"mirror URL '{url}' must use https://."
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host:
        return f"mirror URL '{url}' is missing a hostname."
    if host == "r2.dev" or host.endswith(".r2.dev"):
        return f"mirror URL '{url}' must not use a Cloudflare R2 development (*.r2.dev) URL."
    path_lower = (parsed.path or "").lower()
    for marker in MUTABLE_MIRROR_PATH_MARKERS:
        if marker in path_lower:
            return f"mirror URL '{url}' contains mutable pointer marker '{marker}'."
    return None
