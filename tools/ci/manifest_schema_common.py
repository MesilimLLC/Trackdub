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


def _ordinal_case_insensitive_key(value: str) -> str:
    """Approximate .NET OrdinalIgnoreCase: ASCII letters fold to uppercase, everything else stays.

    Unlike str.casefold() this does not expand multi-char sequences (e.g. ß -> ss),
    matching the runtime's dictionary comparisons used for manifest paths.
    """
    return "".join(chr(ord(ch) - 32) if "a" <= ch <= "z" else ch for ch in value)


def has_commercial_use_hash_evidence(model: dict) -> bool:
    sha256 = str(model.get("sha256") or "").strip()
    if is_valid_sha256(sha256):
        return True

    benchmark = model.get("benchmark_entry")
    file_hashes = model.get("download_file_hashes")
    if not isinstance(benchmark, str) or not benchmark.strip() or not isinstance(file_hashes, dict):
        return False

    normalized_benchmark = _ordinal_case_insensitive_key(benchmark.replace("\\", "/").strip("/"))
    return any(
        isinstance(path, str)
        and _ordinal_case_insensitive_key(path.replace("\\", "/").strip("/")) == normalized_benchmark
        and is_valid_sha256(str(digest or "").strip())
        for path, digest in file_hashes.items()
    )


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
    if not revision or revision == "cache-installed" or urlparse(source_url).netloc.lower() != "huggingface.co":
        return None

    return f"{source_url.rstrip('/')}/resolve/{revision}/{file_path}"


def is_pinned_local_or_mirror_only(model: dict, file_path: str) -> bool:
    """An explicit commercial package may contain derived bytes unavailable upstream.

    Match runtime acquisition: a configured authorized digest-addressed mirror or an imported
    local package is required; an upstream GitHub provenance URL is not a downloadable graph.
    Do not infer this exception for worker-managed assets or unpinned/automatic models.
    """
    source = urlparse(str(model.get("source_url", "")))
    return (
        model.get("explicit_selection_only") is True
        and is_commercially_cleared_model(model)
        and model.get("redistribution_allowed") is True
        and not is_managed_asset(model)
        and source.scheme == "https" and bool(source.netloc) and source.netloc.lower() != "huggingface.co"
        and str((model.get("hash_verification") or {}).get("mode", "")).lower() == "required"
        and is_valid_sha256(str((model.get("download_file_hashes") or {}).get(file_path, "")))
        and file_path not in (model.get("download_file_sources") or {})
    )


def iter_audited_family_model_ids(family_models: dict[str, list[str]]) -> list[str]:
    ids: list[str] = []
    for family in sorted(family_models):
        ids.extend(family_models[family])
    return ids


def normalized_provider_token(token: str) -> str:
    normalized = token.strip().lower()
    return _PROVIDER_ALIASES.get(normalized, normalized)


def is_worker_managed_asset(model: dict) -> bool:
    """Return whether the entry is a worker-managed asset.

    Mirrors the runtime loader's precedence: the preferred `worker_managed_asset`
    key wins when present (even false), otherwise the legacy `runtime_managed_asset`
    alias is honored.
    """
    if "worker_managed_asset" in model:
        return model.get("worker_managed_asset") is True
    return model.get("runtime_managed_asset") is True


def is_managed_asset(model: dict) -> bool:
    return model.get("os_managed_asset") is True or is_worker_managed_asset(model)


NON_COMMERCIAL_LICENSES = frozenset(
    {"non-commercial", "noncommercial", "cc-by-nc-4.0", "cc-by-nc-4", "ccbync-4.0", "ccby-nc-4.0", "ccbync4", "ccbync40"}
)
MISSING_LICENSES = frozenset({"", "unknown", "none"})


def license_text(model: dict) -> str:
    value = model.get("license")
    return "" if value is None else str(value).strip()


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


def validate_mirror_url(url: str) -> str | None:
    """Return an error message if url is unsafe for a model mirror, else None."""
    if not isinstance(url, str) or not url.strip():
        return "mirror URL must be a non-empty string."
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return f"mirror URL '{url}' is malformed."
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


def os_managed_asset_problem(model: dict) -> str | None:
    """Return why an OS-managed manifest entry violates the runtime loader policy."""
    if model.get("os_managed_asset") is not True:
        return None

    if model.get("redistribution_allowed") is not False:
        # The runtime loader requires the explicit Boolean false; null and other
        # values are rejected before the entry can load.
        return "'redistribution_allowed' must be the Boolean false"
    if model.get("explicit_selection_only") is not True:
        return "explicit_selection_only must be true"
    for field, expected_type in (
        ("download_files", list),
        ("download_file_sources", dict),
        ("download_file_hashes", dict),
        ("download_mirrors", list),
        ("download_file_mirrors", dict),
        ("variants", list),
    ):
        if field in model:
            value = model[field]
            if not isinstance(value, expected_type) or value:
                return "downloads, mirrors, hashes and variants must not be declared"

    if model.get("olive_optimizable") is True or (
        "optimization" in model
        and (not isinstance(model["optimization"], dict) or "olive" in model["optimization"])
    ):
        return "optimization must not be declared"
    sha256 = model.get("sha256")
    if sha256 is not None and str(sha256).strip():
        return "sha256 must be empty"

    if model.get("commercial_use_verified") is True:
        if model.get("commercial_allowed") is not True:
            return "commercial_allowed must be true when commercial use is verified"
        if is_missing_license(license_text(model)):
            return "license must be known when commercial use is verified"
        evidence_url = model.get("commercial_license_evidence_url")
        if not isinstance(evidence_url, str) or not evidence_url.strip():
            return "commercial_license_evidence_url must be a non-empty HTTPS URL"
        try:
            parsed = urlparse(evidence_url.strip())
            valid_url = parsed.scheme.lower() == "https" and bool(parsed.hostname)
            if valid_url:
                _ = parsed.port
        except ValueError:
            valid_url = False
        if not valid_url:
            return "commercial_license_evidence_url must be a non-empty HTTPS URL"

    return None


def worker_managed_asset_problem(model: dict) -> str | None:
    """Return why a worker-managed manifest entry violates the runtime loader policy.

    Worker-managed assets are installed and verified by the owning worker (the Apple
    worker) rather than the generic downloader, so a pinned ``download_file_hashes`` set
    is allowed and is what covers the generic hash exemption. Like OS-managed assets
    they must require explicit selection and carry valid commercial evidence when used
    for commercially-verified models.
    """
    if not is_worker_managed_asset(model):
        return None

    if model.get("os_managed_asset") is True:
        return "worker_managed_asset cannot be combined with os_managed_asset"
    if model.get("explicit_selection_only") is not True:
        return "explicit_selection_only must be true"
    if model.get("commercial_allowed") is True and license_text(model).lower() in NON_COMMERCIAL_LICENSES:
        return "commercial_allowed must not be true for a non-commercial license"

    has_hash_evidence = bool(str(model.get("sha256") or "").strip()) or bool(model.get("download_file_hashes"))
    if not has_hash_evidence:
        if model.get("redistribution_allowed") is True:
            return "redistribution_allowed must be false for a hashless runtime-managed asset"
        if model.get("download_files"):
            return "download_files must be empty for a hashless runtime-managed asset"
        if model.get("download_file_sources"):
            return "download_file_sources must be empty for a hashless runtime-managed asset"
        if model.get("variants"):
            return "variants must be empty for a hashless runtime-managed asset"
        if model.get("olive_optimizable") is True or model.get("optimization") is not None:
            return "optimization must not be declared for a hashless runtime-managed asset"

    if model.get("commercial_use_verified") is True:
        if model.get("commercial_allowed") is not True:
            return "commercial_allowed must be true when commercial use is verified"
        if is_missing_license(license_text(model)):
            return "license must be known when commercial use is verified"
        evidence_url = model.get("commercial_license_evidence_url")
        if not isinstance(evidence_url, str) or not evidence_url.strip():
            return "commercial_license_evidence_url must be a non-empty HTTPS URL"
        try:
            parsed = urlparse(evidence_url.strip())
            valid_url = parsed.scheme.lower() == "https" and bool(parsed.hostname)
            if valid_url:
                _ = parsed.port
        except ValueError:
            valid_url = False
        if not valid_url:
            return "commercial_license_evidence_url must be a non-empty HTTPS URL"

    return None
