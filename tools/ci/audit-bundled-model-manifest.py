#!/usr/bin/env python3
"""Validate bundled-models.manifest.json for CI (model-audit workflow)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from manifest_schema_common import (
    has_commercial_use_hash_evidence,
    is_commercially_cleared_model,
    os_managed_asset_problem,
    is_worker_managed_asset,
    is_managed_asset,
    worker_managed_asset_problem,
    validate_mirror_url,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "src/Trackdub.Inference/Runtime/ModelManifest/bundled-models.manifest.json"
NOTICES_PATH = REPO_ROOT / "docs/legal/THIRD_PARTY_NOTICES.md"
SUMMARY_PATH = REPO_ROOT / "audit-summary.md"


def audit_component_package(prefix: str, component: object) -> list[str]:
    """Structural checks for a component_package block.

    Every variant-archive package must declare a 64-hex sha256, a non-negative size and an
    HTTPS URL. All-zero hashes with size 0 are allowed: they mark a package that is not yet
    published, which the runtime gates refuse to download.
    """
    if not isinstance(component, dict):
        return [f"{prefix} component_package must be an object."]
    errors = [
        f"{prefix} component_package.{field} is empty."
        for field in ("component_id", "installer")
        if not str(component.get(field, "")).strip()
    ]
    if component.get("installer") != "variant-archives":
        return errors
    packages = component.get("packages")
    if not isinstance(packages, list) or not packages:
        return errors + [f"{prefix} variant-archives component_package has no packages."]
    for index, package in enumerate(packages):
        errors.extend(audit_variant_package(f"{prefix} component_package.packages[{index}]", package))
    return errors


def is_sha256_hex(value: str) -> bool:
    return len(value) == 64 and all(ch in "0123456789abcdefABCDEF" for ch in value)


def is_non_negative_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def audit_variant_package(label: str, package: object) -> list[str]:
    if not isinstance(package, dict):
        return [f"{label} must be an object."]
    errors: list[str] = []
    if not is_sha256_hex(str(package.get("sha256", ""))):
        errors.append(f"{label} sha256 must be 64 hex characters.")
    if not is_non_negative_int(package.get("size_bytes")):
        errors.append(f"{label} size_bytes must be a non-negative integer.")
    if not str(package.get("download_url", "")).startswith("https://"):
        errors.append(f"{label} download_url must be HTTPS.")
    if package.get("distribution") not in (None, "enabled", "disabled"):
        errors.append(f"{label} distribution must be 'enabled' or 'disabled' (absent means disabled).")
    return errors


def main() -> int:
    if not MANIFEST_PATH.is_file():
        print(f"::error::Manifest not found at {MANIFEST_PATH}", file=sys.stderr)
        return 1

    with MANIFEST_PATH.open(encoding="utf-8-sig") as f:
        data = json.load(f)

    models = data.get("models", [])
    print(f"Total models in manifest: {len(models)}")

    errors: list[str] = []
    warnings: list[str] = []

    try:
        notices_content = NOTICES_PATH.read_text(encoding="utf-8")
    except FileNotFoundError:
        notices_content = ""
        warnings.append("THIRD_PARTY_NOTICES.md not found — cannot verify attribution.")

    for i, model in enumerate(models):
        mid = model.get("model_id", f"<index {i}>")
        prefix = f"[{mid}]"

        os_managed_problem = os_managed_asset_problem(model)
        if os_managed_problem:
            errors.append(f"{prefix} os_managed_asset is invalid: {os_managed_problem}.")
        worker_managed_problem = worker_managed_asset_problem(model)
        if worker_managed_problem:
            errors.append(f"{prefix} worker_managed_asset is invalid: {worker_managed_problem}.")
        valid_managed_asset = (
            (model.get("os_managed_asset") is True and os_managed_problem is None)
            or (is_worker_managed_asset(model) and worker_managed_problem is None)
        )

        component = model.get("component_package")
        if component is not None:
            # Component-package entries install through the ComponentStore and pin integrity
            # per package (or in the installer's own runtime manifest), not in a top-level sha256.
            errors.extend(audit_component_package(prefix, component))
        elif model.get("commercial_use_verified") is True and not valid_managed_asset:
            if not has_commercial_use_hash_evidence(model):
                errors.append(
                    f"{prefix} commercial_use_verified=true requires sha256 or valid download_file_hashes evidence for benchmark_entry."
                )

        if model.get("commercial_allowed") is True:
            if str(model.get("license", "")).lower() in ("unknown", ""):
                errors.append(
                    f"{prefix} commercial_allowed=true but license is '{model.get('license')}'."
                )

        if model.get("voice_cloning") is True:
            if model.get("requires_user_consent") is not True:
                errors.append(f"{prefix} voice_cloning=true but requires_user_consent is not true.")

        if not str(model.get("source_url", "")).strip():
            warnings.append(f"{prefix} source_url is empty.")

        if model.get("requires_attribution") is True:
            engine_family = model.get("engine_family", "")
            if mid not in notices_content and engine_family not in notices_content:
                warnings.append(
                    f"{prefix} requires_attribution=true but not found in THIRD_PARTY_NOTICES.md."
                )

        for field in ("model_id", "task", "license", "engine_family"):
            if not str(model.get(field, "")).strip():
                errors.append(f"{prefix} required field '{field}' is empty.")

        mirrors = model.get("download_mirrors")
        file_mirrors = model.get("download_file_mirrors")
        if mirrors or file_mirrors:
            if is_managed_asset(model):
                errors.append(
                    f"{prefix} download mirrors are not allowed for an OS- or worker-managed asset."
                )
            elif not is_commercially_cleared_model(model) or model.get("redistribution_allowed") is not True:
                errors.append(
                    f"{prefix} mirrors configured but model is not commercially cleared and redistributable."
                )
            if isinstance(mirrors, list):
                for mirror_index, mirror in enumerate(mirrors):
                    if isinstance(mirror, dict):
                        url_error = validate_mirror_url(str(mirror.get("base_url", "")))
                        if url_error:
                            errors.append(f"{prefix} download_mirrors[{mirror_index}].base_url {url_error}")
            if isinstance(file_mirrors, dict):
                for rel_path, urls in file_mirrors.items():
                    if isinstance(urls, list):
                        for url_index, url in enumerate(urls):
                            url_error = validate_mirror_url(str(url))
                            if url_error:
                                errors.append(
                                    f"{prefix} download_file_mirrors['{rel_path}'][{url_index}] {url_error}"
                                )

    print(f"\nErrors: {len(errors)}")
    for error in errors:
        print(f"  ERROR: {error}")

    print(f"\nWarnings: {len(warnings)}")
    for warning in warnings:
        print(f"  WARN: {warning}")

    with SUMMARY_PATH.open("w", encoding="utf-8") as f:
        f.write("## Model Manifest Audit\n\n")
        f.write(f"**{len(models)}** models audited.\n\n")
        if errors:
            f.write(f"### Errors ({len(errors)})\n\n")
            for error in errors:
                f.write(f"- {error}\n")
            f.write("\n")
        if warnings:
            f.write(f"### Warnings ({len(warnings)})\n\n")
            for warning in warnings:
                f.write(f"- {warning}\n")
            f.write("\n")
        if not errors and not warnings:
            f.write("All checks passed.\n")

    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
