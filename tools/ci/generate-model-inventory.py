#!/usr/bin/env python3
"""Generate a machine-readable model distribution inventory and dry-run report.

Reads Trackdub's authoritative bundled-models.manifest.json (and optional size/fingerprint
metadata or overlay entries) and emits:
  - A JSON inventory with per-file SHA-256, content-addressed blob keys, dedup groups, and
    redistribution eligibility.
  - A Markdown dry-run report summarizing mirror candidates, exclusions, missing hashes or
    licenses, deduplication savings, and estimated storage/transfer costs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = REPO_ROOT / "src/Trackdub.Inference/Runtime/ModelManifest/bundled-models.manifest.json"

# Standard list prices (USD) used for dry-run cost planning only.
STORAGE_PRICE_PER_GB_MONTH = {
    "r2": 0.015,
    "s3_us_east_1": 0.023,
    "gcs_regional": 0.020,
}
EGRESS_PRICE_PER_GB = {
    "r2": 0.0,
    "s3_internet": 0.09,
    "gcs_internet": 0.12,
}

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from manifest_schema_common import (  # noqa: E402
    NON_COMMERCIAL_LICENSES,
    is_commercially_cleared_model,
    is_missing_license,
    is_pinned_local_or_mirror_only,
    is_valid_sha256,
    license_text,
    normalize_relative_path,
    resolve_url,
)


def blob_key_for_sha256(sha256: str) -> str:
    digest = sha256.lower()
    return f"blobs/sha256/{digest[:2]}/{digest}"


def _load_json(path: Path) -> Any:
    with path.open(encoding="utf-8-sig") as handle:
        return json.load(handle)


def load_sizes_from_fingerprints(path: Path, cache_root: Path) -> dict[str, int]:
    """Load exact byte sizes from a Trackdub file-fingerprints.json file.

    Entries are keyed by '<model_id>/<relative_path>' relative to the model cache root, the same
    shape load_sizes_from_json reads. Files outside the cache root are skipped.
    """
    data = _load_json(path)
    root_prefix = os.path.abspath(cache_root).replace("\\", "/").rstrip("/") + "/"
    sizes: dict[str, int] = {}
    for entry in data.get("Entries", []):
        raw_path = str(entry.get("Path", "")).replace("\\", "/")
        if not raw_path.lower().startswith(root_prefix.lower()):
            continue
        key = raw_path[len(root_prefix):].lower()
        size_bytes = entry.get("SizeBytes")
        if "/" in key and isinstance(size_bytes, int) and size_bytes >= 0:
            sizes[key] = size_bytes
    return sizes


def load_sizes_from_json(path: Path) -> dict[str, int]:
    """Load sizes from a flat JSON map of '<model_id>/<relative_path>' -> bytes."""
    data = _load_json(path)
    sizes: dict[str, int] = {}
    if isinstance(data, dict):
        for key, value in data.items():
            if not isinstance(value, int) or value < 0:
                continue
            normalized = str(key).replace("\\", "/").strip("/").lower()
            if "/" in normalized:
                sizes[normalized] = value
    return sizes


def collect_referenced_files(model: dict[str, Any]) -> tuple[list[str], dict[str, list[str]]]:
    """Return sorted unique relative file paths and which variants reference each file."""
    files: set[str] = set()
    variant_refs: dict[str, set[str]] = defaultdict(set)

    def record(raw_path: str | None, variant_label: str | None = None) -> None:
        if not raw_path or not str(raw_path).strip():
            return
        try:
            norm = normalize_relative_path(str(raw_path))
        except ValueError:
            norm = str(raw_path).replace("\\", "/").strip("/")
        files.add(norm)
        if variant_label:
            variant_refs[norm].add(variant_label)

    record(model.get("benchmark_entry"), "default")
    for rel_path in model.get("download_files") or []:
        record(rel_path, "base")
    for rel_path in (model.get("download_file_hashes") or {}).keys():
        record(rel_path)
    for rel_path in (model.get("download_file_sources") or {}).keys():
        record(rel_path)
    for variant in model.get("variants") or []:
        alias = str(variant.get("alias", "")).strip() or "unnamed"
        record(variant.get("entry_path"), alias)
        for rel_path in variant.get("download_files") or []:
            record(rel_path, alias)

    return sorted(files), {k: sorted(v) for k, v in variant_refs.items()}


def build_inventory(
    catalog: dict[str, Any],
    *,
    sizes: dict[str, int] | None = None,
    overlay_models: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the machine-readable inventory dict from a manifest catalog."""
    size_lookup = sizes or {}
    models_input = list(catalog.get("models", []))
    if overlay_models:
        existing_ids = {str(m.get("model_id", "")).lower() for m in models_input}
        for overlay in overlay_models:
            oid = str(overlay.get("model_id", "")).lower()
            if oid and oid not in existing_ids:
                models_input.append(overlay)
                existing_ids.add(oid)

    model_records: list[dict[str, Any]] = []
    blob_groups: dict[str, dict[str, Any]] = {}
    missing_hashes: list[dict[str, str]] = []
    missing_licenses: list[dict[str, str]] = []
    ineligible_models: list[dict[str, Any]] = []
    eligible_file_count = 0
    ineligible_file_count = 0

    for model in models_input:
        model_id = str(model.get("model_id", "")).strip()
        license_name = license_text(model)
        commercial_allowed = model.get("commercial_allowed") is True
        redistribution_allowed = model.get("redistribution_allowed") is True
        commercial_verified = model.get("commercial_use_verified") is True
        deprecated = model.get("deprecated") is True
        requires_attribution = model.get("requires_attribution") is True
        revision = str(model.get("revision", "")).strip()
        commercially_cleared = is_commercially_cleared_model(model)
        risk_accepted = commercially_cleared and not commercial_verified
        missing_license = is_missing_license(license_name)

        if missing_license:
            missing_licenses.append({"model_id": model_id, "license": license_name or "<empty>"})

        local_or_configured_mirror_only = any(is_pinned_local_or_mirror_only(model, path)
            for path in (model.get("download_file_hashes") or {}))
        model_eligible = (
            commercially_cleared
            and redistribution_allowed
            and not deprecated
            and not missing_license
            and not local_or_configured_mirror_only
            and license_name.lower() not in NON_COMMERCIAL_LICENSES
        )
        if not model_eligible:
            reasons: list[str] = []
            if not commercial_allowed:
                reasons.append("commercial_allowed=false")
            if not redistribution_allowed:
                reasons.append("redistribution_allowed=false")
            if not (commercial_verified or risk_accepted):
                reasons.append("not_verified_or_risk_accepted")
            if deprecated:
                reasons.append("deprecated=true")
            if missing_license:
                reasons.append("unknown_license")
            if license_name.lower() in NON_COMMERCIAL_LICENSES:
                reasons.append("non_commercial_license")
            if local_or_configured_mirror_only:
                reasons.append("local_or_configured_mirror_only")
            ineligible_models.append({"model_id": model_id, "reasons": reasons})

        hashes_map = {
            str(k).replace("\\", "/").strip("/"): str(v).strip().lower()
            for k, v in (model.get("download_file_hashes") or {}).items()
        }
        benchmark_entry = str(model.get("benchmark_entry") or "").replace("\\", "/").strip("/")
        top_sha = str(model.get("sha256") or "").strip().lower()

        ref_files, variant_refs = collect_referenced_files(model)
        file_entries: list[dict[str, Any]] = []

        for rel_path in ref_files:
            digest = hashes_map.get(rel_path)
            if not digest and rel_path == benchmark_entry and is_valid_sha256(top_sha):
                digest = top_sha
            if digest and not is_valid_sha256(digest):
                digest = None

            size_bytes = size_lookup.get(f"{model_id.lower()}/{rel_path.lower()}")
            upstream_url = resolve_url(model, rel_path)
            file_eligible = bool(model_eligible and digest)
            blob_key = blob_key_for_sha256(digest) if digest else None

            if not digest:
                missing_hashes.append({"model_id": model_id, "relative_path": rel_path})

            if file_eligible:
                eligible_file_count += 1
            else:
                ineligible_file_count += 1

            entry = {
                "relative_path": rel_path,
                "sha256": digest,
                "size_bytes": size_bytes,
                "revision": revision,
                "upstream_url": upstream_url,
                "blob_key": blob_key,
                "variants": variant_refs.get(rel_path, []),
                "eligible_for_public_mirror": file_eligible,
                "exclusion_reason": (
                    None
                    if file_eligible
                    else ("missing_sha256" if model_eligible else "model_not_mirror_eligible")
                ),
            }
            file_entries.append(entry)

            if file_eligible and digest and blob_key:
                group = blob_groups.setdefault(
                    digest,
                    {
                        "sha256": digest,
                        "blob_key": blob_key,
                        "size_bytes": size_bytes,
                        "references": [],
                        "licenses": set(),
                    },
                )
                if group["size_bytes"] is None and size_bytes is not None:
                    group["size_bytes"] = size_bytes
                group["references"].append(f"{model_id}/{rel_path}")
                group["licenses"].add(license_name)

        model_records.append(
            {
                "model_id": model_id,
                "task": model.get("task"),
                "engine_family": model.get("engine_family"),
                "license": license_name,
                "requires_attribution": requires_attribution,
                "commercial_allowed": commercial_allowed,
                "redistribution_allowed": redistribution_allowed,
                "commercial_use_verified": commercial_verified,
                "risk_accepted": risk_accepted,
                "deprecated": deprecated,
                "revision": revision,
                "source_url": model.get("source_url"),
                "eligible_for_public_mirror": model_eligible,
                "configured_mirrors": model.get("download_mirrors") or [],
                "files": file_entries,
            }
        )

    blobs_list = []
    total_raw_bytes = 0
    total_unique_bytes = 0
    sized_blobs = 0
    unsized_blobs = 0

    for digest in sorted(blob_groups):
        group = blob_groups[digest]
        ref_count = len(group["references"])
        size_bytes = group["size_bytes"]
        if size_bytes is not None:
            total_unique_bytes += size_bytes
            total_raw_bytes += size_bytes * ref_count
            sized_blobs += 1
        else:
            unsized_blobs += 1
        blobs_list.append(
            {
                "sha256": digest,
                "blob_key": group["blob_key"],
                "size_bytes": size_bytes,
                "reference_count": ref_count,
                "references": sorted(group["references"]),
                "licenses": sorted(group["licenses"]),
            }
        )

    duplicate_groups = [b for b in blobs_list if b["reference_count"] > 1]
    duplicate_ref_savings = sum(b["reference_count"] - 1 for b in duplicate_groups)

    canonical_json = json.dumps(
        {
            "models": model_records,
            "blobs": blobs_list,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    inventory_sha256 = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()

    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "inventory_sha256": inventory_sha256,
        "summary": {
            "total_models": len(model_records),
            "eligible_models": len(model_records) - len(ineligible_models),
            "ineligible_models": len(ineligible_models),
            "eligible_files": eligible_file_count,
            "ineligible_files": ineligible_file_count,
            "unique_eligible_blobs": len(blobs_list),
            "duplicate_blob_groups": len(duplicate_groups),
            "duplicate_file_references_saved": duplicate_ref_savings,
            "missing_hash_count": len(missing_hashes),
            "missing_license_count": len(missing_licenses),
            "sized_blobs": sized_blobs,
            "unsized_blobs": unsized_blobs,
            "known_raw_bytes": total_raw_bytes,
            "known_unique_bytes": total_unique_bytes,
            "known_dedup_savings_bytes": total_raw_bytes - total_unique_bytes,
        },
        "ineligible_models": ineligible_models,
        "missing_licenses": missing_licenses,
        "missing_hashes": missing_hashes,
        "blobs": blobs_list,
        "models": model_records,
    }


def _fmt_gib(num_bytes: int) -> str:
    return f"{num_bytes / (1024 ** 3):.2f} GiB"


def render_dry_run_report(inventory: dict[str, Any]) -> str:
    summary = inventory["summary"]
    unique_gb = summary["known_unique_bytes"] / (1024 ** 3)
    lines: list[str] = [
        "# Model Distribution Dry-Run Report",
        "",
        f"- Generated: `{inventory['generated_at']}`",
        f"- Inventory SHA-256: `{inventory['inventory_sha256']}`",
        "",
        "## Summary",
        "",
        f"- Models: **{summary['total_models']}** total "
        f"(**{summary['eligible_models']}** mirror-eligible, **{summary['ineligible_models']}** ineligible)",
        f"- File entries: **{summary['eligible_files']}** eligible, **{summary['ineligible_files']}** excluded",
        f"- Unique content-addressed blobs: **{summary['unique_eligible_blobs']}** "
        f"(**{summary['duplicate_blob_groups']}** duplicate SHA-256 groups saving "
        f"**{summary['duplicate_file_references_saved']}** redundant object uploads)",
        f"- Missing hashes: **{summary['missing_hash_count']}** referenced files excluded from mirroring",
        f"- Missing/unknown licenses: **{summary['missing_license_count']}** models",
        f"- Sized vs unsized blobs: **{summary['sized_blobs']}** sized, **{summary['unsized_blobs']}** unsized",
        "",
    ]

    if summary["known_unique_bytes"] > 0:
        lines.extend(
            [
                "## Storage & Deduplication (Known Sizes)",
                "",
                f"- Raw bytes (with duplicates): **{_fmt_gib(summary['known_raw_bytes'])}**",
                f"- Unique bytes (content-addressed): **{_fmt_gib(summary['known_unique_bytes'])}**",
                f"- Dedup savings: **{_fmt_gib(summary['known_dedup_savings_bytes'])}**",
                "",
                "## Estimated Monthly Storage & Egress (Known Unique Bytes)",
                "",
                "| Provider | Storage / mo | 100 GiB egress | 1,000 GiB egress |",
                "|---|---:|---:|---:|",
                f"| Cloudflare R2 | ${unique_gb * STORAGE_PRICE_PER_GB_MONTH['r2']:.2f} | $0.00 | $0.00 |",
                f"| AWS S3 (us-east-1) | ${unique_gb * STORAGE_PRICE_PER_GB_MONTH['s3_us_east_1']:.2f} | "
                f"${100 * EGRESS_PRICE_PER_GB['s3_internet']:.2f} | ${1000 * EGRESS_PRICE_PER_GB['s3_internet']:.2f} |",
                f"| GCS (regional) | ${unique_gb * STORAGE_PRICE_PER_GB_MONTH['gcs_regional']:.2f} | "
                f"${100 * EGRESS_PRICE_PER_GB['gcs_internet']:.2f} | ${1000 * EGRESS_PRICE_PER_GB['gcs_internet']:.2f} |",
                "",
            ]
        )

    pilot_models = [m for m in inventory["models"] if m["configured_mirrors"]]
    lines.extend(
        [
            "## Models With Configured Mirrors",
            "",
        ]
    )
    if pilot_models:
        for model in pilot_models:
            mirrors = ", ".join(f"{mr['provider']}:{mr['base_url']}" for mr in model["configured_mirrors"])
            lines.append(f"- `{model['model_id']}` ({model['license']}) -> {mirrors}")
    else:
        lines.append("- None configured yet.")
    lines.append("")

    if inventory["ineligible_models"]:
        lines.extend(["## Ineligible Models (Excluded)", ""])
        for item in inventory["ineligible_models"]:
            lines.append(f"- `{item['model_id']}`: {', '.join(item['reasons'])}")
        lines.append("")

    if inventory["missing_hashes"]:
        lines.extend(["## Files Missing SHA-256 (Excluded From Public Mirror)", ""])
        grouped: dict[str, list[str]] = defaultdict(list)
        for item in inventory["missing_hashes"]:
            grouped[item["model_id"]].append(item["relative_path"])
        for model_id in sorted(grouped):
            paths = grouped[model_id]
            preview = ", ".join(f"`{p}`" for p in paths[:5])
            suffix = f" (+{len(paths) - 5} more)" if len(paths) > 5 else ""
            lines.append(f"- `{model_id}` ({len(paths)}): {preview}{suffix}")
        lines.append("")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--sizes-json", type=Path, help="Optional JSON map of '<model_id>/<path>' -> bytes.")
    parser.add_argument("--fingerprints-json", type=Path, help="Optional Trackdub file-fingerprints.json for sizes.")
    parser.add_argument(
        "--model-cache-root",
        type=Path,
        help="Model cache directory that --fingerprints-json paths are relative to (required with --fingerprints-json).",
    )
    parser.add_argument("--include-overlay", type=Path, help="Optional JSON array of overlay model entries.")
    parser.add_argument("--output-json", type=Path, help="Write machine-readable inventory JSON to this path.")
    parser.add_argument("--dry-run-report", type=Path, help="Write Markdown dry-run report to this path.")
    args = parser.parse_args(argv)

    catalog = _load_json(args.manifest)
    sizes: dict[str, int] = {}
    if args.sizes_json:
        sizes.update(load_sizes_from_json(args.sizes_json))
    if args.fingerprints_json:
        if args.model_cache_root is None:
            parser.error("--fingerprints-json requires --model-cache-root")
        sizes.update(load_sizes_from_fingerprints(args.fingerprints_json, args.model_cache_root))

    overlay_models: list[dict[str, Any]] | None = None
    if args.include_overlay:
        overlay_data = _load_json(args.include_overlay)
        overlay_models = overlay_data.get("models", []) if isinstance(overlay_data, dict) else list(overlay_data)

    inventory = build_inventory(catalog, sizes=sizes, overlay_models=overlay_models)
    report = render_dry_run_report(inventory)

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")

    if args.dry_run_report:
        args.dry_run_report.parent.mkdir(parents=True, exist_ok=True)
        args.dry_run_report.write_text(report + "\n", encoding="utf-8")
    else:
        print(report)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
