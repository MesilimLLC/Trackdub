# src/Trackdub.Inference/Runtime/ModelManifest

## Purpose

Model manifests.

## What belongs here

License metadata, task metadata, hashes, variants.

Current files:

- `model-manifest.schema.json` for the manifest document contract
- `ModelManifest*` types and loaders for parsing and validation
- `ModelManifestLoader` for license/commercial policy validation at load time
- `bundled-models.manifest.json` for committed aliases and benchmark entry points for bundled models

## Component-package entries
A catalog entry with a `component_package` object installs a native runtime (not ONNX files) into the component store. It has no `download_files`, `root_path` or `benchmark_entry`, keeps `hash_verification.mode` as `none`, and carries hashes per package instead. The runtime planner and artifact contributor skip these entries. `models download <id-or-alias> --accept-license` installs one; `models download --all-missing` never does.
Fields of `component_package`:
- `component_id`: component-store folder name (`nvidia-afx-runtime`, `maxine-arsdk-lipsync`).
- `installer`: `nvidia-afx-runtime` (delegates to the AFX installer; URLs and hashes stay only in `src/Trackdub.Composition/nvidiaafx-runtime.manifest.json`, so `packages` is omitted) or `variant-archives` (inline `packages`; needs at least one `libs` and one `models` package).
- `license_setting`: name of the `StudioSettings` flag the user must accept before install (`NvidiaAfxLicenseAccepted`, `MaxineLipSyncLicenseAccepted`).
- `required_paths`: relative paths (no `..`) that must exist after extraction, or the install counts as corrupt.
- `packages[]` (`variant-archives` only): `package_id`, `role` (`libs` or `models`), `os` (`windows` or `linux`), `arch` (`x64` or `arm64`), optional `sm` (GPU compute capability, e.g. `86`; models packages match the detected SM exactly, with no older-SM fallback), `download_url` (https, no `r2.dev`), `sha256` (64 hex), `size_bytes`, `part_count` (default 1; parts are `<download_url>.partNNN`), `runtime_version`, `license_url`, optional `ngc_ref`.
Placeholder rule: an all-zero `sha256` or `size_bytes` of 0 marks a package that is not published yet. The loader accepts it, the install gate refuses it with "package not yet published". Fill in real values with `scripts/build_maxine_lipsync_packages.py`.
## What should not go here

Binary model files.

## Agent guidance

Keep changes scoped to this directory's purpose. If a task requires crossing boundaries, update the relevant architecture note or ADR first.
