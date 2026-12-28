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
- `component_id`: component-store folder name (for example `nvidia-afx-runtime`, `maxine-arsdk-lipsync`).
- `installer`: `nvidia-afx-runtime` (delegates to the AFX installer, whose URLs and hashes live in the host's `nvidiaafx-runtime.manifest.json` next to the executable, so `packages` is omitted) or `variant-archives` (inline `packages`; needs at least one `libs` and one `models` package).
- `license_setting`: name of the `StudioSettings` flag the user must accept before install (`NvidiaAfxLicenseAccepted`, `MaxineLipSyncLicenseAccepted`).
- `required_paths`: relative paths (no `..`) that must exist after extraction, or the install counts as corrupt.
- `packages[]` (`variant-archives` only): `package_id`, `role` (`libs` or `models`), `os` (`windows` or `linux`), `arch` (`x64` or `arm64`), optional `sm` (GPU compute capability, e.g. `86`; models packages match the detected SM exactly, with no older-SM fallback), `download_url` (https, no `r2.dev`), `sha256` (64 hex), `size_bytes`, `part_count` (default 1; parts are `<download_url>.partNNN`), `runtime_version`, `license_url`, optional `ngc_ref`, optional `compatible_sms` (other SMs the models package serves), optional `distribution` (`enabled` or `disabled`; absent means `disabled`).
Distribution rule: only a package with `"distribution": "enabled"` can be downloaded. Use `disabled` (or omit the field) for any package whose redistribution rights are not confirmed; the install gate refuses it with "distribution disabled: redistribution rights not confirmed".

Placeholder rule: an all-zero `sha256` or `size_bytes` of 0 marks a package that is not published yet. The loader accepts it, the install gate refuses it with "package not yet published".

Acquisition: the installer asks the registered `IComponentPackageAuthorizer` (Trackdub.Contracts) for each package's part URLs. The default, `PublicUrlComponentPackageAuthorizer`, returns `download_url` (single part) or `<download_url>.partNNN`. A host registers its own authorizer before `AddTrackdub()` to use short-lived signed URLs; size and SHA-256 always come from the catalog, never from the authorizer. Parts download into `<components>/.downloads/<component_id>/<package_id>-<sha256 prefix>/`, resume across runs with HTTP `Range`, and renew URLs on 401/403 or within 60 s of expiry.

Host-supplied entries: a host adds entries (for example vendor component packages core does not ship) as `*.manifest.json` files in a `models/manifest-fragments` directory above the bundled manifest; `BundledModelManifestRegistry.TryLoadDefault` merges them by file name order. Component-package-only fragments need no `root_path` or `benchmark_entry`.
## What should not go here

Binary model files.

## Agent guidance

Keep changes scoped to this directory's purpose. If a task requires crossing boundaries, update the relevant architecture note or ADR first.
