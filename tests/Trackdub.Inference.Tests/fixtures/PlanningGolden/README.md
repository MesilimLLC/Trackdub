# Planning golden baseline

This directory is the immutable PR 0 characterization baseline for the Phase 2 backend extraction.
Do not regenerate it in a refactor PR. `RuntimePlanGoldenMasterTests` recomputes deterministic
observations in memory and verifies every file against `SHA256SUMS.txt`; it never writes here.

## Files

- `runtime-plan-cases.json`: frozen logical inputs. Cache roots and model files are relative;
  no workstation path or random temporary directory is stored.
- `runtime-plans.json`: path-free projections of planner status, model/provider/variant selection,
  fallback codes, warning codes, device category, and any sanitized error. Raw fallback and warning
  detail strings are intentionally omitted because they can contain machine-specific paths.
- `translation-routes.json`: deterministic direct/pivot/unavailable route observations and target
  options from the public translation router.
- `text-refinement.json`: default, alias, Gemini-prefix, unknown-alias, and empty-adapter behavior
  from the current routed refinement engine.
- `smoke-verdict-keys.json`: stable smoke-verdict identity examples.
- `worker-handshake.json`: protocol v5 hello framing and build-stamp evidence. The build stamp is
  historical base evidence and is hash-checked, not semantically regenerated after a rebuild.
- `public-api.txt`: exported Domain/Contracts API listing used as historical evidence.
- `baseline-metadata.json`: exact base/branch/SDK/OS identity, PR #887 head and merge identities,
  and hashes of every tracked `packages.lock.json`.
- `full-pre-refactor-test-report.txt`: normalized pristine solution test report. UMA admission,
  Whisper runtime policy, forced-alignment, and other platform-specific tests remain in this report
  and in their existing test classes; they are not represented as planner golden observations.
- `SHA256SUMS.txt`: lowercase SHA-256 for every other non-ignored file in this directory.
  `.DS_Store`, `Thumbs.db`, `desktop.ini`, editor lock files, and backup files ending in `~` are ignored.

## Manual regeneration (PR 0 only)

Run from the repository root after a clean pristine restore/build/test. Normal regeneration requires
an existing `--cases` file; a missing file is an error. `--create-cases` is the explicit exception for
intentionally creating a new case matrix, and it refuses to overwrite an existing cases path.

Generate into an empty scratch directory first. `--output` names the `runtime-plans.json` file, and
its parent is the artifact directory. The generator overwrites that output and the sibling
`translation-routes.json`, `text-refinement.json`, `smoke-verdict-keys.json`, `worker-handshake.json`,
`public-api.txt`, and `baseline-metadata.json` files, plus `full-pre-refactor-test-report.txt` when
`--test-report` is supplied. It then rewrites `SHA256SUMS.txt`; it does not delete unrelated files.
When `--create-cases` is used, the new cases file is written as well. Existing files are overwritten
without a prompt, so do not point `--output` at the frozen directory for a routine regeneration.

Windows example (the cases file is read from the checkout, while all generated evidence goes to
scratch):

```bash
dotnet run --project tools/Trackdub.PlanningGolden/Trackdub.PlanningGolden.csproj --configuration Release -- \
  --repo-root 'D:\work\Trackdub' \
  --cases 'D:\work\Trackdub\tests\Trackdub.Inference.Tests\fixtures\PlanningGolden\runtime-plan-cases.json' \
  --output 'D:\Temp\trackdub-golden-scratch\runtime-plans.json' \
  --test-report 'D:\Temp\trackdub-pr0-pristine.log' \
  --test-report-root 'D:\Temp\trackdub-pr0-pristine-checkout'
```

To create a new case matrix intentionally, use a new `--cases` path and add `--create-cases`.
`--test-report-root` is the checkout that produced the pristine report. Pass Windows paths in either
slash form when applicable; both it and `--repo-root` are normalized to `<repo>` in the frozen report.
The tool is deliberately not included in `Trackdub.slnx`, `Trackdub.Inference.slnx`, CI, or any
production project.

Review the scratch output with `git diff --no-index` or copy only the intended artifacts into the
checkout and review `git diff`. Do not copy scratch `baseline-metadata.json` or
`worker-handshake.json` merely because they were regenerated: their base commit and build stamp are
historical provenance. After any intentional frozen-file change, update `SHA256SUMS.txt` and run the
verification below. An intentional behavior change requires a separately reviewed baseline-update PR.

## Verification

```bash
dotnet test tests/Trackdub.Inference.Tests/Trackdub.Inference.Tests.csproj \
  --filter-class '*RuntimePlanGoldenMasterTests*' -- --parallel none
```

The generator is a separate executable. It is not an xUnit test and is not compiled into the normal
test assembly.
