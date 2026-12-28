# Backend planning contributors

`Trackdub.Inference` owns the runtime-neutral planner, engine adapters, policies and
artifact catalog. Backend assemblies depend on this project; it never references
Apple, OpenVINO, ONNX or another runtime implementation.

`IRuntimeBackendPlanContributor` is the extension point for backend-owned model
planning. `CompositeRuntimePlanner` invokes registered contributors in ascending
priority, then case-insensitive backend ID order. IDs must be unique. Returning
`null` means the contributor does not own the request; any returned plan is final,
including a blocked or download-required plan. Exceptions are not treated as a
fallback. Returned plans must match both the requested stage and contributor ID.
Unclaimed requests go to the existing manifest-based planner unchanged.

Register a contributor in the composition root alongside its existing
`IRuntimeEngineFamilyPolicyContributor`, `IRuntimeModelArtifactContributor` and
stage adapters as needed. Do not register another `IRuntimePlanner` decorator or
branch on a vendor in the shared planner. Invalidate the contributor's own cache
when requested; the composite also invalidates the manifest planner.

A backend contributor owns its model-selection checks, license/integrity gates,
readiness probe, and explicit acceleration policy. Backend identity is independent
of ONNX execution providers and accelerator verification. Do not claim automatic
selection for a new backend until routing and benchmark evidence justify it.

Apple's contributor preserves the existing explicit model selection, license gate,
worker readiness and per-locale probe cache. Native OpenVINO can be implemented as
a separate contributor and stage adapters later. This change does not add a new
runtime, model, native dependency, or automatic preference.
