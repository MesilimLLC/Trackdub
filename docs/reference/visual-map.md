# Speaker and visual map revisions

A project can store visual evidence without installing an inference model. Inspect it locally with

```sh
trackdub project info --project ./scene.trackdub
trackdub visual-map show --project ./scene.trackdub
trackdub visual-map show --project ./scene.trackdub --json
```

Project info reports the stored revision ID when present. The show command verifies the manifest against its recorded digest and project media metadata. JSON includes the project ID, source status, whether a map exists and the saved revision when available. An empty project returns `hasMap: false`. A missing or corrupt referenced manifest reports failure. A changed or missing video can still have historical evidence. Inspect source status before using it.

## SDK workflow

Use `TrackdubSession.VisualMaps` for the project opened by the session. Use the same project and video asset IDs as the workspace. To edit an existing revision, load it by the ID returned with the project state and pass that ID back when saving. A null expected parent creates the first revision only.

```csharp
var state = await session.Workspace.Project.OpenAsync(token);
var media = state.ProjectState.MediaAsset ?? throw new InvalidOperationException();
var current = await session.VisualMaps.ReadAsync(media.ProjectId, media.Id, state.VisualMapRevisionId, token);
if (current is not null)
{
    var edited = current.Map with { Bindings = reviewedBindings };
    var saved = await session.VisualMaps.PublishAsync(edited, current.Id, token);
}
```

A concurrent edit requires reload and reconciliation. Publishing a new revision preserves previous manifests and speaker references. Historical speaker IDs may have been merged. Resolve them against current project state before proposing a new binding.

## Evidence boundaries

- All ranges are half-open in source presentation timestamps. Sample offsets round down. First frame at or after a timestamp rounds up. The decode recipe identifies any crop or display transform applied before normalizing coordinates.
- Observations describe sampled frames. A shot or binding interval provides no guarantee of continuous visibility. Neither identity nor speaking activity grants permission to synthesize speech or modify video.
- Schema migration 35 adds revision metadata and historical speaker references. Keep the project database and `artifacts/visual-map/` together when moving or backing up a project. Older builds that only support schema 34 cannot open upgraded databases.
- A dedicated SQLite write transaction checks the expected parent and active speaker ownership. A create-only file promotion precedes commit. An interruption can leave an unreferenced manifest. Only committed rows select readable revisions.
- This layer stores sparse metadata and loads one manifest on demand. Automatic tracking, dense mask storage, overlap extraction, candidate scoring, approval and repair are separate capabilities. Treat map JSON as private project data.
