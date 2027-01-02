# Playback native runtime layout (libmpv)

Avalonia video preview uses composited frame backends. Native libraries must be present where
[`LibMpvRuntimeLocator`](../../src/Trackdub.Media.Playback/LibMpvRuntimeLocator.cs) probes,
relative to `AppContext.BaseDirectory` (the published app folder).

**Primary strategy:** ship libmpv under `native/{rid}/` in publish output.

**Fallback (optional):** startup bootstrap may download libmpv into the user profile when bundled
copies are missing (Windows `%LocalAppData%\Trackdub\native\{rid}`, macOS
`~/Library/Application Support/Trackdub/native/{rid}`). Do **not** rely on bootstrap for portable
releases or CI artifacts.

**Resolution order:** `LibMpvRuntimeLocator` checks `native/{rid}/` next to the app (walking up from
`AppContext.BaseDirectory`) **before** user-profile bootstrap paths. A stale download under
`%LocalAppData%` must not override a good bundled DLL beside the executable.

## Fetch scripts (dev / release)

| OS | Command | Output |
|----|---------|--------|
| Windows x64 | `.\tools\dev\Fetch-WinNativeDeps.ps1 -Architecture X64` | `native/win-x64/libmpv-2.dll` |
| Windows ARM64 | `.\tools\dev\Fetch-WinNativeDeps.ps1 -Architecture Arm64` | `native/win-arm64/libmpv-2.dll` |
| macOS | `pwsh ./tools/dev/Fetch-MacNativeDeps.ps1` (on Mac) | `native/osx-x64/libmpv.2.dylib` or `native/osx-arm64/...` |

> [!WARNING]
> These fetch scripts currently require `runtime/win-native-deps.manifest.json`, which is not present in
> the repository. Both scripts will fail immediately with "Missing native deps manifest" until the manifest
> is restored or generated. Native dependencies must be obtained manually in the interim.

When the manifest is available, `tools/dev/Fetch-WinNativeDeps.ps1` and `tools/dev/Fetch-MacNativeDeps.ps1`
fetch the artifacts on demand when they are missing; no workflow in `.github/workflows/` runs them
automatically.

## Windows x64 (published app folder)

```text
{AppContext.BaseDirectory}/
  Trackdub.App.Avalonia.exe
  native/
    win-x64/
      libmpv-2.dll          # also accepts libmpv-1.dll, mpv-2.dll, mpv-1.dll
```

Flat `{base}/libmpv-2.dll` is also probed when walking parent directories.

## macOS

```text
{AppContext.BaseDirectory}/
  native/
    osx-arm64/              # or osx-x64
      libmpv.2.dylib        # also libmpv.1.dylib, libmpv.dylib
```

User-cache fallback: `~/Library/Application Support/Trackdub/native/{rid}/`.

## Linux

**libmpv (optional bundle):**

```text
native/
  linux-x64/
    libmpv.so.2             # also libmpv.so.1, libmpv.so
```

Without a bundle, install libmpv from the distribution, for example `sudo apt install libmpv2` (Debian/Ubuntu).

## Backend selection

[`AvaloniaPlaybackCapabilityProbe`](../../src/Trackdub.App.Avalonia/Playback/AvaloniaPlaybackCapabilityProbe.cs)
sets `PreferredBackend = LibMpv` when `ILibMpvRuntimeLocator.ResolveRuntimeLibraryPath()` is
non-null. It is the only Avalonia playback backend.

If libmpv is missing or fails to open, [`PlaybackService`](../../src/Trackdub.Media.Playback/PlaybackAbstractions.cs) reports
playback as unavailable.

## Verification checklist

1. **Locators** — After publish or `dotnet run`, paths resolve:
   - `ILibMpvRuntimeLocator.ResolveRuntimeLibraryPath()` → non-null when `native/{rid}/` is present.

2. **Probe** — Open a project with video; UI `PlaybackSummary` should show `Backend: LibMpv` when
   libmpv is bundled.

3. **Preview** — `IsPlaybackBackendAvailable` true; compositor delivers a frame (`HasVideoFrame` true,
   playback placeholder hidden).

On failures, check `%LOCALAPPDATA%\Trackdub\trackdub.log` (Windows) or platform log path.

## Debug logging

In **Debug** / `TRACKDUB_DEV_BUILD`, [`AvaloniaPlaybackComposition`](../../src/Trackdub.App.Avalonia/Playback/AvaloniaPlaybackComposition.cs)
logs the resolved libmpv path once at startup (when a logger is available).
