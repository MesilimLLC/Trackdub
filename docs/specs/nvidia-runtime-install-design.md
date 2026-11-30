# Explicit NVIDIA runtime install command

**Status:** Approved 2026-11-29. Follow-up stacked on MesilimLLC/Trackdub#684.

## Why

`WindowsNvidiaRuntimeAcquisition` (#684) can download and install the pinned CUDA runtime, cuDNN
and classic TensorRT 10 into `%LOCALAPPDATA%\Trackdub\nvidia-runtime`, and the discovery code in
the same PR reads those folders. Nothing calls the installer, so the folders are never filled and
the new discovery paths are inert. Review (kilo-code-bot on #684) asked for a caller.

The install is several gigabytes of proprietary NVIDIA redistributables. It should run only when
someone deliberately starts it after accepting the license, the same way the TensorRT-RTX EP
plugin install works.

## Goals

- `trackdub providers nvidia-runtime install [--accept-license]` installs all three parts.
- `trackdub providers nvidia-runtime status` reports which parts are installed.

## Non-goals

- A Model Manager button (that UI is in the gated repo).
- Pinned CUDA 12 builds.
- Any install triggered at startup or by inference.

## Anti-goals

- A multi-gigabyte download nobody asked for.
- Downloading builds the installed driver cannot load.

## Approaches

| Approach | Trade-off | Outcome |
|---|---|---|
| A. Explicit install command, license saved in studio settings | Moderate code (command, flag, lock, tests); matches TensorRT-RTX | **Chosen** |
| B. Download at worker startup when libraries are missing | Starts a large download unasked; still needs prior license acceptance | Rejected |
| C. Leave the installer unwired | No code, but the review thread stays open and the folders stay empty | Rejected |

## Design

1. **License.** New `NvidiaRuntimeLicenseAccepted` flag on `StudioSettings`
   (`src/Trackdub.Contracts/IStudioSettingsService.cs`), separate from
   `NvidiaTensorRtRtxLicenseAccepted` because these are different NVIDIA terms. `--accept-license`
   saves it; without the flag the command fails before any network access and says how to accept.
   The `TRACKDUB_ACCEPT_NVIDIA_RUNTIME_LICENSE` environment variable is removed; the acquisition
   code receives the accepted state from its caller.
2. **Layering.** The CLI references only the SDK, so add an installer interface in Application with
   an implementation registered in Composition that wraps `WindowsNvidiaRuntimeAcquisition`,
   following `ITrtRtxEpBundleInstaller` / `TrtRtxEpBundleInstaller`.
3. **Concurrent installs.** A per-part lock file beside each install folder, held open with
   exclusive sharing for the install. A second process waits for it, then sees the part installed
   and skips the download. The OS releases the lock when the holder exits.
4. **CUDA version.** Before downloading, read the driver's supported CUDA version
   (`TensorRtRtxCudaVariantResolver`, `cuDriverGetVersion`). Below 13.0, refuse with a message that
   names the driver's CUDA version; the pinned builds are CUDA 13 only.
5. **Platform.** Windows only; elsewhere the command reports that it is not supported.
6. **Tests.** License gate (no request made), CUDA-version refusal (no request made), two
   concurrent installs of one part ending with one download, and CLI output that stays JSON like
   `providers trt-rtx install`.

## Left to the builder

Progress message wording, exit codes (reuse those of `providers trt-rtx install`), and the
lock-wait timeout.
