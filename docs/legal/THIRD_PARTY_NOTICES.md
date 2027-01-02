# Third-Party Notices

Track all third-party dependencies here.

This includes:

- NuGet packages
- native binaries
- FFmpeg builds
- ONNX Runtime / Windows ML dependencies
- model weights
- ONNX exports
- tokenizer files
- TTS voices
- sample media
- icons and branding assets

Do not add a dependency or model unless its license is recorded.

## Video Cleanup workflow adaptation (agent documentation)

- name: Video Cleanup by Mehdi Ksibi (`Mehdi-Ks/video-cleanup`), adapted as `trackdub-media-cleanup`
- version / revision: supplied package `Video Cleanup-1.0.1-v1`; no upstream commit or independently verified release is claimed
- source URL: <https://github.com/Mehdi-Ks/video-cleanup>
- license: MIT; Copyright (c) 2026 Mehdi Ksibi
- commercial use allowed? yes, under the retained MIT terms
- redistribution allowed? yes, with the upstream copyright and permission notice retained
- attribution required? yes; complete notice retained in [.claude/skills/trackdub-media-cleanup/LICENSE](../../.claude/skills/trackdub-media-cleanup/LICENSE)
- notes: Agent workflow documentation adapted from the supplied `SKILL.md` and README, not an Anthropic-authored release or endorsement. Trackdub-specific readiness, artifact, routing, consent, and verification rules replace the standalone Python recipe. No upstream processing scripts or additional runtime/model dependency is introduced by this adaptation. See [adaptation record](../../.claude/skills/trackdub-media-cleanup/ATTRIBUTION.md) and [operational entry point](../operations/media-cleanup.md). The adaptation is MIT; unrelated Trackdub code retains its existing license.

Each entry should include:

- name
- version / revision
- source URL
- license
- commercial use allowed?
- redistribution allowed?
- attribution required?
- notes

## FFmpeg / ffprobe binaries

- name: FFmpeg / ffprobe Windows x64 binaries (GyanD `codexffmpeg`, `essentials_build`)
- version / revision: FFmpeg 8.1.2, asset `ffmpeg-8.1.2-essentials_build.zip`
- source URL: <https://github.com/GyanD/codexffmpeg/releases>
- license: GNU General Public License, version 3 (GPLv3) — confirmed directly against the shipped `LICENSE` file and `ffmpeg -version`'s own `--enable-gpl --enable-version3` build configuration, not assumed from the filename
- commercial use allowed? yes
- redistribution allowed? yes, provided the corresponding-source obligation is met when the binary is conveyed — see notes; Trackdub itself does not convey this binary
- attribution required? yes
- notes: Used only for the automatic FFmpeg bootstrap path (`FfmpegAutoDownloader`). The downloader fetches this at runtime on the end user's own machine; Trackdub does not bundle, ship, or otherwise convey the binary itself, so the GPLv3 source-conveyance obligation stays with GyanD as the actual distributor, not with Trackdub. Pinned to the exact asset URL and a locally-computed SHA-256 (GyanD does not publish its own checksums); the downloader rejects any download whose bytes don't hash to that recorded value, so a changed asset is a hard failure rather than a silent swap. GyanD (gyan.dev) publishes versioned releases (this entry targets `8.1.2` specifically) rather than a rolling/"latest" tag — an observation about how GyanD structures releases, not a guarantee that the asset at this URL can never change; the pinned-hash check is what actually enforces that, not the URL's versioned appearance. Chosen specifically because this build variant includes `libx264` (verified: extracted the binary, ran `-encoders`), which the software H.264 encoder fallback in `Trackdub.Media` depends on.

- name: FFmpeg / ffprobe Windows arm64, Linux x64, and Linux arm64 binaries (BtbN FFmpeg-Builds, `gpl-shared`)
- version / revision: BtbN's literal `latest` tag (their continuously-republished current-pointer release, distinct from their dated `autobuild-*` tags), assets `ffmpeg-master-latest-winarm64-gpl-shared.zip`, `ffmpeg-master-latest-linux64-gpl-shared.tar.xz`, `ffmpeg-master-latest-linuxarm64-gpl-shared.tar.xz`
- source URL: <https://github.com/BtbN/FFmpeg-Builds/releases>
- license: GPLv3 for the selected `gpl-shared` build variant (BtbN does not publish a `-buildconf` per asset ahead of download the way this notice would ideally cite; treat as GPLv3 pending a build-time `-buildconf` capture, consistent with the Windows x64 entry above)
- commercial use allowed? yes
- redistribution allowed? yes, same corresponding-source reasoning as the Windows x64 entry — Trackdub does not convey this binary, it is fetched by the end user's own machine
- attribution required? yes
- notes: GyanD (used for Windows x64 above) does not publish arm64 or Linux builds, so these three RIDs use BtbN's `gpl-shared` variant of the rolling `latest` tag instead. Because `latest` is a moving target, there is no fixed asset to publish a hash for ahead of time (`Sha256` is `null` on these three packages — see the doc comment on `FfmpegDownloadPackage`), so `FfmpegAutoDownloader` falls back to trust-on-first-use: it persists the first successful download's hash and compares against it on any later re-download, which doesn't authenticate that first download but does catch the rolling release silently changing underneath an already-trusted install. This is weaker than the Windows x64 entry's real pinned-hash verification, accepted specifically because BtbN's dated tags were found to be unreliably retained (see issue #23) and GyanD does not cover these platforms.

## Lucene.NET analyzer package family

- name: Lucene.NET analyzer package family (`Lucene.Net.Analysis.Common`, `Lucene.Net.Analysis.Kuromoji`, `Lucene.Net.Analysis.SmartCn`, plus transitive Lucene.NET packages)
- version / revision: 4.8.0-beta00017
- source URL: <https://www.nuget.org/packages/Lucene.Net.Analysis.Common/4.8.0-beta00017>
- license: Apache-2.0
- commercial use allowed? yes
- redistribution allowed? yes, provided Apache-2.0 license notice is retained
- attribution required? yes
- notes: Managed NuGet analyzers used for project glossary matching in Arabic, Japanese, and Chinese. Lockfiles pin the Lucene.NET/ICU4N transitive closure used by this beta package family, and composition tests instantiate/tokenize through the registered analyzers as a runtime-load smoke test. Korean glossary matching remains on Trackdub's managed fallback scanner; no native dictionaries, Java runtime, Python runtime, or sidecar tokenizer is added in this slice.

## LibVLCSharp (.NET bindings for LibVLC)

- name: LibVLCSharp
- version / revision: centrally pinned in Directory.Packages.props
- source URL: <https://www.nuget.org/packages/LibVLCSharp>
- license: LGPL-2.1-or-later
- commercial use allowed? yes
- redistribution allowed? yes, provided LGPL-2.1 obligations are met (dynamic linking, no source modifications)
- attribution required? yes
- notes: .NET bindings for the LibVLC media framework. Trackdub links to LibVLC dynamically (LGPL compliance). No modifications are made to the LibVLC or LibVLCSharp source. Used in `Trackdub.Media.Playback` as one of two composited playback backends (libmpv is the primary compositor; LibVLC is the fallback). Bundling the native LibVLC runtime and any Avalonia-specific video-rendering control is a packaging concern of the consuming desktop product, not the public core, and is documented in that product's own third-party notices.

## LibVLC on Linux (system-installed)

- name: LibVLC (system package)
- version / revision: system-provided (distro package manager)
- source URL: <https://www.videolan.org/vlc/>
- license: LGPL-2.1-or-later
- commercial use allowed? yes
- redistribution allowed? n/a — not bundled; users install via their system package manager
- attribution required? yes (license notice in documentation)
- notes: On Linux, no NuGet runtime package is available. `Trackdub.Media.Playback`'s `LibVlcRuntimeLocator` falls back to the system-installed `libvlc.so`. End users must install VLC (e.g., `sudo apt install vlc` or equivalent) for the LibVLC playback backend to function.

## Trackdub.OnnxRuntime.Dnnl.Native (generated package)

- name: ONNX Runtime with oneDNN/DNNL execution provider
- version / revision: matches the managed `Microsoft.ML.OnnxRuntime` package version used by Trackdub; package skeleton currently targets 1.24.4
- source URL: <https://github.com/microsoft/onnxruntime>
- license: MIT for ONNX Runtime; oneDNN dependency is Apache-2.0
- commercial use allowed? yes
- redistribution allowed? yes, provided upstream license notices are retained
- attribution required? yes
- notes: Trackdub-owned native runtime flavor for manifest token `onnxruntime-dnnl`. Binaries are built by `tools/onnxruntime-dnnl/Build-OnnxRuntimeDnnlNativePackage.ps1` and packaged under `src/Trackdub.OnnxRuntime.Dnnl.Native/runtimes/<rid>/native/`; no placeholder binaries are checked in.

## Windows ML .NET APIs

- name: Microsoft.Windows.AI.MachineLearning (Windows ML APIs)
- version / revision: centrally pinned in Directory.Packages.props
- source URL: <https://www.nuget.org/packages/Microsoft.Windows.AI.MachineLearning>
- license: see NuGet license information (Windows ML license; separate from ONNX Runtime MIT license)
- commercial use allowed? yes, subject to Windows ML license terms
- redistribution allowed? yes, via NuGet / Windows App SDK runtime; Trackdub does not redistribute Windows ML binaries outside normal NuGet/runtime channels
- attribution required? yes (link to NuGet page and Windows ML docs in this notice and/or app documentation)
- notes: Provides the Windows ML managed API surface (`ExecutionProviderCatalog`, session creation, etc.) used by Trackdub’s inference layer on Windows 11.

## WindowsAppSDK.ML (Windows ML integration with Windows App SDK)

- name: Microsoft.WindowsAppSDK.ML
- version / revision: centrally pinned in Directory.Packages.props
- source URL: <https://www.nuget.org/packages/Microsoft.WindowsAppSDK.ML>
- license: see NuGet license information (Windows App SDK ML extension)
- commercial use allowed? yes, subject to Windows App SDK license terms
- redistribution allowed? yes, via Windows App SDK runtime; Trackdub does not redistribute the runtime outside normal Windows App SDK servicing
- attribution required? yes (link to NuGet page and Windows App SDK ML docs in this notice and/or app documentation)
- notes: Provides Windows App SDK integration and servicing for Windows ML execution providers on Windows 11 24H2+ devices. Trackdub uses it for catalog-delivered EPs (AMDGPU, MIGraphX, NvTensorRtRtx, OpenVINO, QNN, VitisAI). Windows ML 2.5.96 and later acquire catalog EPs through the Microsoft Store (earlier releases used Windows Update).

## ONNX Runtime and DirectML (included in Windows ML)

- name: onnxruntime.dll (ONNX Runtime engine) and DirectML.dll (included GPU execution provider)
- version / revision: version bundled with Microsoft.Windows.AI.MachineLearning / Microsoft.WindowsAppSDK.ML 2.x at time of writing
- source URL: <https://onnxruntime.ai/> and <https://learn.microsoft.com/windows/ai/new-windows-ml/distributing-your-app#whats-in-windows-ml>
- license: ONNX Runtime is MIT-licensed; DirectML.dll is a Windows component covered by Windows licensing terms
- commercial use allowed? yes, subject to ONNX Runtime MIT license and Windows licensing terms
- redistribution allowed? yes, when using the recommended framework-dependent deployment; Trackdub does not bundle these binaries directly and relies on the Windows ML / Windows App SDK runtime
- attribution required? yes (link to ONNX Runtime site and Windows ML distribution docs in this notice and/or app documentation)
- notes: Windows ML is composed of `Microsoft.Windows.AI.MachineLearning.dll`, `onnxruntime.dll`, and `DirectML.dll` (~41 MB total). Trackdub uses the ONNX Runtime instance embedded in Windows ML; DirectML.dll serves as the included legacy GPU EP.

## AMDGPU (AMD Windows ML execution provider — promoted Windows AMD route)

- name: AMDGPUExecutionProvider (AMD GPU execution provider via Windows ML catalog)
- version / revision: catalog-delivered; requires Windows ML 2.5.96 or later and Adrenalin Edition 24.12.1 or later
- source URL: https://learn.microsoft.com/windows/ai/new-windows-ml/supported-execution-providers
- license: AMD third-party license terms as listed in Microsoft Learn's Windows ML third-party notices (see https://learn.microsoft.com/windows/ai/new-windows-ml/third-party-notices)
- commercial use allowed? subject to AMD's license terms; confirm against the third-party notices page before shipping
- redistribution allowed? yes, via Windows ML catalog; Trackdub does not bundle AMDGPU binaries directly and relies on Microsoft Store acquisition for Windows ML 2.5.96+
- attribution required? yes (link to Microsoft Learn Windows ML third-party notices in this notice and/or app documentation)
- notes: AMDGPU is the promoted forward AMD route on Windows 11 24H2+ (build 26100+). Trackdub keeps a dedicated `AmdGpuLicenseAccepted` acknowledgement separate from `AmdRyzenAiLicenseAccepted`; no download/install occurs without explicit consent. Hardware validation on Radeon hardware is pending until evidence is recorded. Not in GenAI provider lists.

## MIGraphX (AMD Windows ML execution provider — deprecated, explicit legacy on Windows)

- name: MIGraphXExecutionProvider (AMD GPU execution provider via Windows ML catalog)
- version / revision: catalog-delivered; deprecated in Windows ML 2.x; planned for retirement with a new Windows ML major release
- source URL: <https://onnxruntime.ai/docs/execution-providers/MIGraphX-ExecutionProvider.html>
- license: AMD Ryzen AI Licensing Information (see <https://ryzenai.docs.amd.com/en/latest/licenses.html>)
- commercial use allowed? yes, subject to AMD Ryzen AI license terms
- redistribution allowed? yes, via Windows ML catalog; Trackdub does not bundle MIGraphX binaries directly and relies on Microsoft Store acquisition for Windows ML 2.5.96+ (Windows Update for earlier releases)
- attribution required? yes (link to AMD MIGraphX / Ryzen AI docs and license in this notice and/or app documentation)
- notes: MIGraphX EP accelerates inference on supported AMD GPUs. It is delivered as a Windows ML catalog EP on Windows 11 24H2+ systems and is marked as “not supported for GenAI scenarios today” in Microsoft’s documentation. On Windows it is an explicit legacy pin only (not an automatic AMD route); on Linux it remains the AMD route through LinML. Trackdub exposes a Model Manager “Install provider” flow that presents the AMD Ryzen AI license link before installation.

## NvTensorRTRTXExecutionProvider (NVIDIA TensorRT RTX EP ABI plugin)

- name: NvTensorRTRTXExecutionProvider (NVIDIA TensorRT RTX execution provider via ONNX Runtime EP ABI plugin bundle)
- version / revision: Windows bundle `0.5.1` (TensorRT-RTX `1.8.1`); Linux uses `0.5.1` / TensorRT-RTX `1.8.1` through LinML.Catalog 0.7.5; CUDA `cu13`, per `runtime/trt-rtx-ep.manifest.json`
- source URL: <https://onnxruntime.ai/docs/execution-providers/TensorRTRTX-ExecutionProvider.html> (upstream EP docs); Windows bundle archive from <https://github.com/NVIDIA/TensorRT-RTX-EP-ABI/releases/tag/v0.5.1> (Linux through LinML.Catalog)
- license: NVIDIA SOFTWARE LICENSE AGREEMENT (TensorRT-RTX) and NVIDIA CUDA EULA (see <https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/reference/sla.html> and <https://docs.nvidia.com/cuda/eula/index.html>)
- commercial use allowed? yes, subject to NVIDIA TensorRT-RTX and CUDA license terms
- redistribution allowed? yes, via Trackdub’s manifest-driven download/install of the EP ABI plugin bundle into the user data directory; not via Windows ML catalog
- attribution required? yes (link to NVIDIA TensorRT-RTX docs and license pages in this notice and/or app documentation)
- notes: Trackdub registers `onnxruntime_providers_nv_tensorrt_rtx` / `libonnxruntime_providers_nv_tensorrt_rtx.so` from the installed bundle directory. Model Manager requires `NvidiaTensorRtRtxLicenseAccepted` before download/install. Requires NVIDIA GeForce RTX 30xx or newer with a supported driver/CUDA stack per NVIDIA documentation.

## NVIDIA Maxine: Audio Effects (AFX) Studio Voice and AR SDK LipSync

Trackdub core ships no NVIDIA binaries, package URLs, SHA-256 pins, NGC references or packaging scripts. It contains only runtime-neutral component-package contracts (catalog types, resolver, distribution gates, installer, acquisition contract) and engine adapters that load an NVIDIA SDK already installed on the machine (by the user, or by the Trackdub desktop app). The NVIDIA catalog fragment, the AFX package manifest, the packaging script and the enforceable per-artifact license records (`docs/licensing/nvidia/records.json`) live in Trackdub-gated, and acquisition goes through the Trackdub activation service. Every NVIDIA package is published with `"distribution": "disabled"`, which the core gates refuse, until each record that package contains is `confirmed` with evidence.

The terms below are recorded **per artifact**, not per archive: one archive holds several artifacts under different terms, and the most restrictive term of any artifact in an archive governs that archive.

### Governing documents

These are the documents shipped inside the NGC packages and the AFX 3.0.0 archives (file name as shipped, version):

| Short name | Document | Version | URL |
|---|---|---|---|
| SLA | NVIDIA Software License Agreement (`NVIDIA-Software-License-Agreement-2025.05.05.pdf`) | 2025-05-05 | <https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-software-license-agreement/> |
| PST | Product-Specific Terms for NVIDIA AI Products (`product-specific-terms-for-nvidia-ai-products-2025.05.05.pdf`) | 2025-05-05 | <https://www.nvidia.com/en-us/agreements/enterprise-software/product-specific-terms-for-ai-products/> |
| OML | NVIDIA Open Model License Agreement (`NVIDIA-Open-Model-License-Agreements-24-10-2025.pdf`; ships only in the `nvarlipsync` lib packages) | 2025-10-24 | <https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/> |
| CML | NVIDIA Models Community License Agreement (`NVIDIA-Models-Community-License-2025-04-15.pdf`; ships in the `nvarfaceboxdetection` and `nvarlandmarkdetection` lib packages and in the AFX Studio Voice archives) | 2025-04-15 | as shipped in the package `license/` folder |
| EA | NVIDIA Software and Model Evaluation License Agreement (Early Access effects) | as shipped with the effect | as shipped |
| Apache-2.0 | OpenSSL 3 (`libcrypto-3-x64.dll`) | OpenSSL 3.x | <https://www.apache.org/licenses/LICENSE-2.0> |

Permitted use under each:

- **SLA + PST.** Use of the software, and sublicensing or distribution only as part of a Customer Product that adds value to it (PST §1.1.3, SLA §17.12), for a Compatible Application (PST §1.2.1). The grant is subject to an Order Form and the license parameters of an Enterprise Product part number, with fees paid (PST §2). NFR, trial and developer-program licenses may not distribute or deploy in production (SLA §1.2.1, PST §1.2.6 to §1.2.8). Obligations: end users are bound by terms at least as protective (SLA §1.3.3); use reports on NVIDIA's monthly request (PST §1.7.2); no reverse engineering (§8.4); no bypassing technical limits (§8.7); no publishing benchmarks (§8.9); no critical applications (§8.13); indemnity (§8.15); use on NVIDIA platforms only (§8.16; earlier Trackdub text cited §8.15 for this, which is the indemnity section); no emotion recognition (§8.17).
- **OML.** Perpetual, worldwide, royalty-free rights to use and distribute the Model (§2.2). Distribution must include a copy of the agreement and a Notice text file containing "Licensed by NVIDIA Corporation under the NVIDIA Open Model License" (§3.1).
- **CML.** Distribution with a copy of the agreement, except that production use requires an NVIDIA Inference Microservice (NIM) runtime unless (i) NVIDIA designates the model for RTX / GeForce RTX GPUs and it runs on a PC or workstation that is not a multi-user kiosk or server, or (ii) the model is listed on <https://docs.nvidia.com/models-ACE.pdf> and runs locally on an end-user device integrated with an application (§1.2). That list URL returned 404 on 2026-12-27, and no shipped package states a designation for these models.
- **EA.** Internal testing and evaluation only; no production use and no shipping to end users without NVIDIA's written grant.
- **Apache-2.0 (OpenSSL 3).** Redistribution with the license text and notices. The `ThirdPartyLicenses.txt` NVIDIA ships lists OpenSSL 1.1.1, but the bundled DLL is OpenSSL 3; the correct Apache-2.0 notice must ship with any package that contains it.
- **NVIDIA-bundled CUDA and TensorRT libraries** (`cudart`, `cublas`, `cublasLt`, `cufft`, `curand`, `nvrtc`, `npp*`, `nvinfer_10`, `nvinfer_plugin_10`, `nvonnxparser_10`, in `bin/` of the AR SDK core and `bin/external/{cuda,nvtrt}` of the AFX archives). No CUDA EULA or TensorRT license ships in the packages, so their redistribution rests only on the SLA/PST grant for the SDK they ship in (SLA §6, separate components).

### Per-artifact records

Status values: `confirmed` (redistribution rights proven with recorded evidence), `unconfirmed` (terms allow it only with evidence Trackdub has not recorded yet), `blocked` (the terms do not allow Trackdub's use as is), `restricted-allowlist` (evaluation asset; never offered to customers). Customer acquisition is disabled, in the activation service and in the desktop client, for every artifact that is not `confirmed`.

| Record id | Contents | Governing terms | Permitted usage | Redistribution status |
|---|---|---|---|---|
| `nvidia-ar-sdk-core-1.2.1.0` | AR SDK core (`nvARPose`, `NVCVImage` and core libraries), Windows x64, Windows on Arm and Linux x64 | SLA 2025-05-05 + PST 2025-05-05 | Customer Product distribution under an NVIDIA AI Enterprise order | `unconfirmed`: needs the order / part-number evidence |
| `nvidia-arsdk-3p-runtime-1.2.1.0` | CUDA, cuBLAS, cuFFT, cuRAND, NPP, NVRTC, TensorRT 10, OpenSSL 3, Eigen and other bundled third-party libraries in the AR SDK core | SLA/PST separate components; OpenSSL 3 under Apache-2.0 | As for the SDK they ship in; Apache-2.0 notice for OpenSSL 3 | `unconfirmed`: no CUDA EULA or TensorRT license shipped; OpenSSL notice must be corrected |
| `nvidia-nvarlipsync-lib-1.2.1.0` | `nvARLipSync` feature libraries | SLA + PST | As for the AR SDK core | `unconfirmed` |
| `nvidia-nvarlipsync-models-1.2.1.0` | LipSync `.trtpkg` engines per GPU compute capability | OML 2025-10-24 (with SLA for the software that loads them) | Distribution with the agreement and the OML Notice file | `unconfirmed`: the model grant is open; pending the same SLA evidence as the libraries it needs |
| `nvidia-nvarfaceboxdetection-lib-1.2.0.1`, `nvidia-nvarlandmarkdetection-lib-1.2.0.1` | Face box and landmark detection feature libraries (LipSync dependencies) | SLA + PST | As for the AR SDK core | `unconfirmed` |
| `nvidia-nvarfaceboxdetection-models-1.2.0.1`, `nvidia-nvarlandmarkdetection-models-1.2.0.1` | Face box and landmark detection `.trtpkg` models | CML 2025-04-15 §1.2 | Production use only through NIM, or with an NVIDIA RTX / ACE designation | `blocked`: no designation evidence |
| `nvidia-afx-core-3.0.0` | AFX SDK core (`NVAudioEffects.dll`), Studio Voice feature library, and the CUDA/TensorRT libraries in `bin/external` | SLA + PST | As for the AR SDK core | `unconfirmed` |
| `nvidia-afx-studio-voice-hq-models-3.0.0` | `studio_voice_high_quality_16k.trtpkg` and `_48k.trtpkg` per GPU architecture | CML 2025-04-15 §1.2 (not OML) | Production use only through NIM, or with an NVIDIA RTX / ACE designation | `blocked`: no designation evidence |
| `nvidia-afx-speaker-focus-ea` | Speaker Focus Early Access effect | EA | Internal evaluation only | `restricted-allowlist`: never customer-enabled |

Package-level consequences: each LipSync libs package (AR SDK core + three feature libraries) contains only `unconfirmed` artifacts; each LipSync models package combines the LipSync (OML), face box and landmark (CML) models, so it is `blocked` while the CML records are; each AFX Studio Voice archive combines `nvidia-afx-core-3.0.0` with the CML Studio Voice models, so it is `blocked`.

### Correction of earlier statements

Earlier versions of this document said the Trackdub-hosted Studio Voice High Quality runtime and its models were under the NVIDIA Open Model License, and that LipSync packages were redistributable from `downloads.trackdub.com`. Both statements were wrong. The AFX 3.0.0 archives contain the AFX SDK core and feature libraries (SLA + PST), NVIDIA-bundled CUDA, TensorRT and OpenSSL libraries, and Studio Voice models under the NVIDIA Models Community License, which ships in the archive's own `license/` folder. Public delivery of those archives from `downloads.trackdub.com` has been restricted (the objects are retained, not deleted), and any past redistribution should be reviewed against CML §1.2. LipSync packages were never published.

### Runtime use in core

- Optional and off by default. Installing or enabling an NVIDIA component requires accepting NVIDIA's terms (`NvidiaAfxLicenseAccepted`, `MaxineLipSyncLicenseAccepted`). Installed runtimes run offline from local files, and existing installs in the component store (`nvidia-afx-runtime`, `maxine-arsdk-lipsync`) keep working.
- A locally installed SDK can be used through `NvidiaAfxRuntimeDirectory` / `TRACKDUB_NVIDIA_AFX_RUNTIME_ROOT` and the LipSync settings; that SDK stays under the user's own agreement with NVIDIA.
- Early Access effects (Speaker Focus) run only for development through `TRACKDUB_AFX_ALLOW_EARLY_ACCESS=1` and are never production features. NVIDIA's 3.0.0 documentation marks Acoustic Echo Cancellation and Voice Font as deprecated.
- Attribution: NVIDIA's branding guidelines apply when Maxine is integrated (<https://www.nvidia.com/maxine-sdk-guidelines>).

## OpenVINO (Intel Windows ML execution provider)

- name: OpenVINOExecutionProvider (Intel OpenVINO execution provider via Windows ML catalog)
- version / revision: catalog-delivered; current MSIX `1.8.69.0` (OpenVINO 2026.0) on Windows ML 1.8.x / 2.x at time of writing
- source URL: <https://onnxruntime.ai/docs/execution-providers/OpenVINO-ExecutionProvider.html>
- license: Intel OBL Distribution Commercial Use License Agreement v2025.02.12 (see <https://cdrdv2.intel.com/v1/dl/getContent/849090?explicitVersion=true>)
- commercial use allowed? yes, subject to Intel OBL license terms
- redistribution allowed? yes, via Windows ML catalog; Trackdub does not bundle OpenVINO binaries directly and relies on Windows Update for deployment
- attribution required? yes (link to Intel OpenVINO documentation and license in app documentation and this notice)
- notes: OpenVINO EP is installed and updated by Windows ML’s `ExecutionProviderCatalog` on compatible Intel hardware (Tiger Lake/11th Gen+ CPU, Alder Lake/12th Gen+ GPU, Arrow Lake/15th Gen+ NPU). Trackdub surfaces an explicit “Install provider” action and shows the Intel OBL license link before calling `EnsureReadyAsync` for this EP.

## QNN (Qualcomm Windows ML execution provider)

- name: QNNExecutionProvider (Qualcomm QNN execution provider via Windows ML catalog)
- version / revision: catalog-delivered; current MSIX `2.2420.43.0` (QAIRT 2.42) on Windows ML 2.x at time of writing
- source URL: <https://onnxruntime.ai/docs/execution-providers/QNN-ExecutionProvider.html>
- license: Qualcomm QNN license (contained in the Qualcomm® Neural Processing SDK ZIP as `LICENSE.pdf`)
- commercial use allowed? yes, subject to Qualcomm QNN license terms
- redistribution allowed? yes, via Windows ML catalog; Trackdub does not bundle QNN binaries directly and relies on Windows Update for deployment
- attribution required? yes (link to Qualcomm QNN documentation and SDK in app documentation and this notice)
- notes: QNN EP targets Snapdragon X Elite / X Plus devices with a Hexagon NPU and minimum driver version 30.0.140.0+. Trackdub surfaces an explicit “Install provider” action and requires the user to acknowledge the QNN license (by linking to the Qualcomm Neural Processing SDK download page and its LICENSE.pdf) before calling `EnsureReadyAsync` for this EP.

## VitisAI (AMD Windows ML execution provider)

- name: VitisAIExecutionProvider (AMD Ryzen AI / XDNA NPU execution provider via Windows ML catalog)
- version / revision: catalog-delivered; current MSIX `1.8.59.0` on Windows ML 1.8.x / 2.x at time of writing
- source URL: <https://onnxruntime.ai/docs/execution-providers/Vitis-AI-ExecutionProvider.html>
- license: AMD Ryzen AI Licensing Information (see <https://ryzenai.docs.amd.com/en/latest/licenses.html>)
- commercial use allowed? yes, subject to AMD Ryzen AI license terms
- redistribution allowed? yes, via Windows ML catalog; Trackdub does not bundle VitisAI binaries directly and relies on Windows Update for deployment
- attribution required? yes (link to AMD Ryzen AI documentation and license in this notice and/or app documentation)
- notes: VitisAI EP accelerates inference on AMD Ryzen AI (XDNA) NPUs. It is supported only within a bounded driver range (Adrenalin Edition 25.6.3–25.9.1, NPU driver 32.00.0203.280–32.00.0203.297). Trackdub treats VitisAI under the same AMD Ryzen AI licensing umbrella as MIGraphX and requires a one-time AMD Ryzen AI license acknowledgment in the Model Manager before installation.

## audio.cpp (user-installed native library)

- name: audio.cpp C API library (`audiocpp.dll`, `libaudiocpp.so`), Vulkan build
- version / revision: v0.9.9 (`488cdc6f`), C API 0.7; 0.6 or a later 0.x is accepted
- source URL: <https://github.com/0xShug0/audio.cpp>
- license: Apache-2.0; Copyright 2026 ShugoAI LLC
- commercial use allowed? yes
- redistribution allowed? yes, with the license and notices retained; Trackdub does not bundle or download it
- attribution required? yes
- notes: Runs SAM-Audio separation on Vulkan GPUs. The archive statically or dynamically includes ggml and other components under their own licenses; review those before Trackdub ships or downloads the archive itself.

## whisper.cpp (user-installed native library)

- name: whisper.cpp C API library (`whisper.dll`, `libwhisper.so`), Vulkan build
- version / revision: v1.9.6 (`96ec4d9823e9d0211944172da35f9f29134af990`); exactly `1.9.6` is accepted
- source URL: https://github.com/ggml-org/whisper.cpp
- license: MIT; Copyright (c) 2023-2026 The ggml authors
- commercial use allowed? yes
- redistribution allowed? yes, with the copyright and permission notice retained; Trackdub does not bundle or download it
- attribution required? yes
- notes: Runs the explicit-only Whisper ASR lane on Vulkan GPUs. A usable install must keep `whisper` together with the `ggml`, `ggml-base`, `ggml-cpu`, and `ggml-vulkan` companion libraries from the same build. ggml and other build components retain their own notices; review the complete build output before Trackdub ever ships or downloads it.

## Bundled inference models (SAM-Audio)

### tonythethompson/sam-audio-small-tv-onnx

- name: SAM-Audio Small TV, FP32 ONNX export
- version / revision: export `a59ae1adc45df4d93d4ad38c7706574702897e3e` from Meta checkpoint `afc58d67609fee0086b9c032d91b7db8ebec1aa7`
- source URLs: [pinned export](https://huggingface.co/tonythethompson/sam-audio-small-tv-onnx/tree/a59ae1adc45df4d93d4ad38c7706574702897e3e), [Meta checkpoint](https://huggingface.co/facebook/sam-audio-small-tv), [Meta PE-Core](https://github.com/facebookresearch/perception_models/tree/main/apps/pe)
- license: Meta SAM License for SAM-Audio, Apache-2.0 for the T5 text encoder and PE-Core vision encoder. The export supplies the SAM and Apache-2.0 license texts as `LICENSE` and `LICENSE-T5`.
- attribution required? yes
- notes: The export preserves the upstream text and masked-video conditioning. Trackdub checks each downloaded file against its pinned hash.

### audio-cpp/SAM-Audio-GGUF (SAM-Audio separation on Vulkan)

- name: SAM-Audio small, Q8_0 GGUF conversion by the audio.cpp project
- version / revision: `d429aa7d3a8a5a41ad05d83a57177a98e596ee7f`, file `sam-audio-small-q8_0.gguf`
- source URL: <https://huggingface.co/audio-cpp/SAM-Audio-GGUF> (original model: <https://github.com/facebookresearch/sam-audio>)
- license: SAM License (Meta) for the SAM-Audio weights; Apache-2.0 for the T5 text encoder in the same file. Both texts are downloaded with the model (`LICENSE`, `LICENSE-T5`)
- commercial use allowed? yes, under the SAM License and its use restrictions
- redistribution allowed? yes, with a copy of the SAM License
- attribution required? yes
- notes: Trackdub downloads this unmodified conversion and both license files from [the Trackdub mirror](https://huggingface.co/tonythethompson/sam-audio-small-vulkan), pinned at `267b568befc062809f55de46b41a713afefc3083`, and verifies them against the upstream hashes.

### SAM-Audio Base and Large GGUF variants (Vulkan)

- model IDs: `sam-audio-base-q8_0-gguf`, `sam-audio-base-bf16-gguf`, `sam-audio-base-f32-gguf`, `sam-audio-large-q8_0-gguf`, `sam-audio-large-bf16-gguf`, `sam-audio-large-f32-gguf`
- source: <https://huggingface.co/audio-cpp/SAM-Audio-GGUF> revision `d429aa7d3a8a5a41ad05d83a57177a98e596ee7f`
- license: same SAM License and Apache-2.0 notices as the Small conversion above; both license files are included with each exact pinned model and hash-verified.
- no separate TV capability or automatic promotion is asserted.

## Bundled inference models (ggml-whisper, run by whisper.cpp)

### ggerganov/whisper.cpp-small (Whisper ASR on Vulkan)

- name: OpenAI Whisper Small ggml conversion, file `ggml-small.bin`
- version / revision: Hugging Face revision `5359861c739e955e79d9a303bcbc70fb988958b1`
- source URL: https://huggingface.co/ggerganov/whisper.cpp (upstream model project: https://github.com/openai/whisper)
- license: MIT. The conversion repository card declares `license: mit`; upstream Whisper is MIT, Copyright (c) 2022 OpenAI.
- commercial use allowed? yes
- redistribution allowed? yes, with the MIT copyright and permission notices retained
- attribution required? yes
- notes: Trackdub downloads the unmodified 487,601,967-byte file directly from the pinned upstream revision and verifies SHA-256 `1be3a9b2063867b937e64e2ec7483364a79917e157fa98c5d94b5c1fffea987b`. This is a ggml-whisper `.bin` file, not a GGUF file. The lane is explicit-only.

## Bundled inference models (ONNX)

### Qwen3 8B and 14B CUDA INT4 translation

- model ID: `Qwen/Qwen3-8B`
- source: <https://huggingface.co/onnx-community/Qwen3-8B-ONNX>, revision `eab7c5b1ac4637f6745e5e1d21ffa0bec4228186`
- license: Apache-2.0; the pinned LICENSE accompanies the model.
- CUDA INT4 export only, selected by exact model alias. No FP16 or runtime qualification is implied.


Entries mirror `src/Trackdub.Inference/Runtime/ModelManifest/bundled-models.manifest.json`. Each `model_id` below is listed when `requires_attribution=true`.

- The `Qwen/Qwen3-14B` CUDA INT4 export is sourced from <https://huggingface.co/onnx-community/Qwen3-14B-ONNX> revision `8a58d280ce227fe9bcbcff80704f957dd6cb70f0`, with the same Apache-2.0 license file pinned and all nine artifacts SHA-256 verified.

### cgus/diar_streaming_sortformer_4spk-v2.1-onnx (sortformer diarization)

- name: NVIDIA Streaming Sortformer diarization ONNX export (`cgus/diar_streaming_sortformer_4spk-v2.1-onnx`)
- version / revision: `2be05a08b477e8a526fd26963802845069c02c7c` (Trackdub download pin)
- source URL: <https://huggingface.co/tonythethompson/diar-streaming-sortformer-4spk-v2.1-onnx>
- license: NVIDIA Open Model License
- commercial use allowed? yes (per manifest `commercial_allowed` and `commercial_use_verified`)
- redistribution allowed? yes (per manifest)
- attribution required? yes
- notes: Speaker diarization (`engine_family`: `sortformer`). Upstream NVIDIA Sortformer weights; ONNX packaging on Hugging Face.

### tonythethompson/nemotron-3.5-asr-streaming-0.6b-onnx (Nemotron 3.5 ASR)

- name: NVIDIA Nemotron 3.5 ASR Streaming Multilingual 0.6B ONNX bundle (`tonythethompson/nemotron-3.5-asr-streaming-0.6b-onnx`)
- version / revision: `eab33589dd7f7dbc8483c46f23520081f3817110` (Trackdub download pin)
- source URL: <https://huggingface.co/tonythethompson/nemotron-3.5-asr-streaming-0.6b-onnx>
- upstream model URL: <https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b>
- ONNX artifact source used for this packaging pass: <https://huggingface.co/altunenes/parakeet-rs/tree/main/nemotron-3.5-asr-streaming-0.6b-onnx>
- license: OpenMDW-1.1
- commercial use allowed? yes (per manifest `commercial_allowed` and `commercial_use_verified`)
- redistribution allowed? yes (per manifest)
- attribution required? yes
- notes: Multilingual ASR (`engine_family`: `nemotron-asr`). The bundle includes `encoder.onnx`, `encoder.onnx.data`, `decoder_joint.onnx`, `tokenizer.model`, `config.json`, `LICENSE.OpenMDW-1.1`, `NOTICE.md`, and the opt-in `windows-rtx` DIN Deploy FP16 variant (`windows-rtx/preprocessor.onnx`, `windows-rtx/encoder_step.onnx`, `windows-rtx/predict_step.onnx`, `windows-rtx/metadata.json`, `windows-rtx/decoder_init_hidden.f32`, `windows-rtx/decoder_init_cell.f32`, `windows-rtx/tokenizer.model`, `windows-rtx/vocab.txt`). NVIDIA lists the training-data stack as NVIDIA Riva multilingual ASR training data, NVIDIA Granary, Multilingual LibriSpeech, Mozilla Common Voice, FLEURS, VoxPopuli, and Europarl-ASR. Relevant upstream dataset license notices include Granary under CC-BY-3.0 with some listed source components under CC-BY-4.0, Multilingual LibriSpeech under CC-BY-4.0, Common Voice under CC0, FLEURS under CC-BY-4.0, VoxPopuli under CC0 with European Parliament raw-data notice, and Europarl-ASR under CC-BY-4.0. The ONNX runtime wrapper/export reference used during implementation is from `parakeet-rs`, licensed MIT OR Apache-2.0.

### tonythethompson/nemotron-3-diarization-onnx (Nemotron 3 Diarization)

- name: NVIDIA Nemotron 3 Diarization 8-Speaker ONNX bundle (`tonythethompson/nemotron-3-diarization-onnx`)
- version / revision: `5307809a3cb8762bc6c2379c21fce4a732dba144` (Trackdub download pin)
- source URL: <https://huggingface.co/tonythethompson/nemotron-3-diarization-onnx>
- license: OpenMDW-1.1
- commercial use allowed? yes (per manifest `commercial_allowed` and `commercial_use_verified`)
- redistribution allowed? yes (per manifest)
- attribution required? yes
- notes: Speaker diarization (`engine_family`: `nemotron-diarization`, explicit selection only). The bundle includes `diarization.onnx`, `diarization.onnx.data`, `metadata.json`, `windows-rtx/diarization.onnx`, `windows-rtx/diarization.onnx.data`, `windows-rtx/metadata.json`, `README.md`, `NOTICE.md`, and `LICENSE.OpenMDW-1.1`.

### tonythethompson/parakeet-tdt-0.6b-v3-onnx (Parakeet TDT 0.6B v3)

- name: NVIDIA Parakeet TDT 0.6B v3 ONNX bundle (`tonythethompson/parakeet-tdt-0.6b-v3-onnx`)
- version / revision: `107353b64181b47e250dfa846cf3de6a0b084c73` (Trackdub download pin)
- source URL: <https://huggingface.co/tonythethompson/parakeet-tdt-0.6b-v3-onnx>
- upstream model URL: <https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3>
- ONNX artifact source used for this packaging pass: <https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx> (revision `8f23f0c03c8761650bdb5b40aaf3e40d2c15f1ce`, redistributed unmodified) The mixed FP16 CUDA-only variant (`parakeet-tdt-0.6b-v3-mixed-fp16`) pins upstream revision `14bad591109f9512ad41f964d38c55b3c5d4a67e` with the same attribution.
- license: CC-BY-4.0
- commercial use allowed? yes (per manifest `commercial_allowed` and `commercial_use_verified`)
- redistribution allowed? yes (per manifest)
- attribution required? yes
- notes: European-language ASR (`engine_family`: `parakeet-tdt`, 25 languages). The bundle includes `nemo128.onnx`, `encoder-model.onnx`, `encoder-model.onnx.data`, `decoder_joint-model.onnx`, `vocab.txt`, `config.json`, `LICENSE.CC-BY-4.0`, and `NOTICE.md`. NVIDIA trained the model primarily on the NVIDIA Granary multilingual corpus. The export was produced with NVIDIA NeMo for `onnx-asr` (<https://github.com/istupakov/onnx-asr>), licensed MIT; the TDT greedy decoding reference used during implementation is from `parakeet-rs`, licensed MIT OR Apache-2.0.

### csukuangfj/sherpa-onnx-spleeter-2stems (Spleeter separation)

- name: Sherpa-ONNX Spleeter 2-stem separation (`csukuangfj/sherpa-onnx-spleeter-2stems`)
- version / revision: `3e5a4dd68259675ab0ddc38269fdae1d0c41f20c` (Trackdub manifest pin)
- source URL: <https://huggingface.co/csukuangfj/sherpa-onnx-spleeter-2stems>
- file hashes (sha256): `vocals.onnx` `932fff35af1ded8eedc501031bfd6dc12cb0024a3dfa8e2c4537fd0aee9eb149`; `accompaniment.onnx` `79ee6096c9fdac9f6df781fea97035f0ffda48f73441d053b131cf220d8a7d73`
- license: MIT (upstream Deezer Spleeter model; the HF repository itself ships no license file or model card)
- upstream notices preserved:
  - Spleeter: MIT License, Copyright (c) 2019-present, Deezer SA. <https://github.com/deezer/spleeter/blob/master/LICENSE>
  - sherpa-onnx (ONNX export and `scripts/spleeter` reference implementation): Apache License 2.0, Copyright Xiaomi Corp. <https://github.com/k2-fsa/sherpa-onnx/blob/master/LICENSE>
- commercial use allowed? yes
- redistribution allowed? yes (ONNX conversion is a modification; retain both notices)
- attribution required? yes
- notes: Optional vocals/accompaniment separation (`engine_family`: `spleeter`). Revision `3e5a4dd` replaced the previously shipped `main` snapshot (`7001ba3`); the weight bytes differ.

### tonythethompson/sepformer-whamr16k-onnx (SepFormer + overlap speech detection)

- name: SepFormer WHAMR! separation + pyannote OSD ONNX bundle (`tonythethompson/sepformer-whamr16k-onnx`)
- version / revision: `58bdc0d470478f6ad6da352c5852df3f146fb431` (Trackdub download pin)
- source URL: <https://huggingface.co/tonythethompson/sepformer-whamr16k-onnx>
- license: composite — `sepformer.onnx` derived from SpeechBrain (Apache-2.0); `osd.onnx` derived from pyannote (MIT)
- commercial use allowed? yes (per manifest `commercial_allowed` and `commercial_use_verified`)
- redistribution allowed? yes (per manifest)
- attribution required? yes
- notes: Speech-speech separation (`engine_family`: `sepformer`). Trackdub ships two ONNX files from one Hugging Face repo: (1) `sepformer.onnx` — exported from <https://huggingface.co/speechbrain/sepformer-whamr16k> (Apache-2.0; WHAMR! training set). (2) `osd.onnx` — overlap-speech detector exported from <https://huggingface.co/pyannote/segmentation-3.0> (MIT; HF gated for weight download only; end users receive the pre-exported ONNX, not pyannote weights). Runtime uses OSD to find overlap regions, then runs SepFormer on overlapping chunks only. SHA-256 pins: `sepformer.onnx` = `d1e5ed49b7cc09e2c5946ce710fec33692b13a69c9c40441b0b14120cb649553`; `osd.onnx` = `52e073b4b6ae20b55c7cfd59c73be3388e62115c49c27d3e2257c1c0601f7143`. Export script: `scripts/export-sepformer-onnx.py`. Cite SpeechBrain, SepFormer (Subakan et al., ICASSP 2021), and pyannote segmentation (Plaquet & Bredin, INTERSPEECH 2023) where attribution is shown.

### tonythethompson/deepfilternet3-onnx (DeepFilterNet3 speech enhancement)

- name: DeepFilterNet3 ONNX (`tonythethompson/deepfilternet3-onnx`)
- version / revision: `dcbbe520263d1061693c4c4a56a6d6a917f30b25`
- source URL: <https://huggingface.co/tonythethompson/deepfilternet3-onnx>
- license: MIT
- commercial use allowed? yes (per manifest `commercial_use_verified`)
- redistribution allowed? yes
- attribution required? yes
- notes: Experimental lane speech enhancement (`engine_family`: `deepfilternet3`).

### onnx-community/Kokoro-82M-v1.0-ONNX (Kokoro TTS)

- name: Kokoro 82M v1.0 ONNX (`onnx-community/Kokoro-82M-v1.0-ONNX`)
- version / revision: `1939ad2a8e416c0acfeecc08a694d14ef25f2231`
- source URL: <https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX>
- license: Apache-2.0
- commercial use allowed? yes
- redistribution allowed? yes
- attribution required? yes
- notes: English TTS with bundled voice `.bin` files (`engine_family`: `kokoro`). Starter-pack variant ONNX files (`onnx/model_q8f16.onnx`, `onnx/model_fp16.onnx`) may download from Trackdub mirrors under the same Apache-2.0 terms; see **Trackdub premade HF variant mirrors** below.

### Chatterbox TTS (engine_family: chatterbox)

- name: Chatterbox / Chatterbox Turbo / Chatterbox Multilingual ONNX TTS
- version / revision: see per-model pins in bundled manifest
- source URL: <https://huggingface.co/ResembleAI/chatterbox-turbo-ONNX>, <https://huggingface.co/onnx-community/chatterbox-ONNX>, <https://huggingface.co/onnx-community/chatterbox-multilingual-ONNX>
- license: MIT
- commercial use allowed? yes (per manifest `commercial_use_verified` where flipped; see `docs/internal/model-audits/chatterbox.md`)
- redistribution allowed? yes
- attribution required? yes
- notes: Bundled `model_id` values: `ResembleAI/chatterbox-turbo-ONNX`, `onnx-community/chatterbox-ONNX`, `onnx-community/chatterbox-multilingual-ONNX`. Voice-cloning capable; `requires_user_consent: true` unchanged by verification (ADR-0006).

### CosyVoice 300M ONNX TTS (engine_family: cosyvoice)

- name: CosyVoice 300M ONNX voice-cloning bundle
- version / revision: see `tonythethompson/CosyVoice-300M-ONNX` pin in bundled manifest (`1dc153e98d3ef267fc2d71dac0feab9ee35bdb03` at integration)
- source URL: <https://huggingface.co/tonythethompson/CosyVoice-300M-ONNX> (derived from <https://huggingface.co/FunAudioLLM/CosyVoice-300M>)
- license: Apache-2.0 (upstream FunAudioLLM CosyVoice-300M; conversion disclaimer on ONNX repo)
- commercial use allowed? yes (`commercial_use_verified: true` after CPU FP32 + int8 integration smokes; see `docs/internal/model-audits/cosyvoice-300m-onnx.md`)
- redistribution allowed? yes (subject to Apache-2.0 upstream terms)
- attribution required? yes
- notes: Multilingual zero-shot voice cloning (`voice_cloning: true`, `requires_user_consent: true`). Premade ModelOpt `int8`/`int4` variants on HF; local Olive optimization not enabled in v1.

### ByteDance/LatentSync-1.6 ONNX (engine_family: latentsync-diffusion)

- name: LatentSync 1.6 ONNX lip synthesis bundle (`ByteDance/LatentSync-1.6` / alias `latentsync`)
- version / revision: `8e1dd855e910df770732bb1be7d77666dd28ee45` (Trackdub ONNX mirror pin)
- source URL: <https://huggingface.co/ByteDance/LatentSync-1.6> (weights); ONNX mirror <https://huggingface.co/tonythethompson/latentsync-1.6-onnx>
- license: openrail++ (upstream ByteDance weights; behavioral restrictions apply)
- commercial use allowed? yes, pending integration smoke (`commercial_allowed: true`; `commercial_use_verified: false` until real-model smoke passes — see `docs/internal/model-audits/latentsync-1-6-approved.md`)
- redistribution allowed? yes (per manifest)
- attribution required? yes
- notes: M23 original-footage lip repair (`task`: `lip-synthesis`). ONNX bundle includes `unet.onnx`, `vae_encoder.onnx`, `vae_decoder.onnx`, and `whisper_encoder.onnx` with per-file sha256 pins in bundled manifest. Quality gating uses the MediaPipe face detector and face landmark models listed below. MuseTalk remains experimental and is not the shipping lane. Cite ByteDance LatentSync where attribution is shown.

### MediaPipe BlazeFace full-range ONNX (engine_family: mediapipe-blazeface)

- name: MediaPipe BlazeFace full-range face detector (`MediaPipe/blaze-face-full-range`)
- version / revision: `da0ee1af007f12b788310d4ea8df2cf00f04fe44`
- source URL: <https://huggingface.co/spacedrive/spacedrive-models> (ONNX conversion by the Spacedrive project); <https://huggingface.co/litert-community/MediaPipe-FaceDetector-BlazeFace-Full-Range> (original weights by Google)
- license: Apache-2.0 (Google's BlazeFace full-range model card)
- commercial use allowed? yes
- redistribution allowed? yes, with the license text and notices
- attribution required? yes
- notes: Finds the speaker's face for lip-synthesis quality gating. Google's TFLite weights were converted to ONNX; Trackdub does not modify them further.

### MediaPipe Face Landmarker ONNX (engine_family: mediapipe-face-landmarks)

- name: MediaPipe face landmark mesh (`MediaPipe/face-landmarks-detector`)
- version / revision: `337d58218b5b1cc597ca3c67360880b920f6ce7b`
- source URL: <https://huggingface.co/senty-au/face_landmarks_detector-ONNX> (ONNX conversion); <https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker> (original weights by Google)
- license: Apache-2.0 (Google's Face Mesh V2 model card)
- commercial use allowed? yes
- redistribution allowed? yes, with the license text and notices
- attribution required? yes
- notes: 478-point face mesh used for the head-pose and landmark quality gates. Converted from the landmark model inside Google's `face_landmarker.task` bundle; Trackdub does not modify it further.

### Helsinki OPUS-MT ONNX pairs (engine_family: opus-mt)

- name: OPUS-MT Marian translation ONNX exports
- version / revision: see per-model `revision` in bundled manifest
- source URL: <https://huggingface.co/onnx-community> and <https://huggingface.co/Xenova> (opus-mt-* repos)
- license: CC-BY-4.0 (onnx-community) / MIT export + CC-BY upstream (Xenova)
- commercial use allowed? yes (per manifest `commercial_use_verified` for audited pairs)
- redistribution allowed? yes
- attribution required? yes
- notes: Bundled `model_id` values: `onnx-community/opus-mt-en-es`, `onnx-community/opus-mt-es-en`, `onnx-community/opus-mt-en-fr`, `onnx-community/opus-mt-en-de`, `onnx-community/opus-mt-en-it`, `onnx-community/opus-mt-en-ROMANCE`, `Xenova/opus-mt-es-fr`, `Xenova/opus-mt-es-de`, `Xenova/opus-mt-es-it`. Derived from Helsinki-NLP OPUS-MT checkpoints; ONNX community / Xenova packaging. The explicit CPU INT8 entries `opus-es-fr-int8`, `opus-es-de-int8`, `opus-es-it-int8`, `opus-en-es-int8`, `opus-es-en-int8`, `opus-en-fr-int8`, and `opus-en-de-int8` use the same pinned Xenova/ONNX Community revisions and attribution, with unmodified quantized ONNX graphs and verified original tokenizers. OPUS-MT Q4 alternatives use the same exact pinned upstream repos, language pair/tokenizer assets and applicable license as the corresponding INT8 entries. Their separate model roots map canonical graph filenames to the Q4 MatMulNBits encoder and merged decoder exports. Q4 artifact size can be larger than INT8; no automatic recommendation or storage-saving claim.

### Microsoft Phi ONNX GenAI translation (engine_family: phi-genai)

- name: Microsoft Phi instruct ONNX (ORT GenAI)
- version / revision: see per-model `revision` in bundled manifest
- source URL: <https://huggingface.co/microsoft/Phi-3.5-mini-instruct-onnx>, <https://huggingface.co/microsoft/Phi-4-mini-instruct-onnx>, <https://huggingface.co/microsoft/phi-4-onnx>
- license: MIT
- commercial use allowed? yes (per manifest `commercial_use_verified` for all three Phi GenAI bundles)
- redistribution allowed? yes
- attribution required? yes
- notes: Bundled `model_id` values: `microsoft/Phi-3.5-mini-instruct-onnx`, `microsoft/Phi-4-mini-instruct-onnx`, `microsoft/phi-4-onnx`. Pivot / multi-language translation via ORT GenAI. For `microsoft/Phi-4-mini-instruct-onnx`, `cpu-int4` and `gpu-int4` variant bundles may download from Trackdub mirrors; see **Trackdub premade HF variant mirrors** below.

### Trackdub premade HF variant mirrors (starter packs)

Trackdub-hosted Hugging Face repos that mirror upstream commercial ONNX variant files for low-spec starter-pack download. Same licenses and attribution as upstream; files are byte-identical or upstream-published quants republished under `tonythethompson/trackdub-*` for reliable resolve URLs.

| Mirror repo | Upstream | Variant | License |
| ------------- | ---------- | --------- | --------- |
| [tonythethompson/trackdub-silero-vad-int8](https://huggingface.co/tonythethompson/trackdub-silero-vad-int8) | [onnx-community/silero-vad](https://huggingface.co/onnx-community/silero-vad) | `int8` | MIT |
| [tonythethompson/trackdub-silero-vad-fp16](https://huggingface.co/tonythethompson/trackdub-silero-vad-fp16) | [onnx-community/silero-vad](https://huggingface.co/onnx-community/silero-vad) | `fp16` | MIT |
| [tonythethompson/trackdub-kokoro-q8f16](https://huggingface.co/tonythethompson/trackdub-kokoro-q8f16) | [onnx-community/Kokoro-82M-v1.0-ONNX](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX) | `q8f16` | Apache-2.0 |
| [tonythethompson/trackdub-kokoro-fp16](https://huggingface.co/tonythethompson/trackdub-kokoro-fp16) | [onnx-community/Kokoro-82M-v1.0-ONNX](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX) | `fp16` | Apache-2.0 |
| [tonythethompson/trackdub-phi-4-mini-cpu-int4](https://huggingface.co/tonythethompson/trackdub-phi-4-mini-cpu-int4) | [microsoft/Phi-4-mini-instruct-onnx](https://huggingface.co/microsoft/Phi-4-mini-instruct-onnx) | `cpu-int4` | MIT |
| [tonythethompson/trackdub-phi-4-mini-gpu-int4](https://huggingface.co/tonythethompson/trackdub-phi-4-mini-gpu-int4) | [microsoft/Phi-4-mini-instruct-onnx](https://huggingface.co/microsoft/Phi-4-mini-instruct-onnx) | `gpu-int4` | MIT |

Manifest wiring: `download_file_sources` overrides on the upstream `model_id` entries in `bundled-models.manifest.json`. Voice/tokenizer assets for Kokoro still resolve from upstream unless overridden.

### google/madlad400-3b-mt (MADLAD-400 translation)

- name: MADLAD-400 3B machine translation ONNX (`google/madlad400-3b-mt`)
- version / revision: `67037ad42f58d6c0fc3dafaa45f3ec97a46e7eb9` (Trackdub ONNX export pin)
- source URL: <https://huggingface.co/tonythethompson/madlad400-3b-mt-onnx> (weights derived from <https://huggingface.co/google/madlad400-3b-mt>)
- license: Apache-2.0
- commercial use allowed? yes (per manifest `commercial_use_verified`)
- redistribution allowed? yes
- attribution required? yes
- notes: Multi-language translation (`engine_family`: `madlad`).

### superwhisper/s1-mini (Qwen3 instruct text refinement)

- name: Superwhisper S1-mini ONNX (`superwhisper/s1-mini`, `engine_family`: `qwen-instruct`)
- version / revision: `3ff3fae2b6e91721a8b1c432845e1c965b675c0a`
- source URL: <https://huggingface.co/tonythethompson/s1-mini-onnx> (upstream model: <https://huggingface.co/superwhisper/s1-mini>)
- license: Apache-2.0
- commercial use allowed? not verified — the manifest records `commercial_use_verified: false` with no `risk_acceptance`; do not treat this bundle as commercial-safe without a recorded risk acceptance
- redistribution allowed? yes (subject to Apache-2.0 terms)
- attribution required? yes — `requires_attribution: true`; the model's NOTICE requires that any use, distribution, or integration identify it as "S1-mini" by "Superwhisper" (exact capitalization), and the LICENSE and NOTICE files must accompany the weights in any distributed copy
- notes: Text refinement (`task`: `text-refinement`, `tier`: `balanced`) for transcript polishing and translation polishing. Qwen3-based instruct model; Trackdub pre-fills an empty think block for `s1*` model ids (`RequiresThinkingPrefill`). Registered eval-only: the entry lives in `tools/localization/srt-refine/eval-fragments/s1-mini.manifest.json`, which only the srt-refine tool loads (the app's default registry never reads it), because `docs/legal/MODEL_LICENSE_POLICY.md` keeps unverified models out of the bundled manifest until commercial verification or a recorded risk acceptance. The download gate refuses the model meanwhile; for local eval, stage all eight `download_files` — the six runtime artifacts (`genai_config.json`, `model.onnx`, `model.onnx.data`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`) plus `LICENSE` and `NOTICE`, which `hash_verification` requires — under `tools/localization/srt-refine/s1-mini-onnx/` (the fragment `root_path` target, gitignored). Planning checks that staged files are present; content hashing runs only in the bootstrap verification path, so a changed file that is present is not caught at planning time.

### Qwen3 TTS ONNX (engine_family: qwen3-tts)

- name: Qwen3-TTS 0.6B CustomVoice ONNX
- version / revision: `747ac4c3f6c6a317e83f6303148f28585a8bcadf`
- source URL: <https://huggingface.co/tonythethompson/Qwen3-TTS-12Hz-0.6B-CustomVoice-ONNX>
- license: Apache-2.0
- commercial use allowed? yes (per manifest `commercial_use_verified`)
- redistribution allowed? yes
- attribution required? yes
- notes: Preset voices only (`voice_cloning: false`). Upstream: <https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice>

- name: Qwen3-TTS 1.7B CustomVoice ONNX
- version / revision: `35ee83c8c801698777eb5fbfc4fd889a5c098b68`
- source URL: <https://huggingface.co/tonythethompson/Qwen3-TTS-12Hz-1.7B-CustomVoice-ONNX>
- license: Apache-2.0
- commercial use allowed? yes (per manifest `commercial_use_verified`)
- redistribution allowed? yes
- attribution required? yes
- notes: Preset voices only (`voice_cloning: false`). Upstream: <https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice>

- name: Qwen3-TTS 0.6B Base ONNX (voice clone)
- version / revision: `17a2fccf89a5391005f9ff163b07e13f7814dddf`
- source URL: <https://huggingface.co/tonythethompson/Qwen3-TTS-12Hz-0.6B-Base-ONNX>
- license: Apache-2.0
- commercial use allowed? yes (per manifest `commercial_use_verified`)
- redistribution allowed? yes
- attribution required? yes
- notes: Voice clone (`voice_cloning: true`, `requires_user_consent: true`). Upstream: <https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base>

- name: Qwen3-TTS 1.7B Base ONNX (voice clone)
- version / revision: `ab09194b7e07e645f2165fda2e95ac97c2446b38`
- source URL: <https://huggingface.co/tonythethompson/Qwen3-TTS-12Hz-1.7B-Base-ONNX>
- license: Apache-2.0
- commercial use allowed? yes (per manifest `commercial_use_verified`)
- redistribution allowed? yes
- attribution required? yes
- notes: Voice clone (`voice_cloning: true`, `requires_user_consent: true`). Upstream: <https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base>

See `docs/internal/model-audits/qwen3-tts-experimental.md` for CPU smoke evidence.

### Qwen3 forced aligner ONNX (engine_family: onnx-qwen-forced-aligner)

- name: Qwen3 Forced Aligner 0.6B q4 ONNX
- version / revision: `4b904d4e0eb18c8dd1726ff5e830f72c06dd665b`
- source URL: <https://huggingface.co/tonythethompson/Qwen3-ForcedAligner-0.6B-ONNX>
- license: Apache-2.0
- commercial use allowed? yes (per manifest `commercial_use_verified`)
- redistribution allowed? yes
- attribution required? no
- notes: Bundled `model_id`: `qwen3-forced-aligner-0.6b-q4-onnx`. Word-level forced alignment.
- Full FP32 opt-in variant: `qwen3-forced-aligner-0.6b-fp32-onnx`, Apache-2.0 conversion of the same upstream model, <https://huggingface.co/valoomba/Qwen3-ForcedAligner-0.6B-ONNX> revision `261c9ed100c1b18a4a1fbc488e05625dc9a4ae5c`. Its external weights and graph are individually pinned and verified.
- DIN Deploy FP16 opt-in variant (`tonythethompson/qwen3-forced-aligner-0.6b-fp16-din-onnx`, `engine_family: qwen3-din-forced-aligner`):
  - version / revision: `f33326e8122bf18d2a68afd0249eb18bc144ceb8`
  - source URL: <https://huggingface.co/tonythethompson/qwen3-forced-aligner-0.6b-fp16-din-onnx>
  - license: Apache-2.0
  - commercial use allowed? yes (per manifest `commercial_use_verified`)
  - redistribution allowed? yes
  - attribution required? yes
  - notes: Upstream model <https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B> (Qwen / Alibaba Cloud), exported via NVIDIA DIN Deploy (FP16 ONNX opset 24 for TRT-RTX). Pinned `LICENSE.Apache-2.0` and `NOTICE.md` are downloaded alongside the verified model files.

### MADLAD-400 training dataset (model training data)

- name: MADLAD-400 Dataset
- version / revision: 3T token monolingual dataset, 419 languages (based on CommonCrawl, September 2023 snapshot)
- source URL: <https://huggingface.co/datasets/google/madlad-400> (paper: <https://arxiv.org/abs/2309.04662>)
- license: ODC-BY (Open Data Commons Attribution License 1.0)
- commercial use allowed? yes (per odc-by terms)
- redistribution allowed? yes (per odc-by terms)
- attribution required? yes
- notes: Training data for the MADLAD-400 3B MT model (`google/madlad400-3b-mt`). Curated and audited by Google Research. The odc-by license requires attribution when the dataset or its derived works (including models trained on it) are used. This entry covers the dataset only; the model weights have their own Apache-2.0 license entry above.

### Parakeet TDT 0.6B v3 INT8 (CPU)

- Model: `parakeet-tdt-0.6b-v3-int8`, NVIDIA Parakeet TDT 0.6B v3, exported and quantized by istupakov; <https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx> revision `14bad591109f9512ad41f964d38c55b3c5d4a67e`. CC-BY-4.0; attribution to NVIDIA and the converter. The pinned source README is included with the model. The original model has not been fine-tuned; quantization is a format/precision change.

### Qwen3 ASR decoder INT4 ONNX variants

- Models: Qwen3-ASR 0.6B and 1.7B, Apache-2.0; original Qwen models and pinned ONNX exports at <https://huggingface.co/tonythethompson/qwen3-asr-0.6b-onnx> and <https://huggingface.co/tonythethompson/qwen3-asr-1.7b-onnx>.
- Identical pinned original encoder and embeddings; quantized INT4 decoder init/step graphs share their original external weights filename. Source READMEs acquired with the runtime artifacts. The CPU-only opt-in variants do not claim full-model INT4 precision.

### OpenVINO native worker model candidates

- Models: OpenVINO Whisper Base/Small/Medium and Large-v3 Turbo, Qwen3-ASR 0.6B/1.7B, Qwen3 4B, and Kokoro 82M exports. Their exact export revisions, complete per-file SHA-256 pins, and commercial-use flags are in `src/Trackdub.Inference/Runtime/ModelManifest/bundled-models.manifest.json`; transfer and upstream LFS provenance remain in `tools/native/openvino-worker/model-candidates.json`.
- License: Apache-2.0 for nine exports and MIT for `OpenVINO/whisper-large-v3-turbo-int4-ov`. Each export's recorded base-model license matches its own model-card license at the observed base revision. See the pinned source and base-model URLs in the manifest and candidate inventory.
- Commercial use allowed? yes; `commercial_use_verified: true` after checking the export/base license match and pinning every required artifact. Redistribution allowed? yes under the recorded Apache-2.0 or MIT terms. Attribution required? yes; retain the applicable license and source attribution when distributing model files.
- Notes: Manifest entries use the `experimental` lane and `explicit_selection_only: true`. They provide license and artifact-integrity coverage; they do not register a Trackdub OpenVINO runtime adapter or claim production readiness.

### Qwen3 forced aligner FP16 OpenVINO (engine_family: openvino-native-worker)

- name: Qwen3 Forced Aligner 0.6B FP16 OpenVINO derived export
- model ID: `qwen3-forced-aligner-0.6b-fp16-openvino`
- source / revision: [Qwen/Qwen3-ForcedAligner-0.6B](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B/tree/c7cbfc2048c462b0d63a45797104fc9db3ad62b7) at `c7cbfc2048c462b0d63a45797104fc9db3ad62b7`
- license: Apache-2.0
- commercial use allowed? yes (per the pinned upstream license and manifest `commercial_use_verified`)
- redistribution allowed? yes under Apache-2.0; this PR does not authorize public distribution of the private derived export
- attribution required? yes; retain the pinned `LICENSE-APACHE-2.0.txt` and `NOTICE.txt` artifacts and upstream model-card attribution
- notes: Local-only developer candidate. All 23 derived artifact hashes are pinned in the bundled manifest and `tools/native/openvino-worker/qwen-forced-aligner-fp16-provenance.json`; no download sources are declared.


## Upstream-managed Apple native models (owner approval 2026-12-28)

- `fluid-inference/parakeet-tdt-0.6b-v3-coreml` (`fluid-audio-parakeet`):
  [FluidInference Core ML conversion of NVIDIA Parakeet v3](https://huggingface.co/FluidInference/parakeet-tdt-0.6b-v3-coreml),
  CC-BY-4.0 for model weights. Credit NVIDIA and Fluid Inference; SDK-managed user download.
- `fluid-inference/kokoro-82m-coreml-v3` (`fluid-audio-kokoro`):
  [FluidInference Core ML conversion of hexgrad Kokoro](https://huggingface.co/FluidInference/kokoro-82m-coreml),
  Apache-2.0. Credit hexgrad and Fluid Inference; SDK-managed user download.
- `argmaxinc/whisperkit-coreml` (`whisperkit`): [Argmax Core ML conversions of Whisper](https://huggingface.co/argmaxinc/whisperkit-coreml),
  MIT. Credit OpenAI and Argmax; SDK-managed user download.
- All three are commercial-use permitted, explicit-selection-only, and neither
  mirrored nor redistributed by Trackdub. Model files are not asserted to be
  hash-verified by Trackdub. Retain upstream notices where required.

## Xiaomi CED Small ONNX audio tagging

- name: Xiaomi MiLM Plus / Hugging Face CED Small, `mispeech/ced-small`
- revision: `06bb40c5ec089e96867ebc5246be02441f4a71e4` (ONNX graph SHA-256 `18fa4fa30c1872c322c6b08f2824c9dd6f7fe149b8aa21320ddceb77007cff75`)
- source: <https://huggingface.co/mispeech/ced-small/tree/06bb40c5ec089e96867ebc5246be02441f4a71e4>
- license: Apache-2.0, verified by model card and the pinned modeling source's header: Copyright 2023 Xiaomi Corporation and The HuggingFace Inc. team. All rights reserved.
- commercial use allowed? yes; owner confirmed 2026-12-29, model card license and exact artifact hashes checked.
- redistribution allowed? yes for the Apache-licensed checkpoint, preserving copyright and the [complete Apache-2.0 license](CED-APACHE-2.0.txt). The downloadable model package also includes the same verified Apache license text, pinned model card and configuration.
- attribution: AudioSet dataset annotations/features by Google Inc. CC BY 4.0 and the AudioSet ontology CC BY-SA 4.0. <https://research.google.com/audioset/download.html>; <https://github.com/audioset/ontology>; <https://creativecommons.org/licenses/by/4.0/>; <https://creativecommons.org/licenses/by-sa/4.0/>. The published `config.json` includes the 527-label mapping; distributed unmodified, its ontology-derived mapping remains under the applicable CC BY-SA terms. No claim that those terms attach to other model weights or application code. Underlying third-party media rights and unitemized teacher model provenance remain distinct from checkpoint license.
- implementation: native .NET ONNX inference only, no Python code or `trust_remote_code`. The upstream CED reference source repository is not included or linked by the application. Candidate scores and time ranges are not calibrated ground truth, and do not authorize identity assignment or automatic separation.

## Worker-managed visual segmentation and tracking

- `facebook/sam3`, pinned revision `3c879f39826c281e95690f02c7821c4de09afae7`: Meta SAM License (Nov 19, 2025), [license](https://huggingface.co/facebook/sam3/blob/3c879f39826c281e95690f02c7821c4de09afae7/LICENSE). User-authorized upstream access only; retain the upstream license and required acknowledgement. Trackdub does not redistribute or mirror this gated checkpoint.
- `facebook/sam2.1-hiera-large`, pinned revision `665f8e2ad61cf5f53d65644ff27c8ee525124610`: Meta SAM 2.1, [Apache-2.0](https://github.com/facebookresearch/sam2/blob/0c5f8c54321b08c451d7680e12892f8017f819ca/LICENSE), [model card](https://huggingface.co/facebook/sam2.1-hiera-large/tree/665f8e2ad61cf5f53d65644ff27c8ee525124610). Credit Meta; retain license and notices. The worker acquires the original safetensors bundle, not an app-hosted mirror. SA-V is documented under CC BY 4.0.
- Both workers require explicit selection and exact per-file checks before inference. No new weights or licenses are redistributed in this PR; the model catalog stores the authoritative hash metadata.

## VoxLock enrolled speaker rescue

- `arbazsiddiqui/voxlock`, [model revision 2413b292bc2c337bfc19a9802aaf3e011e68e9c4](https://huggingface.co/arbazsiddiqui/voxlock/tree/2413b292bc2c337bfc19a9802aaf3e011e68e9c4), Apache-2.0; Copyright 2026 Arbaz Siddiqui. Credit Ke Zhang for the REAL-TSE baseline code and trained parameters, as documented in the upstream [NOTICE](https://github.com/arbazsiddiqui/voxlock/blob/c42b0bc84ef431bc5f26222dd38b659c292f7bcf/NOTICE) and [LICENSE](https://github.com/arbazsiddiqui/voxlock/blob/c42b0bc84ef431bc5f26222dd38b659c292f7bcf/LICENSE). The manifest pins both notices and all three ONNX files. Do not distribute upstream demo clips or unrelated training assets.
- CPU INT8 and FP32 are explicit, enrollment-conditioned selections; native inference parity does not establish production quality on crowded overlap.

## Tier 2 overlap and face candidates

- `speechbrain/sepformer-libri3mix`: Apache-2.0, SpeechBrain and Libri3Mix/LibriSpeech contributors. The locally exported graph is pinned separately; carry Apache-2.0 license text and upstream model-card attribution.
- `alibabasglab/AV_MossFormer2_TSE_16K`: Apache-2.0, Alibaba Speech Lab and ClearerVoice-Studio contributors; carry pinned upstream LICENSE and model card. No S3FD or training media distributed.
- `opencv/yunet`: MIT, OpenCV Zoo YuNet contributors; carry the pinned model-directory LICENSE.
- `metrika-labs/FaceDetector-medium`: Apache-2.0, Metrika Labs; carry pinned LICENSE and NOTICE.
- `metrika-labs/FaceDetector-small`, pinned revision `2714889ad582cd222ecb462c3388ae75ee910394`: Apache-2.0, Metrika Labs; carry pinned LICENSE and NOTICE. The NOTICE credits YuNet by Wei Wu, Hanyang Peng and Shiqi Yu. Local reference copies: `METRIKA-FACEDETECTOR-APACHE-2.0.txt` and `METRIKA-FACEDETECTOR-NOTICE-SMALL.txt`.
- See [Tier 2 owner risk acceptance record](TIER2_OVERLAP_FACE_MODEL_RISK_ACCEPTANCE_2026-12-30.md) for known limitations and unresolved provenance.
