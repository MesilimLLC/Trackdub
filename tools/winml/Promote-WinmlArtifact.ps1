#Requires -Version 7.0
<#
.SYNOPSIS
    Promote a verified winml-cli / auto-optimize artifact to a Trackdub HF variant or Olive recipe.

.DESCRIPTION
    Bridges a champion artifact directory into either:
      - HfVariant: verifies commercial_use_verified and Test-IsPortableOnnxArtifact (rejects
        EP-compiled .bin / EPContext graphs), requires a root champion.onnx, stages the declared
        variant entry in a fresh directory, writes SHA-256 JSON, and invokes
        Publish-TrackdubPackVariant.ps1 (-DryRun by default unless -Publish is passed).
        Unregistered variants may only be staged as dry runs.
      - OliveRecipe: generates a Trackdub-convention Olive recipe JSON with ${MODEL_ROOT}
        placeholders plus a manifest recipe_bindings snippet.

.EXAMPLE
    .\tools\winml\Promote-WinmlArtifact.ps1 -ModelId onnx-community/silero-vad -ArtifactDir build/winml-autoopt/... -Target HfVariant -ShortName silero-vad -Variant int8
    .\tools\winml\Promote-WinmlArtifact.ps1 -ModelId InsightFace/scrfd-500m -ArtifactDir build/winml-autoopt/... -Target OliveRecipe -ExecutionProvider qnn -Precision int8
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string] $ModelId,

    [Parameter(Mandatory = $true)]
    [string] $ArtifactDir,

    [Parameter(Mandatory = $true)]
    [ValidateSet('HfVariant', 'OliveRecipe')]
    [string] $Target,

    [ValidateSet('cpu', 'dml', 'qnn', 'openvino', 'vitisai')]
    [string] $ExecutionProvider = 'cpu',

    [string] $Precision = 'int8',
    [string] $Component,
    [string] $ShortName,
    [string] $Variant,
    [string] $StageRoot = 'build/winml-promote',
    [switch] $Publish
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

. (Join-Path $PSScriptRoot 'WinmlCommon.ps1')

function Resolve-HfVariantEntryPath {
    param([object] $ManifestEntry, [string] $Alias, [string] $FallbackPath, [bool] $RequireManifestVariant)

    $declaredVariants = Get-OptionalProp -Obj $ManifestEntry -Name 'variants'
    $selection = $declaredVariants | Where-Object { (Get-OptionalProp -Obj $_ -Name 'alias') -eq $Alias } | Select-Object -First 1
    $entryPath = Get-OptionalProp -Obj $selection -Name 'entry_path'

    if ($entryPath -like '*.onnx') {
        return $entryPath
    }
    if ($selection -or $RequireManifestVariant) {
        throw "Variant '$Alias' needs a declared ONNX entry_path in the model manifest."
    }
    return $FallbackPath
}

function New-HfPromotionStage {
    param([object] $Identity, [string] $StageDirectoryRoot, [string] $ChampionOnnx, [string] $EntryPath)

    $promotionDir = Join-Path (Join-Path $StageDirectoryRoot 'hf') ([Guid]::NewGuid().ToString('N'))
    $stageDir = Join-Path $promotionDir 'artifact'
    $destOnnx = Join-Path $stageDir $EntryPath
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $destOnnx) | Out-Null
    Copy-Item -LiteralPath $ChampionOnnx -Destination $destOnnx -Force

    $dataFile = "$ChampionOnnx.data"
    if (Test-Path -LiteralPath $dataFile) {
        Copy-Item -LiteralPath $dataFile -Destination "$destOnnx.data" -Force
    }

    $hashes = [ordered]@{}
    foreach ($f in (Get-ChildItem -LiteralPath $stageDir -Recurse -File)) {
        $rel = [System.IO.Path]::GetRelativePath($stageDir, $f.FullName).Replace('\', '/')
        $hashes[$rel] = (Get-FileHash -LiteralPath $f.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    }

    $hashFile = Join-Path $promotionDir "hashes.json"
    [pscustomobject]@{
        model_id    = $Identity.ModelId
        repo_id     = $Identity.RepoId
        sha256      = $hashes
    } | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $hashFile -Encoding UTF8

    return [pscustomobject]@{ ArtifactPath = $stageDir; HashPath = $hashFile }
}

function Invoke-HfVariantPromotion {
    param([object] $Model, [object] $Options)

    $championOnnx = Join-Path $Options.ArtifactDirectory 'champion.onnx'
    if (-not (Test-Path -LiteralPath $championOnnx -PathType Leaf)) {
        throw "HF promotion requires champion.onnx at the root of the artifact directory: $($Options.ArtifactDirectory)"
    }

    $pythonExe = Get-WinmlPythonPath
    $portability = Test-IsPortableOnnxArtifact -ArtifactDir $Options.ArtifactDirectory -PythonExe $pythonExe
    if (-not $portability.is_portable) {
        throw "HF promotion blocked: $($portability.reason)"
    }

    $HfShortName = $Options.ShortName
    if (-not $HfShortName) {
        $HfShortName = ($Model.model_id -split '/')[-1].ToLowerInvariant()
    }
    $HfVariant = $Options.Variant
    if (-not $HfVariant) {
        $HfVariant = "$ExecutionProvider-$Precision".ToLowerInvariant()
    }

    $entryPath = Resolve-HfVariantEntryPath -ManifestEntry $Model.manifest_entry -Alias $HfVariant -FallbackPath $Options.FallbackPath -RequireManifestVariant $Options.AllowPublish
    $repoId = "tonythethompson/trackdub-$HfShortName-$HfVariant"
    $identity = [pscustomobject]@{ ModelId = $Model.model_id; RepoId = $repoId }
    $stage = New-HfPromotionStage -StageDirectoryRoot $Options.StageDirectoryRoot -ChampionOnnx $championOnnx -EntryPath $entryPath -Identity $identity
    $publishScript = Join-Path $Options.RepositoryRoot 'tools\models\Publish-TrackdubPackVariant.ps1'
    $pubArgs = @{
        LocalPath = $stage.ArtifactPath
        ShortName = $HfShortName
        Variant   = $HfVariant
    }
    if (-not $Options.AllowPublish) {
        $pubArgs['DryRun'] = $true
    }
    & $publishScript @pubArgs
    Write-Host "Staged HF variant at: $($stage.ArtifactPath)"
    Write-Host "Hashes written to:    $($stage.HashPath)"
}

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$models = @(Get-TrackdubNonGenerativeModels -RepoRoot $RepoRoot -Wave All -ModelIdFilter @($ModelId))
if ($models.Count -eq 0) {
    throw "Model '$ModelId' is not in Trackdub's non-generative winml-cli scope."
}
$m = $models[0]

if (-not $m.commercial_use_verified) {
    throw "Model '$ModelId' does not have commercial_use_verified=true in bundled-models.manifest.json."
}

$compRel = if ($Component) { $Component } else { $m.benchmark_entry }
$resolvedStageRoot = if ([System.IO.Path]::IsPathRooted($StageRoot)) { $StageRoot } else { Join-Path $RepoRoot $StageRoot }

if ($Target -eq 'HfVariant') {
    $promotionOptions = [pscustomobject]@{
        ArtifactDirectory = $ArtifactDir
        FallbackPath = $compRel
        StageDirectoryRoot = $resolvedStageRoot
        RepositoryRoot = $RepoRoot
        ShortName = $ShortName
        Variant = $Variant
        AllowPublish = [bool]$Publish
    }
    Invoke-HfVariantPromotion -Model $m -Options $promotionOptions
    return
}

# Target -eq 'OliveRecipe'
$epMap = @{
    'cpu'      = @{ dir = 'cpu';      device = 'cpu'; provider = 'CPUExecutionProvider' }
    'dml'      = @{ dir = 'dml';      device = 'gpu'; provider = 'DmlExecutionProvider' }
    'qnn'      = @{ dir = 'QNN';      device = 'npu'; provider = 'QNNExecutionProvider' }
    'openvino' = @{ dir = 'OpenVINO'; device = 'npu'; provider = 'OpenVINOExecutionProvider' }
    'vitisai'  = @{ dir = 'VitisAI';  device = 'npu'; provider = 'VitisAIExecutionProvider' }
}
$epInfo = $epMap[$ExecutionProvider]
$modelFolder = $ModelId -replace '/', '-'
$compSlug = [System.IO.Path]::GetFileNameWithoutExtension(($compRel -replace '[\\/]', '_'))
$relRecipe = "$modelFolder/$($epInfo.dir)/${compSlug}_${ExecutionProvider}_${Precision}.json"
$destRecipe = Join-Path $resolvedStageRoot "olive-recipes\$($relRecipe -replace '/', '\')"
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $destRecipe) | Out-Null

$passes = [ordered]@{}
if ($Precision -eq 'fp16') {
    $passes['fp16'] = [ordered]@{
        type                 = 'OnnxFloatToFloat16'
        save_as_external_data = $false
        keep_io_types        = $true
    }
}
elseif ($Precision -eq 'int8') {
    $passes['quantization'] = [ordered]@{
        type      = 'OnnxStaticQuantization'
        precision = 'int8'
    }
}

$recipeObj = [ordered]@{
    input_model = [ordered]@{
        type       = 'OnnxModel'
        model_path = "`${MODEL_ROOT}/$compRel"
    }
    systems = [ordered]@{
        local_system = [ordered]@{
            type         = 'LocalSystem'
            accelerators = @(
                [ordered]@{
                    device              = $epInfo.device
                    execution_providers = @($epInfo.provider)
                }
            )
        }
    }
    passes     = $passes
    target     = 'local_system'
    cache_dir  = 'cache'
    output_dir = "build/${modelFolder}_${compSlug}_${ExecutionProvider}_${Precision}"
}

$recipeObj | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $destRecipe -Encoding UTF8

$bindingSnippet = [ordered]@{
    provider             = $ExecutionProvider
    precision            = $Precision
    config_relative_path = $relRecipe
    operations           = @('provider_optimization')
    expected_output      = 'onnx_components'
    component            = $compRel
}
$snippetPath = Join-Path (Split-Path -Parent $destRecipe) "${compSlug}_${ExecutionProvider}_${Precision}.binding.json"
$bindingSnippet | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $snippetPath -Encoding UTF8

Write-Host "Generated Olive recipe:  $destRecipe"
Write-Host "Manifest binding snippet: $snippetPath"
