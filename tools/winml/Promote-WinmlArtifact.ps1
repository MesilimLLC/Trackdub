#Requires -Version 7.0
<#
.SYNOPSIS
    Promote a verified winml-cli / auto-optimize artifact to a Trackdub HF variant or Olive recipe.

.DESCRIPTION
    Bridges a champion artifact directory into either:
      - HfVariant: verifies commercial_use_verified and Test-IsPortableOnnxArtifact (rejects
        EP-compiled .bin / EPContext graphs), verifies run_context.json provenance ties the
        artifact to -ModelId/-Component, stages the manifest variant's full file set, places
        the champion in its declared graph slot (-Slot picks it when the run's input graph is
        not the variant's entry), writes SHA-256 JSON, and invokes
        Publish-TrackdubPackVariant.ps1 (-DryRun by default unless -Publish is passed).
      - OliveRecipe: generates a Trackdub-convention Olive recipe JSON with ${MODEL_ROOT}
        placeholders plus a manifest recipe_bindings snippet. The input model is the verified
        champion artifact when -ArtifactDir/champion.onnx exists; otherwise the recipe targets
        ${MODEL_ROOT}/<component> and says so explicitly.

    The commercial-use gate applies only to HfVariant: generating a local Olive recipe for a
    model that has not cleared commercial-use review never uploads anything to Hugging Face.

.EXAMPLE
    .\tools\winml\Promote-WinmlArtifact.ps1 -ModelId onnx-community/silero-vad -ArtifactDir build/winml-autoopt/... -Target HfVariant -Variant int8
    .\tools\winml\Promote-WinmlArtifact.ps1 -ModelId onnx-community/silero-vad -ArtifactDir build/winml-autoopt/... -Target OliveRecipe -ExecutionProvider qnn -Precision int8 -CalibrationDataConfig .\silero-calibration.json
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

    [ValidateSet('fp32', 'fp16', 'int8')]
    [string] $Precision = 'int8',

    [string] $Component,
    [string] $Slot,
    [string] $ShortName,
    [string] $Variant,
    [string] $ChampionOnnx,
    [string] $CalibrationDataConfig,
    [string] $StageRoot = 'build/winml-promote',
    [switch] $Publish
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

. (Join-Path $PSScriptRoot 'WinmlCommon.ps1')

function Get-ManifestVariants {
    param([Parameter(Mandatory)] [object] $ManifestEntry)
    $variants = Get-OptionalProp -Obj $ManifestEntry -Name 'variants'
    if ($variants) { return @($variants) }
    return @()
}

function Get-ManifestDownloadFiles {
    param([object] $ManifestEntry, [object] $SelectedVariant)
    $globalFiles = Get-OptionalProp -Obj $ManifestEntry -Name 'download_files'
    $variantFiles = Get-OptionalProp -Obj $SelectedVariant -Name 'download_files'
    return @(@($globalFiles) + @($variantFiles) | Where-Object { $_ } | Select-Object -Unique)
}

function Resolve-StageVariant {
    param(
        [Parameter(Mandatory)] [object] $ManifestEntry,
        [string] $RequestedVariant,
        [string] $PrecisionValue
    )

    $variants = @(Get-ManifestVariants -ManifestEntry $ManifestEntry)
    if ($RequestedVariant) {
        $match = $variants | Where-Object { $_.alias -eq $RequestedVariant } | Select-Object -First 1
        if ($match) { return $match }
        # Caller supplied a new alias that is not published yet: still stage it, but at the
        # benchmark entry so the layout is explicit rather than invented.
        $bench = [string](Get-OptionalProp -Obj $ManifestEntry -Name 'benchmark_entry')
        return [pscustomobject]@{ alias = $RequestedVariant; entry_path = $bench; published = $false }
    }

    $byAlias = $variants | Where-Object { $_.alias -eq $PrecisionValue } | Select-Object -First 1
    if ($byAlias) { return $byAlias }

    $precisionToken = [regex]::Escape($PrecisionValue)
    $matchingEntries = @($variants | Where-Object {
        (Get-OptionalProp -Obj $_ -Name 'precision') -eq $PrecisionValue -or
        [IO.Path]::GetFileNameWithoutExtension($_.entry_path) -match "(^|[._-])$precisionToken($|[._-])"
    })
    if ($matchingEntries.Count -eq 1) { return $matchingEntries[0] }

    throw "No unambiguous '$PrecisionValue' variant is declared for this model. Pass -Variant explicitly; no default precision will be substituted."
}

function ConvertTo-ManifestRelativePath {
    param([string] $Path)
    if (-not $Path) { return $Path }
    return $Path.Replace('\', '/').TrimStart('.', '/')
}

function Resolve-PromotedComponentPath {
    param([string] $Component, [object] $ManifestEntry, [object] $SelectedVariant, [string[]] $RequiredFiles)

    $component = ConvertTo-ManifestRelativePath -Path $Component
    $primary = ConvertTo-ManifestRelativePath -Path ([string]$SelectedVariant.entry_path)
    if ($component -eq $primary) { return $primary }

    # A graph the selected variant declares stays in its own slot; the primary is then staged
    # as a required companion.
    $required = @($RequiredFiles | ForEach-Object { ConvertTo-ManifestRelativePath -Path $_ })
    if ($component -in $required -and [IO.Path]::GetExtension($component) -eq '.onnx') { return $component }

    # An undeclared graph that is another variant's entry (wav2vec2 default = model_fp16.onnx) must not be
    # relabelled as this variant's primary (performance = model_int8.onnx).
    $owner = Get-ManifestVariants -ManifestEntry $ManifestEntry | Where-Object {
        $_.alias -ne $SelectedVariant.alias -and (ConvertTo-ManifestRelativePath -Path ([string]$_.entry_path)) -eq $component
    } | Select-Object -First 1
    if ($owner) {
        throw "Component '$component' is the entry of variant '$($owner.alias)', not of '$($SelectedVariant.alias)' ('$primary'). Pass -Variant $($owner.alias) to promote it."
    }
    $benchmark = [string](Get-OptionalProp -Obj $ManifestEntry -Name 'benchmark_entry')
    if ($component -eq (ConvertTo-ManifestRelativePath -Path $benchmark)) { return $primary }
    throw "Component '$component' is not a declared graph in the selected manifest variant."
}

function Assert-ChampionRecord {
    param([Parameter(Mandatory)] [string] $Dir, [Parameter(Mandatory)] [string] $Champion, [object] $Context)
    # run_context.json hashes the baseline, which a real optimized graph never matches, so the
    # champion is tied to its run by champion_record.json written by Confirm-WinmlChampion.ps1.
    $recordPath = Join-Path $Dir 'champion_record.json'
    if (-not (Test-Path -LiteralPath $recordPath -PathType Leaf)) {
        throw "No champion_record.json under $Dir. Confirm the champion first: tools/winml/Confirm-WinmlChampion.ps1 -ArtifactDir '$Dir'."
    }
    $record = Get-Content -LiteralPath $recordPath -Raw | ConvertFrom-Json
    $relative = [IO.Path]::GetRelativePath((Resolve-Path -LiteralPath $Dir).ProviderPath, $Champion).Replace('\', '/')
    $hash = (Get-FileHash -LiteralPath $Champion -Algorithm SHA256).Hash
    $mismatch = Get-ChampionRecordMismatch -Record $record -Context $Context -Relative $relative -Hash $hash
    if (-not $mismatch) { $mismatch = Get-ChampionSidecarMismatch -Record $record -Dir $Dir -Champion $Champion }
    if ($mismatch) { throw "Champion does not match champion_record.json ($mismatch). Re-run Confirm-WinmlChampion.ps1 for the intended graph." }
}

function Get-ChampionSidecarMismatch {
    param([object] $Record, [string] $Dir, [string] $Champion)
    $root = (Resolve-Path -LiteralPath $Dir).ProviderPath
    $current = Get-WinmlChampionSidecars -Root $root -Champion $Champion -PythonExe (Get-WinmlPythonPath)
    $recorded = @(Get-OptionalProp -Obj $Record -Name 'sidecars')
    if ((ConvertTo-WinmlSidecarSignature -Sidecars $current) -eq (ConvertTo-WinmlSidecarSignature -Sidecars $recorded)) { return $null }
    return 'external-data files differ from the confirmed set'
}

function Get-ChampionRecordMismatch {
    param([object] $Record, [object] $Context, [string] $Relative, [string] $Hash)
    $expected = [ordered]@{
        model_id  = [string](Get-OptionalProp -Obj $Context -Name 'model_id')
        component = ConvertTo-ManifestRelativePath -Path ([string](Get-OptionalProp -Obj $Context -Name 'component'))
        champion  = $Relative
        sha256    = $Hash
    }
    foreach ($key in $expected.Keys) {
        $actual = [string](Get-OptionalProp -Obj $Record -Name $key)
        if ($key -eq 'component') { $actual = ConvertTo-ManifestRelativePath -Path $actual }
        if (-not $actual.Equals($expected[$key], [StringComparison]::OrdinalIgnoreCase)) { return "$key '$actual' vs '$($expected[$key])'" }
    }
    return $null
}

function Assert-UnambiguousDestination {
    param([string] $Component, [string] $Destination, [object] $SelectedVariant)
    # Without -Component the run's input graph (wav2vec2 model_fp16.onnx) may be a different
    # declared graph than the variant's entry (performance = model_int8.onnx); staging into the
    # input's own slot would leave the entry unchanged, so the caller must pick the slot.
    $entry = ConvertTo-ManifestRelativePath -Path ([string]$SelectedVariant.entry_path)
    $inputKeptInOwnSlot = $Destination -eq $Component -and $Destination -ne $entry
    if ($script:Slot -or -not $inputKeptInOwnSlot) { return }
    # -Slot only chooses where the champion lands; -Component stays the run's input graph so
    # run_context.json provenance still matches.
    throw "The champion's input '$Component' is a separate graph from variant '$($SelectedVariant.alias)' entry '$entry'. Pass -Slot $entry to replace the entry, or -Slot $Component to stage it in its own slot."
}

function Assert-ArtifactProvenance {
    param(
        [Parameter(Mandatory)] [string] $Dir,
        [Parameter(Mandatory)] [string] $ExpectedModelId,
        [string] $ExpectedComponent
    )

    $contextPath = Join-Path $Dir 'run_context.json'
    if (-not (Test-Path -LiteralPath $contextPath)) {
        throw "Artifact provenance missing: no run_context.json under $Dir. Stage the artifact with Invoke-AutoOptimizeRun.ps1 so the model/component can be verified before promotion."
    }

    $context = Get-Content -LiteralPath $contextPath -Raw | ConvertFrom-Json
    $contextModel = [string](Get-OptionalProp -Obj $context -Name 'model_id')
    if ($contextModel -ne $ExpectedModelId) {
        throw "Artifact provenance mismatch: run_context.json model_id '$contextModel' does not match -ModelId '$ExpectedModelId'."
    }
    if ($ExpectedComponent) {
        $contextComponent = ConvertTo-ManifestRelativePath -Path ([string](Get-OptionalProp -Obj $context -Name 'component'))
        if (-not $contextComponent.Equals($ExpectedComponent, [System.StringComparison]::OrdinalIgnoreCase)) {
            throw "Artifact provenance mismatch: run_context.json component '$contextComponent' does not match requested component '$ExpectedComponent'."
        }
    }
    return $context
}

function Resolve-ChampionOnnx {
    param(
        [Parameter(Mandatory)] [string] $Dir,
        [string] $RequestedChampion
    )

    if ($RequestedChampion) {
        return Resolve-ExplicitChampion -Dir $Dir -RequestedChampion $RequestedChampion
    }

    $championOnnx = Join-Path $Dir 'champion.onnx'
    if (Test-Path -LiteralPath $championOnnx -PathType Leaf) {
        return Resolve-ExplicitChampion -Dir $Dir -RequestedChampion 'champion.onnx'
    }

    $found = @(Get-ChildItem -LiteralPath $Dir -Recurse -File -Filter '*.onnx')
    if ($found.Count -eq 0) { throw "No .onnx file found under $Dir." }
    if ($found.Count -gt 1) {
        $names = ($found | ForEach-Object { $_.FullName.Replace($Dir, '').TrimStart('\', '/') }) -join ', '
        throw "Ambiguous champion in $Dir ($($found.Count) .onnx files: $names). No root champion.onnx was found; pass -ChampionOnnx explicitly so a baseline or auxiliary graph is never staged by accident."
    }
    return Resolve-ExplicitChampion -Dir $Dir -RequestedChampion $found[0].FullName
}

function Resolve-ExplicitChampion {
    param([string] $Dir, [string] $RequestedChampion)

    $root = (Resolve-Path -LiteralPath $Dir).ProviderPath
    $relativePath = $RequestedChampion
    if ([IO.Path]::IsPathRooted($RequestedChampion)) {
        $relativePath = [IO.Path]::GetRelativePath($root, $RequestedChampion)
    }

    $candidate = Join-SafePromotionPath -Root $root -RelativePath $relativePath
    if (-not (Test-Path -LiteralPath $candidate -PathType Leaf)) {
        throw "Requested champion not found: $candidate."
    }
    if ([IO.Path]::GetExtension($candidate) -ne '.onnx') {
        throw 'A promotion champion must be an ONNX file.'
    }

    return $candidate
}

function Get-RecipeChampionRequest {
    param([string] $ArtifactDirectory, [string] $RequestedChampion)
    if ($RequestedChampion) {
        if (-not (Test-Path -LiteralPath $ArtifactDirectory -PathType Container)) {
            throw "Artifact directory does not exist: $ArtifactDirectory (required with -ChampionOnnx)."
        }
        return $RequestedChampion
    }
    if (Test-Path -LiteralPath (Join-Path $ArtifactDirectory 'champion.onnx') -PathType Leaf) {
        return 'champion.onnx'
    }
    return $null
}

function Assert-PromotionPortability {
    param([string] $ArtifactDirectory, [string] $PythonExe)
    $portability = Test-IsPortableOnnxArtifact -ArtifactDir $ArtifactDirectory -PythonExe $PythonExe
    if (-not $portability.is_portable) {
        throw "HF promotion blocked: $($portability.reason)"
    }
}

function Read-CalibrationDataConfig {
    param([string] $Path)
    if (-not $Path) {
        throw "Precision 'int8' requires calibration data: pass -CalibrationDataConfig <path to a JSON file holding one Olive data_configs entry> or choose fp16/fp32. OnnxStaticQuantization cannot run without data_config."
    }
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "-CalibrationDataConfig must be a JSON file with an Olive data_configs entry; not found: $Path"
    }
    $calibration = Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json -AsHashtable
    $missingKeys = @('name', 'type' | Where-Object { -not ($calibration -is [System.Collections.IDictionary]) -or -not $calibration[$_] })
    if ($missingKeys.Count -gt 0) {
        throw "-CalibrationDataConfig '$Path' must be a JSON object with at least 'name' and 'type' (an Olive data_configs entry)."
    }
    return $calibration
}

function Get-OnnxExternalDataLocations {
    param(
        [Parameter(Mandatory)] [string] $PythonExe,
        [Parameter(Mandatory)] [string] $OnnxPath
    )

    $probe = Join-Path $PSScriptRoot 'onnx_external_data_probe.py'
    $out = & $PythonExe -I $probe $OnnxPath --locations-json 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to read external-data locations from $OnnxPath (exit $LASTEXITCODE): $out"
    }
    $payload = ($out | Where-Object { $_ -is [string] }) -join "`n"
    return @(ConvertFrom-Json -InputObject $payload -ErrorAction Stop)
}

function Resolve-PromotionFullPath {
    param([Parameter(Mandatory)] [string] $Path)
    # [IO.Path]::GetFullPath follows the process directory, not Set-Location; the copy
    # cmdlets follow PowerShell's location, so every root is resolved the PowerShell way.
    return $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Path)
}

function Test-IsInsidePackPath {
    param([string] $RelativePath)
    if ([IO.Path]::IsPathRooted($RelativePath)) { return $false }
    $first = ($RelativePath -split '[/\\]')[0]
    return $first -notin @('.', '..')
}

function Resolve-PackRelativePath {
    param([string] $Root, [string] $GraphRelativeDir, [string] $Location)

    # External-data locations are relative to the graph and may climb with '..'
    # (onnx/model.onnx -> ../model.onnx.data); only an escape from the pack is invalid.
    if ([IO.Path]::IsPathRooted($Location) -or $Location -match '^\s*$|:') {
        throw "Expected a relative external-data location: '$Location'."
    }
    $full = [IO.Path]::GetFullPath([IO.Path]::Combine($Root, $GraphRelativeDir, $Location))
    $relative = [IO.Path]::GetRelativePath($Root, $full)
    if (-not (Test-IsInsidePackPath -RelativePath $relative)) {
        throw "External data '$Location' resolves outside the artifact."
    }
    return $relative
}

function Join-SafePromotionPath {
    param([string] $Root, [string] $RelativePath)

    # These paths identify pack files, never paths outside the pack or filesystem aliases.
    if ([IO.Path]::IsPathRooted($RelativePath) -or $RelativePath -match '^\s*$|:') {
        throw "Expected a relative promotion path: '$RelativePath'."
    }

    $candidate = Resolve-PromotionFullPath -Path $Root
    foreach ($part in ($RelativePath -split '[/\\]')) {
        if ($part -match '^\s*$|[. ]$') {
            throw "Invalid promotion path: '$RelativePath'."
        }

        $candidate = Join-Path $candidate $part
        $item = Get-Item -LiteralPath $candidate -Force -ErrorAction SilentlyContinue
        if ($item -and ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw "Links are not valid promotion files: '$RelativePath'."
        }
    }
    return $candidate
}

function Assert-IdenticalPromotionFile {
    param([string] $Source, [string] $Destination)
    if (-not (Test-Path -LiteralPath $Destination -PathType Leaf)) {
        throw "Staging path is not a file: '$Destination'."
    }
    $sourceHash = (Get-FileHash -LiteralPath $Source -Algorithm SHA256).Hash
    $destinationHash = (Get-FileHash -LiteralPath $Destination -Algorithm SHA256).Hash
    if ($sourceHash -ne $destinationHash) {
        throw "Different inputs claim the same staged file: '$Destination'."
    }
}

function Get-PromotionClaims {
    # Promotion-wide map of staged destination -> source, so a renamed sidecar can never take a
    # path another graph, sidecar or companion owns.
    if (-not (Get-Variable -Name PromotionClaims -Scope Script -ErrorAction SilentlyContinue)) {
        $script:PromotionClaims = [System.Collections.Generic.Dictionary[string, string]]::new([StringComparer]::OrdinalIgnoreCase)
    }
    return $script:PromotionClaims
}

function Set-PromotionClaim {
    param([string] $Source, [string] $Destination)
    (Get-PromotionClaims)[[IO.Path]::GetFullPath($Destination)] = [IO.Path]::GetFullPath($Source)
}

function Test-PromotionFilePath {
    param([string] $Destination, [System.Collections.Generic.Dictionary[string, string]] $Claims)
    if (Test-Path -LiteralPath $Destination -PathType Container) { return $false }
    $parent = [IO.Path]::GetDirectoryName($Destination)
    while ($parent) {
        if ($Claims.ContainsKey($parent) -or (Test-Path -LiteralPath $parent -PathType Leaf)) { return $false }
        $parent = [IO.Path]::GetDirectoryName($parent)
    }
    # A file cannot be staged where another claim needs a directory (foo while foo/bar is claimed).
    $prefix = $Destination.TrimEnd('\', '/') + [IO.Path]::DirectorySeparatorChar
    return -not ($Claims.Keys | Where-Object { $_.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase) } | Select-Object -First 1)
}

function Test-PromotionDestinationAvailable {
    param([string] $Source, [string] $Destination)
    $claimed = $null
    $claims = Get-PromotionClaims
    $fullDestination = [IO.Path]::GetFullPath($Destination)
    if (-not (Test-PromotionFilePath -Destination $fullDestination -Claims $claims)) { return $false }
    if (-not $claims.TryGetValue($fullDestination, [ref]$claimed)) {
        if (-not (Test-Path -LiteralPath $fullDestination -PathType Leaf)) { return $true }
        $claimed = $fullDestination
    }
    if ($claimed -eq [IO.Path]::GetFullPath($Source)) { return $true }
    return (Get-FileHash -LiteralPath $claimed -Algorithm SHA256).Hash -eq (Get-FileHash -LiteralPath $Source -Algorithm SHA256).Hash
}

function Copy-PromotionFile {
    param([string] $Source, [string] $Destination)
    if (Test-Path -LiteralPath $Destination) {
        Assert-IdenticalPromotionFile -Source $Source -Destination $Destination
        return
    }

    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Destination) | Out-Null
    Copy-Item -LiteralPath $Source -Destination $Destination
    Set-PromotionClaim -Source $Source -Destination $Destination
}

function Register-PromotionReservations {
    param([object] $Paths, [string[]] $Required, [string] $EntryPath)
    # Companions are copied after the champion's sidecars; reserve their paths first.
    $stageRoot = Resolve-PromotionFullPath -Path $Paths.Stage
    foreach ($relativePath in $Required | Where-Object { $_ -ne $EntryPath } | Select-Object -Unique) {
        try { $file = Resolve-RequiredPromotionFile -Paths $Paths -RelativePath $relativePath }
        catch { continue }
        Set-PromotionClaim -Source $file.Source -Destination (Join-SafePromotionPath -Root $stageRoot -RelativePath $relativePath)
    }
}

function Test-HfCachePath {
    param([string] $RelativePath)
    # The publisher excludes .cache/**. Never place required tensor data in a cache directory.
    return $RelativePath -match '(^|[/\\])\.cache([/\\]|$)'
}

function Get-PublishableExternalDataPath {
    param([object] $Item, [string] $GraphRelativeDir)
    if (Test-HfCachePath -RelativePath $Item.SourceRel) {
        return [IO.Path]::Combine($GraphRelativeDir, 'external-weights', [IO.Path]::GetFileName($Item.SourceRel))
    }
    return $Item.SourceRel
}

function Get-ExternalDataLocationCandidates {
    param([object] $Graph, [string] $GraphRelativeDir, [object] $Item)
    # The original location first; then the sidecar's normalized source-pack path expressed
    # from the staged graph (always inside the pack); then numbered names beside it.
    $graphDir = [IO.Path]::Combine($Graph.DestinationRoot, $GraphRelativeDir)
    $publishPath = Get-PublishableExternalDataPath -Item $Item -GraphRelativeDir $GraphRelativeDir
    $normalized = [IO.Path]::GetRelativePath($graphDir, [IO.Path]::Combine($Graph.DestinationRoot, $publishPath)).Replace('\', '/')
    $stem = [IO.Path]::ChangeExtension($normalized, $null).TrimEnd('.')
    $extension = [IO.Path]::GetExtension($normalized)
    return @($Item.Location, $normalized) + @(1..99 | ForEach-Object { "${stem}_$_$extension" })
}

function Resolve-StagedExternalDataLocation {
    param([object] $Graph, [string] $GraphRelativeDir, [object] $Item)
    foreach ($candidate in (Get-ExternalDataLocationCandidates -Graph $Graph -GraphRelativeDir $GraphRelativeDir -Item $Item)) {
        try { $relative = Resolve-PackRelativePath -Root $Graph.DestinationRoot -GraphRelativeDir $GraphRelativeDir -Location $candidate }
        catch { continue }
        if (Test-HfCachePath -RelativePath $relative) { continue }
        $destination = Join-SafePromotionPath -Root $Graph.DestinationRoot -RelativePath $relative
        if (Test-PromotionDestinationAvailable -Source $Item.Source -Destination $destination) {
            return [pscustomobject]@{ Destination = $destination; Location = $candidate }
        }
    }
    throw "No free staged path for external data '$($Item.Location)' of '$($Graph.Source)'."
}

function Update-OnnxExternalDataLocations {
    param([string] $PythonExe, [string] $OnnxPath, [string[]] $Rewrites)
    $probe = Join-Path $PSScriptRoot 'onnx_external_data_probe.py'
    $out = & $PythonExe -I $probe $OnnxPath --rewrite @Rewrites 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to rewrite external-data locations in $OnnxPath (exit $LASTEXITCODE): $out"
    }
}

function Copy-PromotionExternalData {
    param([object] $Graph, [string] $PythonExe)
    $sourceGraphDir = [IO.Path]::GetRelativePath($Graph.SourceRoot, (Split-Path -Parent $Graph.Source))
    $destinationGraphDir = [IO.Path]::GetRelativePath($Graph.DestinationRoot, (Split-Path -Parent $Graph.Destination))
    $rewrites = [System.Collections.Generic.List[string]]::new()
    foreach ($location in (Get-OnnxExternalDataLocations -PythonExe $PythonExe -OnnxPath $Graph.Source)) {
        $sourceRel = Resolve-PackRelativePath -Root $Graph.SourceRoot -GraphRelativeDir $sourceGraphDir -Location $location
        $source = Join-SafePromotionPath -Root $Graph.SourceRoot -RelativePath $sourceRel
        if (-not (Test-Path -LiteralPath $source -PathType Leaf)) {
            throw "External data '$location' referenced by '$($Graph.Source)' was not found in the source pack."
        }
        $item = [pscustomobject]@{ Location = $location; SourceRel = $sourceRel; Source = $source }
        $staged = Resolve-StagedExternalDataLocation -Graph $Graph -GraphRelativeDir $destinationGraphDir -Item $item
        Copy-PromotionFile -Source $source -Destination $staged.Destination
        if ($staged.Location -ne $location) { $rewrites.Add($location); $rewrites.Add($staged.Location) }
    }
    if ($rewrites.Count -gt 0) {
        Update-OnnxExternalDataLocations -PythonExe $PythonExe -OnnxPath $Graph.Destination -Rewrites $rewrites
    }
}

function Resolve-RequiredPromotionFile {
    param([object] $Paths, [string] $RelativePath)
    foreach ($root in @($Paths.Artifact, $Paths.Cache)) {
        $sourceRoot = Resolve-PromotionFullPath -Path $root
        $source = Join-SafePromotionPath -Root $sourceRoot -RelativePath $RelativePath
        if (Test-Path -LiteralPath $source -PathType Leaf) {
            return [pscustomobject]@{ Source = $source; SourceRoot = $sourceRoot }
        }
    }
    throw "Required manifest file '$RelativePath' does not exist in the artifact or model cache."
}

function Copy-PromotionCompanions {
    param([string[]] $Required, [object] $Paths, [string] $EntryPath, [string] $PythonExe)
    $destinationRoot = Resolve-PromotionFullPath -Path $Paths.Stage
    foreach ($relativePath in $Required | Select-Object -Unique) {
        if ($relativePath -eq $EntryPath) { continue }
        $file = Resolve-RequiredPromotionFile -Paths $Paths -RelativePath $relativePath
        $destination = Join-SafePromotionPath -Root $destinationRoot -RelativePath $relativePath
        Copy-PromotionFile -Source $file.Source -Destination $destination
        if ([IO.Path]::GetExtension($relativePath) -ne '.onnx') { continue }

        $graph = [pscustomobject]@{
            Source = $file.Source
            SourceRoot = $file.SourceRoot
            Destination = $destination
            DestinationRoot = $destinationRoot
        }
        Copy-PromotionExternalData -Graph $graph -PythonExe $PythonExe
    }
}

function Invoke-HfVariantPromotion {
    # Reads the script's parameters and resolved model context ($m, $compRel, $resolvedStageRoot,
    # $modelCacheDir, $RepoRoot) from script scope.
    if (-not (Test-Path -LiteralPath $ArtifactDir -PathType Container)) {
        throw "Artifact directory does not exist: $ArtifactDir"
    }

    $ArtifactDir = (Resolve-Path -LiteralPath $ArtifactDir).ProviderPath
    $championOnnx = Resolve-ChampionOnnx -Dir $ArtifactDir -RequestedChampion $ChampionOnnx
    $pythonExe = Get-WinmlPythonPath
    Assert-PromotionPortability -ArtifactDirectory $ArtifactDir -PythonExe $pythonExe

    # Tie the artifact bytes to the commercial-verified model: without run_context
    # provenance an artifact from a different model could be staged under this name.
    $context = Assert-ArtifactProvenance -Dir $ArtifactDir -ExpectedModelId $ModelId -ExpectedComponent $compRel

    if (-not $ShortName) {
        $ShortName = ($ModelId -split '/')[-1].ToLowerInvariant()
    }
    $stageVariant = Resolve-StageVariant -ManifestEntry $m.manifest_entry -RequestedVariant $Variant -PrecisionValue $Precision
    $Variant = [string]$stageVariant.alias
    $primaryEntry = [string]$stageVariant.entry_path
    if (-not $primaryEntry) { throw "Variant '$Variant' has no declared entry path." }
    $downloadFiles = @(Get-ManifestDownloadFiles -ManifestEntry $m.manifest_entry -SelectedVariant $stageVariant) + @($primaryEntry)
    $slotRel = if ($Slot) { ConvertTo-ManifestRelativePath -Path $Slot } else { $compRel }
    $destRel = Resolve-PromotedComponentPath -Component $slotRel -ManifestEntry $m.manifest_entry -SelectedVariant $stageVariant -RequiredFiles $downloadFiles

    Assert-ChampionRecord -Dir $ArtifactDir -Champion $championOnnx -Context $context
    Assert-UnambiguousDestination -Component $compRel -Destination $destRel -SelectedVariant $stageVariant

    # Each promotion owns a fresh directory. Preserve every previous stage and its hashes.
    $promotionDir = Join-Path (Join-Path $resolvedStageRoot 'hf') ([Guid]::NewGuid().ToString('N'))
    $stageDir = Join-Path $promotionDir 'artifact'
    $destOnnx = Join-SafePromotionPath -Root $stageDir -RelativePath $destRel
    $paths = [pscustomobject]@{ Stage = $stageDir; Artifact = $ArtifactDir; Cache = $modelCacheDir }
    Register-PromotionReservations -Paths $paths -Required $downloadFiles -EntryPath $destRel
    Copy-PromotionFile -Source $championOnnx -Destination $destOnnx
    $graph = [pscustomobject]@{ Source = $championOnnx; SourceRoot = $ArtifactDir; Destination = $destOnnx; DestinationRoot = (Resolve-PromotionFullPath -Path $stageDir) }
    Copy-PromotionExternalData -Graph $graph -PythonExe $pythonExe
    Copy-PromotionCompanions -Required $downloadFiles -Paths $paths -EntryPath $destRel -PythonExe $pythonExe
    Assert-PromotionPortability -ArtifactDirectory $stageDir -PythonExe $pythonExe

    $hashes = [ordered]@{}
    foreach ($f in (Get-ChildItem -LiteralPath $stageDir -Recurse -File)) {
        $rel = [System.IO.Path]::GetRelativePath($stageDir, $f.FullName).Replace('\', '/')
        $hashes[$rel] = (Get-FileHash -LiteralPath $f.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    }

    $hashFile = Join-Path $promotionDir "hashes.json"
    [pscustomobject]@{
        model_id    = $ModelId
        repo_id     = "tonythethompson/trackdub-$ShortName-$Variant"
        entry_path  = $destRel
        sha256      = $hashes
    } | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $hashFile -Encoding UTF8

    $publishScript = Join-Path $RepoRoot 'tools\models\Publish-TrackdubPackVariant.ps1'
    $pubArgs = @{
        LocalPath = $stageDir
        ShortName = $ShortName
        Variant   = $Variant
    }
    if (-not $Publish) {
        $pubArgs['DryRun'] = $true
    }
    & $publishScript @pubArgs
    Write-Host "Staged HF variant at: $stageDir"
    Write-Host "Hashes written to:    $hashFile"
}

function Resolve-RecipeInputModel {
    param([string] $ArtifactDirectory, [string] $RequestedChampion, [string] $ComponentPath)
    $request = Get-RecipeChampionRequest -ArtifactDirectory $ArtifactDirectory -RequestedChampion $RequestedChampion
    if (-not $request) {
        return [pscustomobject]@{ path = "`${MODEL_ROOT}/$ComponentPath"; uses_artifact = $false }
    }
    $resolved = Resolve-ExplicitChampion -Dir $ArtifactDirectory -RequestedChampion $request
    # An artifact-backed recipe binds this graph to -ModelId/-Component, so its run and
    # confirmed champion must be the ones requested.
    $context = Assert-ArtifactProvenance -Dir $ArtifactDirectory -ExpectedModelId $ModelId -ExpectedComponent $ComponentPath
    Assert-ChampionRecord -Dir $ArtifactDirectory -Champion $resolved -Context $context
    return [pscustomobject]@{ path = $resolved.Replace([char]92, [char]47); uses_artifact = $true }
}

function Assert-Fp32RecipeInput {
    param([string] $GraphPath, [string] $PythonExe)
    # Olive's fp32 pass here (OnnxPeepholeOptimizer) keeps tensor precision, so an fp32
    # binding is only honest when every weight, input, output and intermediate is fp32 and
    # the graph has no quantization operators.
    if (-not (Test-Path -LiteralPath $GraphPath -PathType Leaf)) {
        throw "Cannot verify that the fp32 recipe input is fp32: '$GraphPath' is not available locally. Download the model (dotnet run --project src/Trackdub.Cli -- models download $ModelId) or pass the champion."
    }
    $probe = Join-Path $PSScriptRoot 'onnx_external_data_probe.py'
    # Only stdout carries findings; Python warnings on stderr must not reject a valid graph.
    $output = @(& $PythonExe -I $probe $GraphPath --precision-report 2>&1)
    $errors = @($output | Where-Object { $_ -is [System.Management.Automation.ErrorRecord] })
    if ($LASTEXITCODE -ne 0) { throw "Failed to read tensor types of '$GraphPath': $($errors -join ' ')" }
    $findings = @($output | Where-Object { $_ -isnot [System.Management.Automation.ErrorRecord] } |
            ForEach-Object { "$_".Trim() } | Where-Object { $_ })
    if ($findings.Count -gt 0) {
        throw "-Precision fp32 needs a plain fp32 input graph, but '$GraphPath' has: $($findings -join ', '). No conversion pass is generated; use the matching -Precision or start from an fp32 graph."
    }
}

function Assert-RecipeInputPrecision {
    param([object] $RecipeInput, [string] $CacheDirectory, [string] $ComponentPath)
    if ($Precision -ne 'fp32') { return }
    $localInput = if ($RecipeInput.uses_artifact) { $RecipeInput.path } else { Join-SafePromotionPath -Root $CacheDirectory -RelativePath $ComponentPath }
    Assert-Fp32RecipeInput -GraphPath $localInput -PythonExe (Get-WinmlPythonPath)
}

function New-RecipePassPlan {
    $passes = [ordered]@{}
    $dataConfigs = @()
    if ($Precision -eq 'fp16') {
        $passes['fp16'] = [ordered]@{
            type                  = 'OnnxFloatToFloat16'
            save_as_external_data = $false
            keep_io_types         = $true
            op_block_list         = @('Pow', 'ReduceMean', 'Add', 'Sqrt', 'Div', 'LayerNormalization', 'SkipLayerNormalization', 'SimplifiedLayerNormalization')
        }
    }
    elseif ($Precision -eq 'int8') {
        # OnnxStaticQuantization requires calibration data_config. Without an explicit
        # -CalibrationDataConfig the generated recipe cannot run, so fail fast instead of
        # emitting a no-op recipe that claims provider_optimization.
        # A model repository is not a calibration dataset, so the data_config is never
        # synthesized here: the caller supplies a complete Olive data_configs entry.
        $calibration = Read-CalibrationDataConfig -Path $CalibrationDataConfig
        $dataConfigs = @($calibration)
        $passes['quantization'] = [ordered]@{
            type                = 'OnnxStaticQuantization'
            precision           = 'int8'
            data_config         = [string]$calibration['name']
            activation_type     = 'uint8'
            weight_type         = 'uint8'
            calibrate_method    = 'MinMax'
            quant_preprocess    = $true
            save_as_external_data = $false
        }
    }
    elseif ($Precision -eq 'fp32') {
        # fp32 keeps the precision; the peephole optimizer is a registered Olive pass that
        # only fuses and cleans up the graph, so the recipe stays executable.
        $passes['fp32'] = [ordered]@{
            type                  = 'OnnxPeepholeOptimizer'
            save_as_external_data = $false
        }
    }
    else {
        throw "Unsupported -Precision '$Precision'. Supported values: fp32, fp16, int8."
    }
    return [pscustomobject]@{ passes = $passes; data_configs = $dataConfigs }
}

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$models = @(Get-TrackdubNonGenerativeModels -RepoRoot $RepoRoot -Wave All -ModelIdFilter @($ModelId))
if ($models.Count -eq 0) {
    throw "Model '$ModelId' is not in Trackdub's non-generative winml-cli scope."
}
$m = $models[0]

# Commercial-use gate: HF promotion only. A local Olive recipe never uploads to HF, so
# research/on-prem recipe generation must not be blocked by this check.
if ($Target -eq 'HfVariant' -and -not $m.commercial_use_verified) {
    throw "Model '$ModelId' does not have commercial_use_verified=true in bundled-models.manifest.json."
}

$compRel = ConvertTo-ManifestRelativePath -Path $(if ($Component) { $Component } else { $m.benchmark_entry })
$resolvedStageRoot = if ([System.IO.Path]::IsPathRooted($StageRoot)) { $StageRoot } else { Join-Path $RepoRoot $StageRoot }
$modelCacheDir = Resolve-PromotionFullPath -Path $m.cache_dir

if ($Target -eq 'HfVariant') {
    Invoke-HfVariantPromotion
    return
}

# Target -eq 'OliveRecipe'
# This branch uses $ArtifactDir when it contains a champion; otherwise it generates a
# source-model recipe template (${MODEL_ROOT}/<component>) and says so. It never silently
# ignores a nonexistent artifact directory.
$recipeInput = Resolve-RecipeInputModel -ArtifactDirectory $ArtifactDir -RequestedChampion $ChampionOnnx -ComponentPath $compRel
Assert-RecipeInputPrecision -RecipeInput $recipeInput -CacheDirectory $modelCacheDir -ComponentPath $compRel
$recipeModelPath = $recipeInput.path
$recipeUsesArtifact = $recipeInput.uses_artifact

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

$recipePasses = New-RecipePassPlan
$passes = $recipePasses.passes
$dataConfigs = $recipePasses.data_configs

$recipeObj = [ordered]@{
    input_model = [ordered]@{
        type       = 'OnnxModel'
        model_path = $recipeModelPath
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
if ($dataConfigs.Count -gt 0) {
    $recipeObj['data_configs'] = $dataConfigs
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
if ($Precision -eq 'int8') { $bindingSnippet['requires_calibration_data'] = $true }
$snippetPath = Join-Path (Split-Path -Parent $destRecipe) "${compSlug}_${ExecutionProvider}_${Precision}.binding.json"
$bindingSnippet | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $snippetPath -Encoding UTF8

Write-Host "Generated Olive recipe:  $destRecipe"
Write-Host "Manifest binding snippet: $snippetPath"
if ($recipeUsesArtifact) {
    Write-Host "Recipe input model: local champion artifact ($recipeModelPath)"
}
else {
    Write-Host "Recipe input model: source-model template (`${MODEL_ROOT}/$compRel); no champion.onnx found under $ArtifactDir."
}
