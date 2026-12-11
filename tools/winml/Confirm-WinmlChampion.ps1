#Requires -Version 7.0
<#
.SYNOPSIS
    Record which graph is the confirmed champion of a WinML auto-optimize run.

.DESCRIPTION
    run_context.json from Invoke-AutoOptimizeRun.ps1 records the baseline graph, which an
    optimized champion never matches. Once the auto-optimize loop has produced and verified a
    champion, run this script to write champion_record.json beside run_context.json with the
    run's model and component, the champion's relative path and SHA-256, and the path and
    SHA-256 of every external-data file the champion references.
    Promote-WinmlArtifact.ps1 refuses to stage or bind a champion that does not match it.

.PARAMETER ArtifactDir
    The auto-optimize run directory that holds run_context.json.

.PARAMETER ChampionOnnx
    The champion graph, relative to ArtifactDir or absolute inside it. Default: champion.onnx.

.EXAMPLE
    .\tools\winml\Confirm-WinmlChampion.ps1 -ArtifactDir build/winml-autoopt/<model>/<ep>/<run>
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)] [string] $ArtifactDir,
    [string] $ChampionOnnx = 'champion.onnx'
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

. (Join-Path $PSScriptRoot 'WinmlCommon.ps1')

function Resolve-ChampionPath {
    param([string] $Root, [string] $Requested)
    $candidate = [IO.Path]::GetFullPath([IO.Path]::Combine($Root, $Requested))
    $relative = [IO.Path]::GetRelativePath($Root, $candidate)
    if ($relative.StartsWith('..') -or [IO.Path]::IsPathRooted($relative)) {
        throw "The champion must be inside $Root."
    }
    if (-not (Test-Path -LiteralPath $candidate -PathType Leaf) -or [IO.Path]::GetExtension($candidate) -ne '.onnx') {
        throw "Champion ONNX not found: $candidate."
    }
    return [pscustomobject]@{ Full = $candidate; Relative = $relative.Replace('\', '/') }
}

$root = (Resolve-Path -LiteralPath $ArtifactDir).ProviderPath
$contextPath = Join-Path $root 'run_context.json'
if (-not (Test-Path -LiteralPath $contextPath -PathType Leaf)) {
    throw "No run_context.json under $root. Stage the run with Invoke-AutoOptimizeRun.ps1 first."
}
$context = Get-Content -LiteralPath $contextPath -Raw | ConvertFrom-Json
$champion = Resolve-ChampionPath -Root $root -Requested $ChampionOnnx

$record = [ordered]@{
    model_id      = $context.model_id
    component     = $context.component
    champion      = $champion.Relative
    sha256        = (Get-FileHash -LiteralPath $champion.Full -Algorithm SHA256).Hash.ToLowerInvariant()
    sidecars      = @(Get-WinmlChampionSidecars -Root $root -Champion $champion.Full -PythonExe (Get-WinmlPythonPath))
    confirmed_utc = (Get-Date).ToUniversalTime().ToString('o')
}
$record | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $root 'champion_record.json') -Encoding UTF8
Write-Host "Confirmed $($champion.Relative) for $($record.model_id) / $($record.component) (sha256 $($record.sha256))."
