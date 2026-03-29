param(
    [switch]$SaveArtifacts,
    [switch]$LoadArtifacts,
    [int]$Samples = 5
)

$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $scriptDir

$argsList = @("demo.py", "--samples", $Samples.ToString())

if ($SaveArtifacts) {
    $argsList += "--save-artifacts"
}

if ($LoadArtifacts) {
    $argsList += "--load-artifacts"
}

python @argsList
