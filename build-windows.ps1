# Builds ncview-rs on Windows with HDF5 and netCDF compiled from source (static feature).
# Usage: .\build-windows.ps1 [-Debug]
param([switch]$Debug)

$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
    $cmakeDir = 'C:\Program Files\CMake\bin'
    if (Test-Path $cmakeDir) {
        $env:Path += ";$cmakeDir"
    } else {
        Write-Error 'cmake not found. Install it with: winget install -e --id Kitware.CMake'
    }
}

$cargoArgs = @('build', '--features', 'static')
if (-not $Debug) { $cargoArgs += '--release' }

cargo @cargoArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$profileDir = if ($Debug) { 'debug' } else { 'release' }
Write-Host "Built: $PSScriptRoot\target\$profileDir\ncview-rs.exe"
