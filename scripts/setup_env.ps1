<#
.SYNOPSIS
    Set up a Python virtual environment for crag_bench (Windows / PowerShell).

.DESCRIPTION
    Creates a venv, installs the lightweight core (requirements.txt) and then the
    optional real-FHE / dataset stack (requirements-fhe.txt), and installs crag_bench in
    editable mode. The core install is enough for the always-available cost-model and
    numpy-emulation paths; the FHE extras add real CKKS (TenSEAL) and the dataset /
    embedding stacks. Real TFHE (Concrete) and real binFHE (OpenFHE) are Linux/WSL-only
    -- use scripts/setup_env.sh under WSL for those (see the note printed at the end).

.PARAMETER VenvDir
    Directory for the virtual environment (default: .venv).

.PARAMETER Python
    Python launcher / executable to use (default: python).

.PARAMETER SkipFhe
    Skip the optional requirements-fhe.txt install (core only).

.EXAMPLE
    pwsh scripts/setup_env.ps1
    pwsh scripts/setup_env.ps1 -VenvDir .venv -Python python -SkipFhe
#>
[CmdletBinding()]
param(
    [string]$VenvDir = ".venv",
    [string]$Python = "python",
    [switch]$SkipFhe
)

$ErrorActionPreference = "Stop"

# Resolve the project root (parent of this scripts/ directory) and work from there.
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $ScriptDir
Set-Location $ProjectRoot
Write-Host "Project root: $ProjectRoot"

# 1. Create the virtual environment if it does not already exist.
if (-not (Test-Path $VenvDir)) {
    Write-Host "Creating virtual environment in '$VenvDir' ..."
    & $Python -m venv $VenvDir
} else {
    Write-Host "Reusing existing virtual environment in '$VenvDir'."
}

# 2. Resolve the venv's Python (avoid activation-policy issues by calling it directly).
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    throw "venv python not found at '$VenvPython' -- venv creation may have failed."
}

# 3. Upgrade pip tooling.
Write-Host "Upgrading pip / setuptools / wheel ..."
& $VenvPython -m pip install --upgrade pip setuptools wheel

# 4. Core dependencies (cost-model + numpy paths run with just these).
Write-Host "Installing core requirements (requirements.txt) ..."
& $VenvPython -m pip install -r (Join-Path $ProjectRoot "requirements.txt")

# 5. Optional real-FHE + dataset/embedding stack.
if (-not $SkipFhe) {
    Write-Host "Installing optional FHE / dataset requirements (requirements-fhe.txt) ..."
    Write-Host "  (TenSEAL real CKKS installs on Windows; OpenFHE/Concrete are Linux/WSL-only"
    Write-Host "   and their lines are platform-guarded, so they are skipped here.)"
    # Do not abort the whole setup if an optional, platform-guarded wheel is unavailable.
    try {
        & $VenvPython -m pip install -r (Join-Path $ProjectRoot "requirements-fhe.txt")
    } catch {
        Write-Warning "Some optional FHE/data packages failed to install: $($_.Exception.Message)"
        Write-Warning "The core cost-model / numpy paths still work; real backends are optional."
    }
} else {
    Write-Host "Skipping optional FHE / dataset requirements (-SkipFhe)."
}

# 6. Editable install of crag_bench (provides the `crag-bench` console script).
Write-Host "Installing crag_bench (editable) ..."
& $VenvPython -m pip install -e $ProjectRoot

# 7. Smoke check: import + backend probe.
Write-Host ""
Write-Host "Verifying installation ..."
& $VenvPython -c "import crag_bench; print('crag_bench', crag_bench.__version__, 'imported OK')"
& $VenvPython -m crag_bench.runner.cli probe

Write-Host ""
Write-Host "Done. Activate the environment with:"
Write-Host "    .\$VenvDir\Scripts\Activate.ps1"
Write-Host ""
Write-Host "Real CKKS on Windows uses TenSEAL (backend: tenseal)."
Write-Host "Real TFHE (Concrete) and real binFHE/TFHE (OpenFHE) are Linux/WSL-only:"
Write-Host "  open a WSL Ubuntu shell and run  bash scripts/setup_env.sh"
Write-Host "  (one-liner for Concrete:  sudo apt install python3-pip; pip install concrete-python)"
