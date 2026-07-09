#!/usr/bin/env bash
#
# Set up a Python virtual environment for crag_bench (Linux / macOS / WSL).
#
# Creates a venv, installs the lightweight core (requirements.txt) and then the optional
# real-FHE / dataset stack (requirements-fhe.txt), and installs crag_bench in editable
# mode. The core install is enough for the always-available cost-model and numpy paths.
#
# On Linux/WSL this ALSO sets up the real-TFHE (Zama Concrete) path, which Windows cannot
# run natively:
#
#     sudo apt install -y python3-pip
#     pip install concrete-python
#
# OpenFHE (real CKKS + binFHE/TFHE from a single library) is likewise a Linux/HPC path;
# install it with `pip install "openfhe>=1.5.0"` (or build from source on an HPC cluster).
#
# Usage:
#     bash scripts/setup_env.sh                 # core + optional FHE/data + Concrete (Linux)
#     VENV_DIR=.venv PYTHON=python3 bash scripts/setup_env.sh
#     SKIP_FHE=1 bash scripts/setup_env.sh      # core only
#     WITH_CONCRETE=0 bash scripts/setup_env.sh # skip the Concrete install attempt

set -euo pipefail

VENV_DIR="${VENV_DIR:-.venv}"
PYTHON="${PYTHON:-python3}"
SKIP_FHE="${SKIP_FHE:-0}"
WITH_CONCRETE="${WITH_CONCRETE:-1}"

# Resolve the project root (parent of this scripts/ directory) and work from there.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"
echo "Project root: ${PROJECT_ROOT}"

# 1. Create the virtual environment if it does not already exist.
if [ ! -d "${VENV_DIR}" ]; then
    echo "Creating virtual environment in '${VENV_DIR}' ..."
    "${PYTHON}" -m venv "${VENV_DIR}"
else
    echo "Reusing existing virtual environment in '${VENV_DIR}'."
fi

# 2. Resolve the venv's Python (call it directly; no activation needed).
VENV_PY="${VENV_DIR}/bin/python"
if [ ! -x "${VENV_PY}" ]; then
    echo "ERROR: venv python not found at '${VENV_PY}' -- venv creation may have failed." >&2
    exit 1
fi

# 3. Upgrade pip tooling.
echo "Upgrading pip / setuptools / wheel ..."
"${VENV_PY}" -m pip install --upgrade pip setuptools wheel

# 4. Core dependencies (cost-model + numpy paths run with just these).
echo "Installing core requirements (requirements.txt) ..."
"${VENV_PY}" -m pip install -r "${PROJECT_ROOT}/requirements.txt"

# 5. Optional real-FHE + dataset/embedding stack (platform-guarded lines self-skip).
if [ "${SKIP_FHE}" != "1" ]; then
    echo "Installing optional FHE / dataset requirements (requirements-fhe.txt) ..."
    # Do not abort the whole setup if a single optional wheel is unavailable.
    "${VENV_PY}" -m pip install -r "${PROJECT_ROOT}/requirements-fhe.txt" || \
        echo "WARNING: some optional FHE/data packages failed; core paths still work."
else
    echo "Skipping optional FHE / dataset requirements (SKIP_FHE=1)."
fi

# 6. Real TFHE via Zama Concrete -- Linux / WSL only (the path Windows cannot run).
OS_NAME="$(uname -s 2>/dev/null || echo unknown)"
if [ "${WITH_CONCRETE}" = "1" ] && [ "${OS_NAME}" = "Linux" ]; then
    echo "Linux detected: setting up the real-TFHE (Concrete) path ..."
    echo "  (WSL one-liner equivalent:  sudo apt install python3-pip; pip install concrete-python)"
    "${VENV_PY}" -m pip install "concrete-python>=2.0" || \
        echo "WARNING: concrete-python install failed; real TFHE will be unavailable (cost-model TFHE still works)."
else
    if [ "${OS_NAME}" != "Linux" ]; then
        echo "Non-Linux host (${OS_NAME}): skipping Concrete (real TFHE is Linux/WSL only)."
    fi
fi

# 7. Editable install of crag_bench (provides the `crag-bench` console script).
echo "Installing crag_bench (editable) ..."
"${VENV_PY}" -m pip install -e "${PROJECT_ROOT}"

# 8. Smoke check: import + backend probe.
echo ""
echo "Verifying installation ..."
"${VENV_PY}" -c "import crag_bench; print('crag_bench', crag_bench.__version__, 'imported OK')"
"${VENV_PY}" -m crag_bench.runner.cli probe

echo ""
echo "Done. Activate the environment with:"
echo "    source ${VENV_DIR}/bin/activate"
echo ""
echo "Real backends on Linux/HPC:"
echo "  - OpenFHE (real CKKS + binFHE/TFHE):  pip install \"openfhe>=1.5.0\""
echo "  - Concrete (real TFHE):               pip install concrete-python   (installed above on Linux)"
echo "Then re-run:  crag-bench probe"
