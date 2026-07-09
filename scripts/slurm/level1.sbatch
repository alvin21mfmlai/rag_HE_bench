#!/bin/bash
#SBATCH --job-name=crag-l1-kernel
#SBATCH --output=results/slurm/%x-%j.out
#SBATCH --error=results/slurm/%x-%j.err
#SBATCH --partition=cpu            # adjust to your site's CPU partition
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24         # Level 1 kernels are single-node CPU; OMP-parallel BLAS/FHE
#SBATCH --mem=32G                  # kernels are light; 32G is generous
#SBATCH --time=02:00:00
# Resources: Level 1 measures isolated encrypted operators (CKKS dot/rotate/rescale/mul/
# bootstrap, TFHE compare/PBS/argmax/mux, CKKS<->TFHE conversion). It is the cheapest rung
# -- a couple of hours on one CPU node with the real backends is ample; the cost-model
# backend finishes in minutes.

set -euo pipefail

# --- 1. Software environment -------------------------------------------------------------
# Load a Python module providing >=3.10 (3.10-3.12 give the widest real-backend wheels).
module load python/3.11 2>/dev/null || module load python 2>/dev/null || true

# Activate the project venv (created by scripts/setup_env.sh). Override with $CRAG_VENV.
PROJECT_ROOT="${CRAG_PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"
VENV="${CRAG_VENV:-${PROJECT_ROOT}/.venv}"
# shellcheck disable=SC1091
source "${VENV}/bin/activate"
cd "${PROJECT_ROOT}"

# --- 2. Thread pinning (deterministic, reproducible timing) ------------------------------
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-24}"
export OPENBLAS_NUM_THREADS="${OMP_NUM_THREADS}"
export MKL_NUM_THREADS="${OMP_NUM_THREADS}"
export OMP_PLACES=cores
export OMP_PROC_BIND=close

mkdir -p results/slurm

# --- 3. Run the level --------------------------------------------------------------------
# BACKEND: openfhe on Linux gives real CKKS + TFHE; override with e.g. CRAG_BACKEND=cost_model.
BACKEND="${CRAG_BACKEND:-openfhe}"
OUT="${CRAG_OUT:-results}"

# Prefer a project-provided experiments/run_level1.py if present (a thin wrapper a site may
# customize); otherwise fall back to the canonical crag-bench CLI entry point.
if [ -f experiments/run_level1.py ]; then
    python experiments/run_level1.py --backend "${BACKEND}" --out "${OUT}"
else
    crag-bench run --level kernel --backend "${BACKEND}" --out "${OUT}"
fi
