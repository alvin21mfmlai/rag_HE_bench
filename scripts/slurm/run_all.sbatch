#!/bin/bash
#SBATCH --job-name=crag-run-all
#SBATCH --output=results/slurm/%x-%j.out
#SBATCH --error=results/slurm/%x-%j.err
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --time=24:00:00
# Orchestrator: run all four ladder levels back-to-back in ONE job, then aggregate the
# results into the paper's LaTeX tables + figures. For a parallel fan-out across separate
# jobs instead, submit the per-level scripts with a dependency chain (see the README in
# this directory) rather than this single long job.
#
# Resources: sized for the heaviest rung (Level 4); the 24h walltime covers the full ladder
# with the real backends. Use CRAG_BACKEND=cost_model for a fast, always-reproducible pass.

set -euo pipefail

# --- 1. Software environment -------------------------------------------------------------
module load python/3.11 2>/dev/null || module load python 2>/dev/null || true

PROJECT_ROOT="${CRAG_PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"
VENV="${CRAG_VENV:-${PROJECT_ROOT}/.venv}"
# shellcheck disable=SC1091
source "${VENV}/bin/activate"
cd "${PROJECT_ROOT}"

# --- 2. Thread pinning -------------------------------------------------------------------
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-24}"
export OPENBLAS_NUM_THREADS="${OMP_NUM_THREADS}"
export MKL_NUM_THREADS="${OMP_NUM_THREADS}"
export OMP_PLACES=cores
export OMP_PROC_BIND=close

mkdir -p results/slurm

BACKEND="${CRAG_BACKEND:-openfhe}"
OUT="${CRAG_OUT:-results}"
DATASETS="${CRAG_DATASETS:-synthetic,scifact,nfcorpus}"

# --- 3. Pre-fetch datasets (offline-safe) ------------------------------------------------
python scripts/download_datasets.py --datasets "${DATASETS}" --max-docs 2000 --embed || true

# --- 4. Run the full ladder --------------------------------------------------------------
echo "=== Level 1: kernel ==="
crag-bench run --level kernel    --backend "${BACKEND}" --out "${OUT}"
echo "=== Level 2: component ==="
crag-bench run --level component --backend "${BACKEND}" --out "${OUT}"
echo "=== Level 3: small e2e ==="
crag-bench run --level e2e       --backend "${BACKEND}" --datasets "${DATASETS}" --out "${OUT}"
echo "=== Level 4: large ==="
crag-bench run --level large     --backend "${BACKEND}" --out "${OUT}"

# --- 5. Aggregate -> LaTeX tables + figures ----------------------------------------------
echo "=== Report ==="
crag-bench report --results "${OUT}" --out "${OUT}/report"

echo "All levels complete. Report written to ${OUT}/report"
