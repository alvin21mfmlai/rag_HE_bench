#!/bin/bash
#SBATCH --job-name=crag-l2-component
#SBATCH --output=results/slurm/%x-%j.out
#SBATCH --error=results/slurm/%x-%j.err
#SBATCH --partition=cpu            # adjust to your site's CPU partition
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24         # component benchmarks are single-node, OMP-parallel
#SBATCH --mem=64G                  # generation blocks allocate larger packed ciphertexts
#SBATCH --time=06:00:00
# Resources: Level 2 composes kernels into full RAG components (similarity, top-k, context
# assembly, generation block, token control) across the comparison designs. Heavier than
# Level 1 (CKKS generation blocks + TFHE PBS-heavy control); budget ~6h on a CPU node for
# the real backends, minutes for cost-model.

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

# --- 3. Run the level --------------------------------------------------------------------
BACKEND="${CRAG_BACKEND:-openfhe}"
OUT="${CRAG_OUT:-results}"

if [ -f experiments/run_level2.py ]; then
    python experiments/run_level2.py --backend "${BACKEND}" --out "${OUT}"
else
    crag-bench run --level component --backend "${BACKEND}" --out "${OUT}"
fi
