#!/bin/bash
#SBATCH --job-name=crag-l4-large
#SBATCH --output=results/slurm/%x-%j.out
#SBATCH --error=results/slurm/%x-%j.err
#SBATCH --partition=cpu            # adjust to your site's CPU partition
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G                 # measured-basis components at sampled sizes + scaling
#SBATCH --time=08:00:00
# Resources: Level 4 MEASURES each component once at a tractable sampled workload, then
# ANALYTICALLY SCALES the measured costs to the large target workloads (|D| up to 1e6, d up
# to 1536, L_max up to 512). The measured basis is cheap; the scaling is analytical, so the
# wall-clock here is dominated by the sampled component measurements -- ~8h is generous.
# The extrapolated records are tagged is_extrapolated=True and the measured basis is kept
# separately (extra["measured_basis"]), so measured and extrapolated numbers never mix.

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

if [ -f experiments/run_level4.py ]; then
    python experiments/run_level4.py --backend "${BACKEND}" --out "${OUT}"
else
    crag-bench run --level large --backend "${BACKEND}" --out "${OUT}"
fi
