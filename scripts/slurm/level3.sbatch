#!/bin/bash
#SBATCH --job-name=crag-l3-e2e
#SBATCH --output=results/slurm/%x-%j.out
#SBATCH --error=results/slurm/%x-%j.err
#SBATCH --partition=cpu            # adjust to your site's CPU partition
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G                  # bounded end-to-end RAG holds corpus embeddings + ct state
#SBATCH --time=12:00:00
# Resources: Level 3 runs the bounded end-to-end ConfidentialRAGPipeline over real corpora
# (BEIR / MS MARCO / NQ) for each design. It is dominated by the encrypted generation block
# and the full six-stage schedule; budget up to ~12h on a CPU node with the real backends.
# Pre-fetch datasets first (see below) so compute nodes need no network.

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

# --- 3. Datasets -------------------------------------------------------------------------
# Many HPC compute nodes have no outbound network. Pre-fetch + cache on a login node, OR
# run this here from a node that does (it is offline-safe and falls back to synthetic).
DATASETS="${CRAG_DATASETS:-synthetic,scifact,nfcorpus}"
python scripts/download_datasets.py --datasets "${DATASETS}" --max-docs 2000 --embed || true

# --- 4. Run the level --------------------------------------------------------------------
BACKEND="${CRAG_BACKEND:-openfhe}"
OUT="${CRAG_OUT:-results}"

if [ -f experiments/run_level3.py ]; then
    python experiments/run_level3.py --backend "${BACKEND}" --datasets "${DATASETS}" --out "${OUT}"
else
    crag-bench run --level e2e --backend "${BACKEND}" --datasets "${DATASETS}" --out "${OUT}"
fi
