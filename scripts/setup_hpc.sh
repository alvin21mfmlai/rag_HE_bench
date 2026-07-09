#!/usr/bin/env bash
# ----------------------------------------------------------------------------------------
# Set up a Linux (Ubuntu 22.04/24.04) VM for REAL-FHE crag_bench runs.
#
# On Linux (unlike Windows/Py3.13) the real FHE wheels work:
#   * openfhe          -> real CKKS (with bootstrapping) + binFHE/TFHE + CKKS<->TFHE switching
#   * concrete-python  -> real TFHE (Zama)
#
# Usage:   bash scripts/setup_hpc.sh           # from the repo root
#          source .venv/bin/activate           # afterwards, to use it
# ----------------------------------------------------------------------------------------
set -euo pipefail

echo "== system packages =="
sudo apt-get update -qq
sudo apt-get install -y -qq python3 python3-venv python3-pip build-essential git cmake

echo "== virtualenv =="
python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip wheel

echo "== core suite (cost-model path) =="
python -m pip install -e .

echo "== real FHE backends =="
# OpenFHE (CKKS + binFHE/TFHE). If no wheel matches this Python, build openfhe-python from
# source per https://github.com/openfheorg/openfhe-python (needs the OpenFHE C++ lib first).
python -m pip install openfhe || echo "[warn] 'pip install openfhe' failed -- build from source (see openfhe-python README)."
# Concrete (real TFHE, Linux only).
python -m pip install concrete-python || echo "[warn] 'pip install concrete-python' failed."

echo "== embeddings + real retrieval datasets =="
python -m pip install -r requirements-fhe.txt || true

echo "== verify =="
python - <<'PY'
import importlib
for m in ("openfhe", "concrete.fhe", "tenseal", "sentence_transformers"):
    try:
        importlib.import_module(m); print(f"  OK   {m}")
    except Exception as e:
        print(f"  MISS {m}: {type(e).__name__}")
PY
python -m crag_bench.runner.cli probe || true

echo ""
echo "Setup done. Next:  source .venv/bin/activate  &&  see docs/HPC_PLAN.md"
