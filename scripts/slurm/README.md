# HPC / Slurm templates

Slurm batch templates for running the `crag_bench` ladder on an HPC cluster. They are
**templates** — adjust `--partition`, `--account`, walltime, and the `module load` line to
your site before submitting.

## Files

| Script | Level | Default walltime / mem |
| --- | --- | --- |
| `level1.sbatch` | Level 1 — kernels | 2h / 32G |
| `level2.sbatch` | Level 2 — components | 6h / 64G |
| `level3.sbatch` | Level 3 — small end-to-end RAG | 12h / 96G |
| `level4.sbatch` | Level 4 — large (measured basis + analytical scaling) | 8h / 128G |
| `run_all.sbatch` | all four levels + report, in one job | 24h / 128G |

## What every script does

1. `module load python/3.11` (best-effort; falls back to `module load python`).
2. Activates the project venv (`$CRAG_VENV`, default `<submit dir>/.venv`, created by
   `scripts/setup_env.sh`).
3. Pins OpenMP / BLAS threads to `$SLURM_CPUS_PER_TASK` for deterministic, reproducible
   timing (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `OMP_PLACES`,
   `OMP_PROC_BIND`).
4. Runs the level via `experiments/run_levelN.py` if a site provides one, else the
   canonical `crag-bench run --level ...` CLI.

## Configuration via environment variables

| Variable | Default | Meaning |
| --- | --- | --- |
| `CRAG_VENV` | `<submit>/.venv` | virtualenv to activate |
| `CRAG_PROJECT_ROOT` | `$SLURM_SUBMIT_DIR` | project root |
| `CRAG_BACKEND` | `openfhe` | backend (`openfhe` = real CKKS+TFHE on Linux; `cost_model` for a fast reproducible pass) |
| `CRAG_OUT` | `results` | output directory |
| `CRAG_DATASETS` | `synthetic,scifact,nfcorpus` | datasets for Level 3 |

## Submitting

```bash
# Single level:
sbatch scripts/slurm/level1.sbatch

# Override the backend / output:
CRAG_BACKEND=cost_model CRAG_OUT=results/cm sbatch scripts/slurm/level2.sbatch

# Whole ladder + report in one job:
sbatch scripts/slurm/run_all.sbatch

# Or chain the levels as dependent jobs (each starts after the previous succeeds):
j1=$(sbatch --parsable scripts/slurm/level1.sbatch)
j2=$(sbatch --parsable --dependency=afterok:$j1 scripts/slurm/level2.sbatch)
j3=$(sbatch --parsable --dependency=afterok:$j2 scripts/slurm/level3.sbatch)
sbatch          --dependency=afterok:$j3 scripts/slurm/level4.sbatch
```

## Notes

- **OpenFHE** (real CKKS + binFHE/TFHE) is the recommended HPC backend; build it against
  the cluster toolchain if wheels are unavailable, then confirm with `crag-bench probe`.
- Many compute nodes have **no outbound network**. Pre-fetch datasets on a login node with
  `python scripts/download_datasets.py --datasets ... --embed` (offline-safe; falls back to
  synthetic) so the compute jobs read only from cache.
- Logs land in `results/slurm/<job>-<id>.{out,err}` (the scripts `mkdir -p` it).
