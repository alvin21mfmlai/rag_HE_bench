# Reproducibility

This document gives the exact environment, seeds, and per-table/figure recipes to
reproduce the results in *"Stage-Aware CKKS/TFHE Co-Design and Benchmarking for
Confidential RAG Inference"* (ACNS 2027). The cost-model and numpy-emulation paths
reproduce on any platform with the lightweight core; **real measured FHE numbers** (the
`is_real_fhe=True` records) require the optional backends below.

---

## 1. Environment

### Reference environment (cost-model + numpy + real CKKS via TenSEAL)

- **OS:** Windows 11 (the suite is developed and tested on Windows).
- **Python:** 3.13 (the suite supports `>=3.10`).
- **Cores:** 24-core CPU (the reference machine); set thread counts deterministically
  (see §4) for stable timing.
- **Core deps:** `requirements.txt` (numpy, scipy, pandas, pyyaml, matplotlib, tqdm,
  rich, tabulate, scikit-learn, seaborn, pytest).
- **Real CKKS:** `tenseal` (Windows wheels available; verified with TenSEAL 0.3.16 on
  Python 3.13).

### Full real-FHE environment (real CKKS **and** real TFHE)

Real **TFHE** (Concrete) and real **binFHE** (OpenFHE) are Linux-only. For the complete
set of measured numbers use a Linux host or an HPC cluster:

- **OS:** Linux (x86-64) — or Windows + **WSL2 (Ubuntu)** for the TFHE path.
- **Python:** 3.10–3.12 recommended for the widest real-backend wheel coverage.
- **Real CKKS + TFHE:** `openfhe>=1.5.0` (provides both CKKS and binFHE/TFHE).
- **Real TFHE alternative:** `concrete-python>=2.0` (Zama Concrete).

Capture the environment of any run with:

```bash
crag-bench probe          # availability + python/platform/lib versions
```

Every `MeasurementRecord` already embeds `capture_env()` output (python version,
platform, CPU count, numpy/scipy/tenseal/openfhe/torch/sentence-transformers versions,
and the FHE-availability probe) plus the run `seed`, so each record is self-describing
for provenance.

---

## 2. Seeds

All randomness flows through `crag_bench.utils.seed`:

- `set_global_seed(seed)` seeds stdlib `random`, numpy, and torch (when present), and
  sets `PYTHONHASHSEED`.
- `rng(seed)` returns a numpy `Generator` for local, reproducible randomness.

Defaults (`RunControl`): `seed=1234`, `repeats=5`, `warmup=1`. The runner calls
`set_global_seed(config.control.seed)` before dispatch, so a given config is
deterministic. Synthetic datasets, embedding fallbacks, and the per-component synthetic
score vectors are all functions of the seed only.

To reproduce with a specific seed, set it in the YAML config (`control.seed`) or accept
the default. Timing is reported as **median over `repeats` after `warmup`** with IQR, the
robust choice for FHE microbenchmarks.

---

## 3. Reproducing each table / figure

First produce records for every level, then aggregate. The cost-model backend is
recommended for the full ladder because it is always available and deterministic; swap in
`--backend tenseal` (Windows) or `--backend openfhe` (Linux) to populate the measured
(`is_real_fhe`) rows.

```bash
# Level 1-4 records (cost-model; always reproducible).
crag-bench run --level kernel    --backend cost_model --out results
crag-bench run --level component --backend cost_model --out results
crag-bench run --level e2e       --backend cost_model --datasets synthetic --out results
crag-bench run --level large     --backend cost_model --out results

# Real measured CKKS rows (Windows / Linux):  re-run levels 1-3 with a real backend.
crag-bench run --level kernel    --backend tenseal --out results     # Windows: real CKKS
crag-bench run --level kernel    --backend openfhe --out results     # Linux: real CKKS + TFHE

# Aggregate into the paper's LaTeX tables + figures.
crag-bench report --results results --out results/report
```

Artifact-to-source map:

| Paper artifact | How to regenerate | Source function |
| --- | --- | --- |
| **Operator map** (Table 1) | static table from the design presets | `reporting.tables.operator_map_table()` |
| **Reporting template** (Table 2) | static template | `reporting.tables.benchmark_template_table()` |
| **Per-level results tables** | `crag-bench report` → `table_<level>.tex` | `reporting.tables.results_table(df, level)` |
| **Design comparison table** | `crag-bench report` → `table_design_comparison.tex` | `reporting.tables.design_comparison_table(df)` |
| **Scaling curves** (latency vs. |D|) | `crag-bench report` → `scaling_curves.{pdf,png}` | `reporting.figures.scaling_curves(df, x="wl_D")` |
| **Break-even plot** | call directly on the aggregated DataFrame | `reporting.figures.breakeven_plot(...)` |
| **Latency–utility Pareto** | call directly | `reporting.figures.pareto_latency_utility(df, ...)` |
| **Per-stage breakdown** | call directly on one record | `reporting.figures.per_stage_breakdown(record, ...)` |
| **Conversion overhead** | call directly | `reporting.figures.conversion_overhead(df, ...)` |

Figures are saved as both `.pdf` and `.png` at 300 dpi (matplotlib `Agg` backend) under
`results/figures/`. Tables are LaTeX strings with `_` escaped, matching the paper's
`tabular` style.

> **MEASURED vs MODELED vs EXTRAPOLATED.** When filling a paper table, read the record
> tags: `is_real_fhe` (measured), `crypto.modeled` (cost model), `is_extrapolated`
> (Level-4 analytical scaling). The `summary.json` headline counts
> (`n_real_fhe` / `n_modeled` / `n_extrapolated`) tell you the composition of any run.
> Never present a modeled or extrapolated latency as a measured one.

### HPC reproduction

Slurm templates under `scripts/slurm/` run each level (and `run_all.sbatch`) on a
cluster: they load a Python module, activate the venv, pin OpenMP threads, and invoke the
level runs. See `scripts/slurm/` for resource comments and adjust the partition / account
to your site.

---

## 4. One-line WSL setup for real TFHE (Zama Concrete)

Real **TFHE** measurements (the `concrete` backend) run on Linux or Windows + WSL2. From
an Ubuntu WSL shell:

```bash
sudo apt install -y python3-pip && pip install concrete-python
```

Then, inside the project venv on WSL:

```bash
pip install -r requirements.txt && pip install -e .
crag-bench probe                                   # "concrete": true
crag-bench run --level kernel --backend concrete --out results   # real TFHE rows
```

`scripts/setup_env.sh` documents and (on Linux) attempts this Concrete path
automatically.

---

## 5. OpenFHE on Linux / HPC (real CKKS + binFHE/TFHE)

`openfhe` provides **both** schemes from a single library and is the recommended path for
a fully real end-to-end run on Linux/HPC:

```bash
pip install -r requirements.txt && pip install -e .
pip install "openfhe>=1.5.0"        # or: pip install -e ".[fhe]"
python -c "import openfhe; from openfhe.openfhe import *"   # native extension loads
crag-bench probe                                            # "openfhe": true
crag-bench run --level component --backend openfhe --out results
```

If the native extension cannot load (`from openfhe.openfhe import *` fails), the
`OpenFHECKKS` / `OpenFHETFHE` constructors raise a clear `ImportError` and the registry
**degrades to numpy emulation / cost-model TFHE** — the run still completes and is tagged
as modeled, never silently mislabeled as real. Build OpenFHE from source against your
cluster's compiler/toolchain when wheels are unavailable, then re-run `crag-bench probe`
to confirm availability.

---

## 6. Offline reproducibility

The entire ladder runs **offline**. Real corpora (BEIR / MS MARCO / NQ) and dense
embeddings are optional: when `ir_datasets` / HF `datasets` / `sentence-transformers`
are absent or there is no network, the dataset loaders fall back to a sized **synthetic
corpus with planted relevants** and embeddings fall back to a **deterministic hashing
embedding**, both seeded and reproducible. Such fallback runs are clearly logged
(`Utility numbers are NOT comparable to published ... results`) so offline numbers are
never mistaken for real-corpus numbers. See [`DATASETS.md`](DATASETS.md) for the caching
and pre-fetch workflow (`scripts/download_datasets.py`).
