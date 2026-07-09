# rag_HE_bench

**Stage-Aware CKKS/TFHE Co-Design and Benchmarking for Confidential RAG Inference**
Reference implementation and benchmarking suite for the paper (under submission to ACNS 2027),
extending an accepted ACNS 2026 poster paper on stage-aware FHE/TFHE co-design.

> Repository: `rag_HE_bench` (RAG under Homomorphic Encryption benchmark). The Python
> package installs and imports as `crag_bench` (confidential-RAG bench) — the original
> working name, kept for stability of the CLI (`crag-bench`) and import paths.

`rag_HE_bench` treats confidential retrieval-augmented generation (RAG) under fully
homomorphic encryption (FHE) as an **arithmetic / control / conversion placement
problem**. CKKS handles SIMD-friendly approximate arithmetic (embeddings, similarity,
generation); TFHE / programmable bootstrapping (PBS) handles compact control (top-*k*,
oblivious context selection, argmax / stopping); cross-scheme **conversion boundaries**
are isolated and measured. The suite measures whether a placement decision *stays*
justified as the workload grows from a few encrypted vectors to large retrieval and
generation pressure.

---

## Architecture at a glance

<img width="1185" height="878" alt="image" src="https://github.com/user-attachments/assets/8b9a6d30-1870-496d-b0f0-b8490b3abbe5" />

*Top:* the software data flow — **Inputs/config** (workload `B`, the four designs, datasets,
security `λ`) → **backend abstraction** (one op-counted `BackendBundle` = CKKS · TFHE ·
Conversion, realised by three families: analytical cost-model, numpy oracle, real
TenSEAL/OpenFHE/Concrete) → the **four-level ladder** → **three metric groups** assembled into
a `MeasurementRecord` → **LaTeX tables + figures**.
*Bottom:* the six-stage confidential-RAG pipeline that Level 3 executes under the proposed
`tfhe_assisted` placement — CKKS (blue) for arithmetic stages, TFHE (orange) for control
stages, with the three CKKS↔TFHE conversion boundaries (red ⇄) at s2→s3, s4→s5, s5→s6.
(Regenerate with `python scripts/make_architecture_figure.py`.)

**Module map (condensed)**

| Layer | Package | Responsibility |
| --- | --- | --- |
| Config | `config/` | `Workload` (B tuple), `DesignSpec` (4 designs), `ExperimentConfig`, workload ladders |
| Security | `crypto_params/` | `λ → ` CKKS ring/modulus + TFHE LWE params + key sizes |
| Backends | `backends/` | op-counting ABCs + 3 families (`cost_model`, `numpy_backend`, real `tenseal`/`openfhe`/`concrete`) |
| L1 kernels | `kernels/` | 12 isolated operators (ckks dot/matvec/rotate/rescale/mul/bootstrap; tfhe compare/pbs/argmax/mux; conversion) |
| L2 components | `components/` | 5 RAG components, one per stage (similarity, topk, context_assembly, generation_block, token_control) |
| L3/L4 pipeline | `pipeline/` | `PlacementEngine`, `ConfidentialRAGPipeline`, `analytical_compose` |
| Datasets | `datasets/` | synthetic + BEIR (scifact/nfcorpus/fiqa/arguana/scidocs/trec-covid/hotpotqa) + msmarco + nq + embeddings |
| Metrics | `metrics/` | timing, `OpOutcome`, `MeasurementRecord` + the 3 metric-group dataclasses + helpers |
| Reporting | `reporting/` | `aggregate`, LaTeX `tables`, matplotlib `figures` |
| Runner | `runner/` | `run_experiment` (level dispatch), `crag-bench` CLI |

A full walkthrough — every parameter measured, the op taxonomy, the workload/security inputs,
the methods per level, and the measured-vs-modeled split — is in
[`docs/PROJECT_OVERVIEW.md`](docs/PROJECT_OVERVIEW.md).

---

## What this maps to in the paper

| Paper artifact | Module |
| --- | --- |
| Threat model, protected assets, permitted leakage `L_base` (Sec. 4) | `crag_bench.metrics.leakage_metrics`, `LeakageProfile` |
| Operator map `Pi(S_j) -> {CKKS, TFHE, Hybrid, Boundary}` (Sec. 5, Table 1) | `crag_bench.config.presets.make_designs`, `crag_bench.pipeline.placement.PlacementEngine` |
| Workload tuple `B = (|D|, d, k, T_max, L_max, b, lambda)` (Sec. 6.2) | `crag_bench.config.schema.Workload` |
| Four-level benchmark ladder (Sec. 6.1) | `crag_bench.config.schema.Level`, `crag_bench.runner.experiment` |
| Three metric groups: security/leakage, crypto/systems, utility (Sec. 6.3) | `crag_bench.metrics.results` (`LeakageProfile`, `CryptoSystemsMetrics`, `UtilityMetrics`) |
| Reporting template (Sec. 6.4) | `crag_bench.reporting.tables`, `crag_bench.reporting.figures` |

### Threat model in one paragraph

All cloud-side roles (inference service + retrieval store) are one colluding
**semi-honest** adversary that receives only public parameters and evaluation keys
(rotation, relinearization, bootstrapping, PBS keys), never the secret key (Sec. 4.2,
A.1–A.6). The security goal is **content confidentiality** for the prompt, query
embedding, similarity scores, selected indices, selected context, activations, logits,
token identifiers, stopping decisions, and final output. The only permitted leakage is

```
L_base = (lambda, |D|, d, k, T_max, L_max, b, ct_sizes, op_schedule, padded_access, coarse_time)
```

The suite verifies that this leakage profile is **preserved across scales** — a speedup
must come from a better CKKS/TFHE placement, not from relaxed padding, reduced encrypted
control, or a scale-dependent access pattern.

### The four-level ladder (Sec. 6.1)

| Level | `Level` value | What it measures | Driver module |
| --- | --- | --- | --- |
| **1 — kernel** | `level1_kernel` | Isolated encrypted operators: CKKS dot / matvec / rotation / rescale / mul / bootstrap; TFHE compare / PBS-LUT / argmax / mux; CKKS↔TFHE conversion | `crag_bench.kernels` |
| **2 — component** | `level2_component` | Full RAG stages: similarity scoring, top-*k* selection, context assembly, generation block, token control | `crag_bench.components` |
| **3 — small e2e** | `level3_small_e2e` | Bounded end-to-end confidential RAG on real corpora: correctness, retrieval quality, leakage accounting | `crag_bench.pipeline.ConfidentialRAGPipeline` |
| **4 — large** | `level4_large` | Medium-to-large workloads: components **measured** at a tractable sampled size, then scaled by a clearly-separated **analytical** composition model (`is_extrapolated=True`) | `crag_bench.pipeline.analytical_compose` |

The operator map underpinning Levels 2–4 is encoded as four comparison **designs**
(`crag_bench.config.presets.make_designs`):

- `ckks_only` — monolithic CKKS baseline (comparisons / argmax via polynomial
  approximation; no conversion boundaries, but control accuracy and depth suffer).
- `tfhe_assisted` — **the proposed stage-aware hybrid**: CKKS for s1/s2/s5 arithmetic,
  TFHE for s3/s4/s6 control; conversions at s2→s3, s4→s5, s5→s6.
- `alt_hybrid` — coarse layer-wise hybrid that stays in TFHE after the first switch
  (forcing generation arithmetic into TFHE); a single boundary but very costly generation.
- `tfhe_only` — monolithic TFHE stress baseline.

---

## Installation

`crag_bench` runs anywhere with only the lightweight core (numpy/scipy/pandas) — the
**cost-model** and **numpy-emulation** paths need nothing else. Real FHE backends,
dense embeddings, and real retrieval corpora are optional extras.

### Core install

```bash
python -m venv .venv
# Windows:  .\.venv\Scripts\Activate.ps1
# Linux:    source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

`import crag_bench` **never fails** because an optional dependency is missing — every
optional import (`tenseal` / `openfhe` / `concrete` / `torch` /
`sentence_transformers` / `datasets` / `ir_datasets`) is guarded and degrades to a
deterministic fallback or a clear `ImportError` *inside the backend constructor* only.

### Optional real FHE / data extras

```bash
pip install -r requirements-fhe.txt      # real backends + embeddings + datasets
```

or via the `pyproject.toml` extras:

```bash
pip install -e ".[fhe]"     # openfhe (CKKS + binFHE/TFHE)
pip install -e ".[data]"    # sentence-transformers, datasets, ir_datasets, scikit-learn
pip install -e ".[all]"     # fhe + data + dev
```

Convenience scripts are provided:

```bash
pwsh scripts/setup_env.ps1   # Windows: venv + requirements.txt + requirements-fhe.txt
bash scripts/setup_env.sh    # Linux/WSL: same, plus the real-TFHE (Concrete) path
```

---

## Backend availability matrix

The registry (`crag_bench.backends.registry`) probes the environment and degrades
gracefully. `crag-bench probe` prints exactly what *this* machine resolves.

| Backend | Scheme | Real / modeled | Platform | `BackendKind` |
| --- | --- | --- | --- | --- |
| `cost_model` | CKKS + TFHE + conversion | **Modeled** (analytical, literature-calibrated) | any | `cost_model` |
| `numpy` | CKKS + TFHE + conversion | Emulated (real numerics, CKKS-noise injected) | any | `numpy` |
| `tenseal` | CKKS | **Real CKKS** | **Windows / Linux** (Python ≤ 3.12 wheels; Windows works on 3.13 here) | `tenseal` |
| `openfhe` | CKKS **and** TFHE (binFHE) | **Real CKKS + TFHE** | **Linux / HPC** (native extension) | `openfhe` |
| `concrete` | TFHE | **Real TFHE** | **Linux / WSL** only | `concrete` |

Resolution rules:

- **cost_model** and **numpy** are *always* available.
- **`auto`** picks the best available real backend per slot, falling back to numpy
  emulation (which still yields utility metrics and op counts) when no real backend is
  present. The bundle **label records the degradation** so reports never silently
  mislabel modeled data as real.
- On Windows the practical real path is `tenseal` for CKKS paired with the
  `cost_model` TFHE (Concrete and OpenFHE-binFHE are Linux-only).
- On Linux/HPC `openfhe` provides *both* schemes for a fully real run.

---

## Quickstart

```bash
# 1. See which backends this machine resolves + captured environment / provenance.
crag-bench probe

# 2. Enumerate levels, designs, datasets, kernels, components.
crag-bench list           # add --json for machine-readable output

# 3. Run a level (cost-model is the default backend; always available).
crag-bench run --level kernel    --backend cost_model --out results
crag-bench run --level component --backend numpy      --out results
crag-bench run --level e2e       --backend auto --datasets synthetic,scifact --out results
crag-bench run --level large     --backend cost_model --out results

# Real CKKS on Windows (TenSEAL) with cost-model TFHE:
crag-bench run --level kernel --backend tenseal --out results

# Or drive everything from a YAML config:
crag-bench run --config experiments/my_run.yaml

# 4. Aggregate results into the paper's LaTeX tables + matplotlib figures.
crag-bench report --results results --out results/report
```

Each run writes, under `results/<name>/`:

- `records.jsonl` — append-only, one `MeasurementRecord` per line (crash-resilient).
- `records.csv` — flattened rows for DataFrame/spreadsheet export.
- `summary.json` — counts of modeled vs. real vs. extrapolated records, backends,
  designs, datasets, the config, and the captured environment.

`crag-bench report` emits `table_<level>.tex`, `table_design_comparison.tex`, and
`scaling_curves.{pdf,png}` (300 dpi) under the report directory; it degrades to a plain
JSON summary if the reporting extras (pandas/matplotlib) are unavailable.

---

## MEASURED vs MODELED vs EXTRAPOLATED — read this before citing a number

Every record is explicitly tagged so the three sources of a latency are never confused:

| Tag (on `MeasurementRecord`) | Meaning | Set by |
| --- | --- | --- |
| `is_real_fhe = True` | **Measured** wall-clock from genuine homomorphic evaluation (TenSEAL / OpenFHE / Concrete) | real backends |
| `crypto.modeled = True` (`OpOutcome.modeled`) | **Modeled** latency from the analytical cost model — *not* measured | `cost_model` backend |
| `is_extrapolated = True` | **Extrapolated**: Level-4 analytical composition scaling measured component costs to a large workload; the measured basis is kept separately in `extra["measured_basis"]` | `analytical_compose` |

The **numpy** backend computes *real numerics* (so utility, recall, ranking agreement,
and CKKS numerical error are meaningful) but is **not** real FHE and **not** a timing
source — its latencies are emulation, not measurement. Op counts (rotations, muls,
rescales, bootstraps, PBS, conversions) are recorded **identically by every backend**,
so a cost-model run and a real run are directly comparable on the cryptographic axis;
only the *latency source* differs. The `summary.json` headline counts
`n_modeled` / `n_real_fhe` / `n_extrapolated` make the split auditable for any run.

See [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) for the measured-vs-extrapolated
separation and the cost-model calibration sources, and
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for the exact environment and
table/figure reproduction recipes.

---

## Documentation

- [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) — benchmark ladder, workload tuple,
  metric groups, measured-vs-extrapolated separation, cost-model calibration.
- [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) — exact env, seeds, per-table/
  figure recipes, one-line WSL setup for real TFHE, OpenFHE-on-Linux note.
- [`docs/DATASETS.md`](docs/DATASETS.md) — datasets, sizes, loading paths, offline
  synthetic fallback.
- [`docs/PROJECT_OVERVIEW.md`](docs/PROJECT_OVERVIEW.md) — full code-structure walkthrough:
  parameters measured, op taxonomy, workload/security inputs, benchmarks, methods per level.
- [`docs/architecture.pdf`](docs/architecture.pdf) / [`.png`](docs/architecture.png) — the
  architecture + data-flow figure (regenerate via `scripts/make_architecture_figure.py`).
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — layered backend design + module map.
- [`docs/INTERNAL_API.md`](docs/INTERNAL_API.md) — authoritative internal API contract.

---

## Repository layout

```
crag_bench/
  backends/      base ABCs + cost_model / numpy / tenseal / openfhe / concrete + registry
  config/        Workload, DesignSpec, ExperimentConfig schema + presets (designs, ladders)
  crypto_params/ CKKS/TFHE security-parameter selection + key-size estimates
  kernels/       Level-1 operator microbenchmarks
  components/    Level-2 RAG-stage benchmarks
  pipeline/      placement engine, end-to-end pipeline, analytical composition
  datasets/      synthetic + BEIR / MS MARCO / NQ loaders + embeddings (graceful fallback)
  metrics/       OpOutcome, MeasurementRecord, timing/memory, utility + leakage metrics
  reporting/     aggregate -> LaTeX tables + matplotlib figures
  runner/        experiment driver + crag-bench CLI
  utils/         seeding, env capture, IO, logging
docs/            methodology, reproducibility, datasets, architecture, internal API
scripts/         setup_env.{ps1,sh}, download_datasets.py, slurm/ HPC templates
```

## Dataset terms of use

The suite redistributes **no dataset content**: BEIR corpora, MS MARCO, and Natural
Questions are downloaded at runtime by the user via `ir_datasets` / HuggingFace
`datasets`. Users inherit each dataset's own terms — note in particular that
**MS MARCO is licensed for non-commercial research purposes only**, and several BEIR
datasets carry their own licenses (e.g., HotpotQA CC BY-SA 4.0, NQ CC BY-SA 3.0).
See [`docs/DATASETS.md`](docs/DATASETS.md).

## Citation

If you use this suite, please cite:

> Chew Wei Ze Alvin. *Stage-Aware CKKS/TFHE Co-Design and Benchmarking for Confidential
> RAG Inference.* Under submission, 2026. Suite: `https://github.com/alvin21mfmlai/rag_HE_bench`

## License

[MIT](LICENSE) © 2026 Chew Wei Ze Alvin.
