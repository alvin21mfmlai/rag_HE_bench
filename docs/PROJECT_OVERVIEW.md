# crag_bench — Project Code Structure & Methodology Overview

Reference implementation and benchmarking suite for the ACNS 2027 paper
*"Stage-Aware CKKS/TFHE Co-Design and Benchmarking for Confidential RAG Inference."*
This document describes the code structure, the parameters measured, the benchmarks/datasets
used, and the methods, so the suite can be read, reproduced, and extended.

---

## 1. What the suite does (one paragraph)

It treats confidential retrieval-augmented generation (RAG) under fully homomorphic encryption
as an **arithmetic / control / conversion placement problem**. The RAG pipeline is decomposed
into six stages; each stage is assigned a scheme — **CKKS** for SIMD-friendly approximate
arithmetic, **TFHE** for compact control (comparisons, selection, argmax/stopping) — with
**conversion boundaries** isolated wherever adjacent stages differ. The suite measures whether
a placement *stays* justified as the workload grows, across a four-level benchmark ladder
(kernel → component → small end-to-end → large analytical), reporting three metric groups
(security/leakage, cryptographic/systems, utility), and clearly separating **measured** from
**modeled/extrapolated** numbers.

---

## 2. Six RAG stages (the unit of placement)

Canonical stage ids (used everywhere):

| Stage | Operation | Default scheme (proposed) | Dominant class |
|---|---|---|---|
| `s1_query_embed` | query embedding / projections | CKKS | arithmetic |
| `s2_similarity`  | dot products / distance scoring | CKKS | arithmetic |
| `s3_topk`        | filtering, top-k, routing bits | **TFHE** | control |
| `s4_context`     | oblivious context selection / prompt assembly | **TFHE** | control |
| `s5_generation`  | attention / FFN / residual arithmetic | CKKS | arithmetic |
| `s6_token_control` | argmax / sampling proxy / stopping | **TFHE** | control |

Conversion boundaries are derived automatically where adjacent schemes differ.

---

## 3. Designs compared (placement strategies)

Defined in `config/presets.py::make_designs()`. Each maps the 6 stages → {ckks, tfhe}:

| Design | s1 | s2 | s3 | s4 | s5 | s6 | Conversion boundaries |
|---|---|---|---|---|---|---|---|
| `ckks_only` (baseline) | ckks | ckks | ckks | ckks | ckks | ckks | none |
| **`tfhe_assisted` (proposed)** | ckks | ckks | **tfhe** | **tfhe** | ckks | **tfhe** | s2→s3, s4→s5, s5→s6 |
| `alt_hybrid` (coarse) | ckks | ckks | tfhe | tfhe | tfhe | tfhe | s2→s3 |
| `tfhe_only` (stress) | tfhe | tfhe | tfhe | tfhe | tfhe | tfhe | none |

---

## 4. Directory / module structure (56 Python modules)

```
acns27/
├── crag_bench/                      # the package
│   ├── config/
│   │   ├── schema.py                # Workload (B tuple), DesignSpec, ExperimentConfig, enums
│   │   └── presets.py               # 4 designs + per-level workload ladders + security tiers
│   ├── crypto_params/
│   │   └── security.py              # λ → CKKS (N, modulus chain) + TFHE (LWE dim) params; key sizes
│   ├── backends/                    # ── backend abstraction + op-counting (the spine) ──
│   │   ├── base.py                  # OpType, OpCounter, CT, CKKS/TFHE/Conversion ABCs, BackendBundle
│   │   ├── registry.py              # backend discovery, AUTO resolution, bundle assembly
│   │   ├── cost_model.py            # ANALYTICAL backend (literature-calibrated), all 3 schemes
│   │   ├── numpy_backend.py         # plaintext-emulation oracle (real numerics + CKKS noise)
│   │   ├── tenseal_ckks.py          # REAL CKKS via TenSEAL (Windows-friendly)
│   │   ├── openfhe_ckks.py          # REAL CKKS via OpenFHE (Linux/HPC)
│   │   ├── openfhe_tfhe.py          # REAL TFHE/binFHE via OpenFHE (Linux/HPC)
│   │   └── concrete_tfhe.py         # REAL TFHE via Zama Concrete (Linux/WSL)
│   ├── kernels/                     # ── Level 1: isolated operators ──
│   │   ├── ckks_kernels.py          # dot, matvec, rotation, rescale, mul, bootstrap
│   │   ├── tfhe_kernels.py          # compare, pbs_lut, argmax, mux
│   │   └── conversion.py            # ckks_to_tfhe, tfhe_to_ckks
│   ├── components/                  # ── Level 2: RAG components (one per stage) ──
│   │   ├── similarity.py            # s2: encrypted scoring (query vs D docs)
│   │   ├── topk.py                  # s3: TFHE comparison network OR CKKS sign-poly top-k
│   │   ├── context_assembly.py      # s4: oblivious CMUX / masked-sum context marshalling
│   │   ├── generation_block.py      # s5: one transformer block (QKV+attn+FFN) under CKKS
│   │   └── token_control.py         # s6: TFHE tournament argmax OR CKKS argmax proxy
│   ├── pipeline/                    # ── Level 3 + 4: orchestration ──
│   │   ├── placement.py             # PlacementEngine: Π(S_j), classify, recommend, break-even
│   │   ├── rag_pipeline.py          # ConfidentialRAGPipeline: runs 6 stages + conversions → record
│   │   └── composition.py           # analytical_compose: scale measured components to large |D|
│   ├── datasets/                    # ── retrieval corpora ──
│   │   ├── base.py                  # RetrievalDataset (corpus, queries, qrels, embeddings)
│   │   ├── synthetic.py             # scalable planted-relevance corpus (+ universal fallback)
│   │   ├── beir.py                  # scifact, nfcorpus, fiqa, arguana, scidocs, trec-covid, hotpotqa
│   │   ├── msmarco.py / nq.py       # MS MARCO passage / Natural Questions
│   │   └── embeddings.py            # sentence-transformer embedding + cache (hashing fallback)
│   ├── metrics/                     # ── measurement + 3 metric groups ──
│   │   ├── timing.py                # TimingStats (median/IQR), memory_probe, time_repeat
│   │   ├── outcome.py               # OpOutcome (uniform kernel/component result)
│   │   ├── results.py               # MeasurementRecord + CryptoSystemsMetrics/UtilityMetrics/LeakageProfile/StageResult
│   │   ├── crypto_metrics.py        # op-counter → StageResult → aggregate CryptoSystemsMetrics
│   │   ├── utility_metrics.py       # recall/nDCG/MRR, agreement, Kendall/Spearman, CKKS error
│   │   └── leakage_metrics.py       # L_base accounting, protected assets, branch neutralization
│   ├── reporting/                   # ── tables + figures ──
│   │   ├── aggregate.py             # load_records, to_dataframe, summarize, find_break_even
│   │   ├── tables.py                # LaTeX: operator-map, template, results, kernels, design-comparison
│   │   └── figures.py               # scaling, break-even, Pareto, per-stage, conversion-overhead
│   ├── runner/
│   │   ├── experiment.py            # run_experiment: dispatch by level, write JSONL/CSV/summary
│   │   └── cli.py                   # `crag-bench run|report|list|probe`
│   └── utils/                       # seed, io (json/jsonl/yaml/csv), env capture, logging
├── configs/                         # YAML per level + security + designs
├── experiments/                     # runnable drivers (run_level1..4, run_all, first_results, finalize_first, make_paper_artifacts)
├── scripts/                         # setup_env.{ps1,sh}, download_datasets.py, slurm/*.sbatch
├── tests/                           # pytest: backends, kernels, components, metrics, placement, smoke_e2e
├── docs/                            # README, METHODOLOGY, REPRODUCIBILITY, DATASETS, ARCHITECTURE, INTERNAL_API, this file
└── results/                         # outputs (records.jsonl/csv, summary.json, report/{tables,figures})
```

---

## 5. Parameters MEASURED (the three metric groups, Sec. 6.3)

Every data point is a `MeasurementRecord` (`metrics/results.py`) carrying:

### Group 1 — Security & leakage (`LeakageProfile`)
- `protected_assets` — x, q, scores sᵢ, indices Iₖ, context Cₖ, activations, logits, tokens, y, sk.
- `base_leakage` — the permitted **L_base** tuple values: λ, |D|, d, k, T_max, L_max, b, ct sizes, op schedule, padded access, coarse timing.
- `secret_dependent_branches` — number of secret-dependent control decisions in the pipeline.
- `branches_padded_or_removed` — how many were made data-independent (neutralized).
- `ckks_tfhe_conversions` — number of cross-scheme conversions.
- `data_independent` (bool) and derived `leakage_consistent` (no leakage beyond L_base + all branches neutralized).

### Group 2 — Cryptographic & systems (`CryptoSystemsMetrics`, per-stage `StageResult`)
Aggregate + per-stage: `e2e_latency_s` (median) and `e2e_latency_iqr_s`; `throughput_qps`;
`total_ciphertexts`; `peak_memory_bytes`; `eval_key_bytes`; **`total_rotations`,
`total_multiplications`, `total_rescales`, `total_bootstraps` (CKKS), `total_pbs` (TFHE
bootstrap-class = PBS+COMPARE+SIGN+MUX+GATE)**; `total_conversions`; `conversion_time_s`;
`comm_bytes`; `modeled` flag. Each `StageResult` additionally records its `scheme`,
`dominant_category` (arithmetic/control/conversion), and the full per-OpType `op_counts`.

### Group 3 — Utility (`UtilityMetrics`)
- Retrieval: `recall_at_k`, `ndcg_at_k`, `mrr`.
- Ranking fidelity: `topk_agreement` (set overlap vs plaintext), `rank_kendall_tau`, `rank_spearman`.
- Generation: `exact_match` / task score, `token_agreement` (vs plaintext decode).
- CKKS numerical error: `score_mae`, `score_rmse`, `score_max_abs_err`, `score_cosine`.

Record-level flags: `is_real_fhe`, `is_extrapolated`, `modeled`, plus `seed` + captured `env`
for provenance.

### Operation taxonomy counted (`backends/base.py::OpType`)
CKKS: encode, encrypt, decrypt, add_cc, add_cp, sub_cc, mul_cc, mul_cp, negate, **rotate**,
**rescale**, **relin**, **bootstrap**, inner_sum.
TFHE: encrypt, decrypt, add, scalar_mul, **pbs**, **compare**, sign, **mux**, gate.
Conversion: ckks_to_tfhe, tfhe_to_ckks, keyswitch, extract, repack.
Counted identically by every backend, so modeled and real runs are directly comparable.

---

## 6. Workload & security PARAMETERS (inputs)

### Workload tuple B = (|D|, d, k, T_max, L_max, b, λ) — `config/schema.py::Workload`
- `D` = corpus / candidate-set size; `d` = embedding dim; `k` = retrieval fan-out;
  `T_max` = max prompt/context length; `L_max` = max generation length; `b` = batch size;
  `lam` = security level λ.
- Public model shape (part of permitted leakage): `hidden`, `layers`, `heads`, `vocab`, `vocab_subset`.

Workload ladders (`config/presets.py`):
- **Level 1** sweeps d ∈ {128,256,384,768,1024} and |D| ∈ {16,64,256,1024}.
- **Level 2** sweeps |D| ∈ {256,1024,4096} × k ∈ {3,5,10}.
- **Level 3** `e2e_tiny` (|D|=100) and `e2e_small` (|D|=1000).
- **Level 4** sweeps |D| ∈ {10⁴,10⁵,10⁶}, d ∈ {384,768,1024,1536}, L_max ∈ {64,128,256,512}, λ ∈ {128,192,256}.

### Security parameters — `crypto_params/security.py`
λ → CKKS (ring dim N from the HE-standard max-log Q tables for 128/192/256-bit, scale bits,
modulus-chain depth, bootstrap reserve) and TFHE/binFHE (LWE dim n ∈ {630,870,1024}, PBS
decomposition base/level, GINX/AP method). Also estimates evaluation-key material sizes
(rotation/relin/bootstrap keys; binFHE bootstrapping + key-switch keys) reported as `eval_key_bytes`.

---

## 7. BENCHMARKS / datasets used (`datasets/`)

Registered ids (`DATASET_REGISTRY`): **synthetic, scifact, nfcorpus, fiqa, arguana, scidocs,
trec-covid, hotpotqa, msmarco, nq**.

- **BEIR subset** — SciFact, NFCorpus, FiQA, ArguAna, SciDocs, TREC-COVID, HotpotQA (loaded via
  `ir_datasets` → HF `datasets` → graceful synthetic fallback).
- **MS MARCO** passage (subsampled) and **Natural Questions** (open-domain QA).
- **Synthetic scalable corpus** — procedurally generated unit-norm embeddings with *disjoint
  planted relevant documents* per query (recall@k well-defined), used for the lower rungs and as
  the universal offline fallback; arbitrarily sweeps |D|, d, k.
- **Embeddings** — `sentence-transformers/all-MiniLM-L6-v2` (d=384) by default, on-disk cached;
  deterministic hashing-embedding fallback when torch/network is unavailable.

---

## 8. METHODS (the four-level ladder + how each level is run)

`runner/experiment.py::run_experiment` dispatches on `config.level`:

- **Level 1 — kernel** (`kernels/`): each isolated operator (12 kernels) is measured per backend
  per workload. Protocol: reset counters → snapshot → run inside `time_repeat(repeats, warmup)`
  → record the **per-invocation** op-count diff (normalized by invocations) + timing + correctness
  vs numpy reference. Yields stable per-operator costs and the calibration basis.

- **Level 2 — component** (`components/`): each of the 5 RAG components is run per **design**
  (scheme forwarded) per workload. Each emits an `OpOutcome` (stage tag, op counts, latency,
  utility). Tests whether a *local* placement decision survives composition.

- **Level 3 — small end-to-end** (`pipeline/rag_pipeline.py`): `ConfidentialRAGPipeline` executes
  all six stages via the components under a design, materializes + times each conversion boundary,
  runs the actual plaintext retrieval on a `RetrievalDataset` for recall@k/nDCG/MRR (averaged over
  the query set), aggregates Group-2 crypto, and builds the Group-1 leakage profile → one
  `MeasurementRecord` per (design × dataset × workload × backend).

- **Level 4 — large** (`pipeline/composition.py`): components are measured once at a *sampled
  tractable size*, kept as the measured basis, then `analytical_compose` **scales** them to the
  large workload using documented complexity laws (similarity ~O(D·d), top-k ~O(D), context
  ~O(k·T_max), generation ~O(layers·(T+L)·hidden²), token control ~O(L_max·vocab_subset)),
  emitting `is_extrapolated=True` records kept separate from the measured basis.

### Placement method — `pipeline/placement.py::PlacementEngine`
- `scheme_for(stage)`, `conversion_boundaries()`, `classify(op_counts)` →
  arithmetic/control/conversion, and `recommend(stage_dominance)` → Π(S_j) ∈
  {CKKS, TFHE, Hybrid, Boundary} implementing the conservative rule (stay CKKS unless control
  dominates; Boundary if conversion dominates; Hybrid if both). `break_even(ckks, tfhe)` finds
  crossovers; `find_break_even` (reporting) locates the |D| at which one design overtakes another.

### Backend families (all implement the same op-counted ABCs)
1. **Analytical cost-model** — increments counters + accumulates a *modeled* latency from a
   literature-calibrated table (OpenFHE CKKS, TFHE-rs/binFHE PBS, CHIMERA/PEGASUS conversion),
   scaled by ring dim / RNS limbs / LWE dim / PBS level. Always available; powers Level-4
   extrapolation.
2. **Numpy plaintext-emulation** — runs the real numerics (CKKS adds calibrated noise
   ~2^-scale_bits accumulating with depth; TFHE exact) → utility + functional correctness.
3. **Real FHE** — TenSEAL CKKS (measured locally on Windows), OpenFHE CKKS+TFHE and Concrete TFHE
   (Linux/HPC).

### Measurement statistics
`time_repeat` discards `warmup` trials and reports the **median** with **IQR** over `repeats`
(robust to FHE tails); `memory_probe` (tracemalloc) captures peak allocation; cost-model latency
is the accumulated modeled time; everything is deterministic given the seed.

---

## 9. Configuration, CLI, and outputs

- **Configs** (`configs/*.yaml`): one per level + `security.yaml`, `designs.yaml`; each maps onto
  `ExperimentConfig.from_dict` (name, level, backends, designs, workloads, datasets, control).
- **CLI** (`crag-bench` / `python -m crag_bench.runner.cli`): `run`, `report`, `list`, `probe`.
- **Experiment drivers** (`experiments/`): `run_level1..4`, `run_all`, `first_results`
  (full ladder × backends → merged report), `finalize_first` (report from on-disk records),
  `make_paper_artifacts`.
- **Outputs** per experiment: `records.jsonl` (append-only), `records.csv` (flattened),
  `summary.json`; reports: `report/table_*.tex` (8 tables) and `report/figures/*.{pdf,png}`
  (scaling, break-even, Pareto, per-stage, conversion-overhead) at 300 dpi.

---

## 10. Measured vs. modeled (reproducibility honesty)

Every record is flagged `is_real_fhe` / `modeled` / `is_extrapolated` and never conflated.
On the current Windows host: **CKKS is measured** (TenSEAL), **TFHE is modeled** (no Windows TFHE
wheel); **Level 4 is extrapolated** (analytical composition over a measured basis). Real TFHE and
deep CKKS (bootstrapping) are the Linux/HPC path (OpenFHE/Concrete) — `scripts/slurm/*.sbatch`
provided. This matches the paper's prescribed measured-plus-analytical methodology (Sec. 6.1).

---

## 11. Tests

`tests/` (pytest): `test_backends` (op-counting, numpy correctness, cost-model scaling, conversion
round-trip, real TenSEAL), `test_kernels` (per-invocation counts + dominant op), `test_components`
(similarity error, top-k/token agreement, generation arithmetic), `test_metrics` (recall/nDCG/MRR,
CKKS error, rank correlation, PBS aggregation), `test_placement` (conversion boundaries, Π
recommendation), `test_smoke_e2e` (all designs, leakage consistency, composition). 55 pass; the
real-FHE test is marked `fhe` and auto-skips when unavailable.
