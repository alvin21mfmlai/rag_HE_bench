# Methodology

This document describes how `crag_bench` benchmarks the stage-aware CKKS/TFHE co-design:
the four-level ladder, the workload tuple, the three metric groups, the strict
separation of measured from extrapolated numbers, and the calibration sources behind the
analytical cost model. It maps directly onto Section 6 of the paper.

---

## 1. The benchmark ladder (Sec. 6.1)

The ladder exists because a placement that is efficient for a few encrypted vectors may
become inefficient once the candidate set, context length, or generation budget grows.
Each rung is a stress test for whether a CKKS/TFHE boundary *remains justifiable*.

| Level | `Level` enum | Unit of measurement | Question it answers |
| --- | --- | --- | --- |
| 1 — kernel | `level1_kernel` | one isolated homomorphic operator | What is the stable per-operator cost? |
| 2 — component | `level2_component` | one whole RAG stage | Is the local placement still justified after composition? |
| 3 — small e2e | `level3_small_e2e` | bounded end-to-end RAG | Does the pipeline run with correct utility and intact leakage accounting? |
| 4 — large | `level4_large` | measured basis + analytical scaling | Does the co-design map stay stable under realistic retrieval/generation pressure? |

**Level 1 (kernel).** `crag_bench.kernels` measures CKKS dot / matvec / rotation /
rescale / mul / bootstrap, TFHE compare / PBS-LUT / argmax / mux, and the two
conversion directions. Each kernel resets the bundle counters, snapshots, runs the op
inside `time_repeat(fn, repeats, warmup)`, and returns an `OpOutcome` whose `counter` is
the op-count *diff* for exactly that work. Kernels are design-agnostic.

**Level 2 (component).** `crag_bench.components` measures each of the six RAG stages of
the operator map (Table 1) as a full component, with the canonical `stage` set and the
stage's utility metrics populated. The runner forwards the design's per-stage scheme to
each component (`design_scheme` for top-*k*; `scheme` for context assembly and token
control), so the same component is exercised under CKKS vs. TFHE placement.

**Level 3 (small e2e).** `ConfidentialRAGPipeline` runs the six stages over a real (or
synthetic) corpus, builds per-stage `StageResult`s, aggregates the crypto/systems
metrics with `aggregate_crypto`, computes retrieval utility on the dataset, and builds a
`LeakageProfile`. Records are tagged `is_extrapolated=False`; `is_real_fhe` follows the
bundle.

**Level 4 (large).** For each design, components are measured **once** at a *tractable
sampled* workload (`_sampled_workload`: |D| capped to ≤256, hidden ≤256, layers ≤2,
etc.), the conversion boundaries are measured unscaled, and then
`analytical_compose` scales the measured costs to each large target workload. The
measured-basis records are kept verbatim (`extra["measured_basis"] = True`); the scaled
record is tagged `is_extrapolated=True`.

---

## 2. The workload tuple B (Sec. 6.2)

Every benchmark instance is parameterized by the workload tuple

```
B = (|D|, d, k, T_max, L_max, b, lambda)
```

encoded as `crag_bench.config.schema.Workload`:

| Field | Symbol | Meaning |
| --- | --- | --- |
| `D` | `|D|` | number of candidate chunks in the retrieval set |
| `d` | `d` | embedding dimension |
| `k` | `k` | retrieval fan-out (number of selected contexts) |
| `T_max` | `T_max` | maximum prompt / context length (tokens) |
| `L_max` | `L_max` | maximum generation length (tokens) |
| `b` | `b` | batch size (concurrent queries) |
| `lam` | `lambda` | target security level (bits) |

Public model-shape fields (`hidden`, `layers`, `heads`, `vocab`, `vocab_subset`) feed
the generation-arithmetic cost model. Model shape is **public** and part of the permitted
leakage `L_base`, so reporting it is not a leak.

Per-level workload ladders live in `crag_bench.config.presets`:

- `kernel_workloads()` — sweeps `d ∈ {128,256,384,768,1024}` and `|D| ∈ {16,64,256,1024}`.
- `component_workloads()` — `|D| ∈ {256,1024,4096}` × `k ∈ {3,5,10}`.
- `small_e2e_workloads()` — `e2e_tiny` (|D|=100) and `e2e_small` (|D|=1000).
- `large_workloads()` — sweeps `|D|` up to 1e6, `d` up to 1536, `L_max` up to 512,
  `lambda ∈ {128,192,256}`.

Each `Workload` is **frozen** (hashable) and serializes via `to_dict`/`from_dict`, so a
workload is a stable, reproducible identifier.

---

## 3. The three metric groups (Sec. 6.3)

Every data point serializes to a `MeasurementRecord` carrying the three groups the paper
prescribes.

### Group 1 — security & leakage (`LeakageProfile`)

- `protected_assets` — the Sec. 4.1 sensitive assets the stage handles.
- `base_leakage` — the realized `L_base` tuple values computed from the workload.
- `secret_dependent_branches` / `branches_padded_or_removed` — how many secret-dependent
  control decisions exist and how many were made data-independent (padded / oblivious).
- `ckks_tfhe_conversions` — number of cross-scheme conversions.
- `data_independent` — whether retrieval/decoding control flow is data-independent from
  the cloud's view.
- `leakage_consistent` (derived) — `True` iff no leakage beyond `L_base`, control flow is
  data-independent, and every secret branch is neutralized.

`L_BASE_KEYS = (lambda, D, d, k, T_max, L_max, b, ct_sizes, op_schedule, padded_access,
coarse_time)`. The **invariant the ladder enforces** is that `L_base` is preserved from
small to large workloads — a speedup must not come from relaxed padding or a
scale-dependent access pattern.

### Group 2 — cryptographic & systems (`CryptoSystemsMetrics`, `StageResult`)

End-to-end and per-stage latency (median + IQR), throughput (qps), ciphertext count,
peak memory, evaluation-key size, and the headline op counts pulled from the
`OpCounter` using `OpType` keys: **rotations, multiplications, rescales, CKKS
bootstraps, TFHE PBS, conversions**, plus conversion time and communication size. Each
stage also reports its `dominant_category ∈ {arithmetic, control, conversion}` — the
quantity that drives the placement recommendation.

### Group 3 — utility (`UtilityMetrics`)

Retrieval `recall_at_k`, `ndcg_at_k`, `mrr`; ranking/top-*k* agreement
(`topk_agreement`, `rank_kendall_tau`, `rank_spearman`); answer `exact_match`;
`token_agreement` against a plaintext reference; and the CKKS numerical error
(`score_mae`, `score_rmse`, `score_max_abs_err`, `score_cosine`).

### Break-even analysis

The headline comparison is *not* only which design is fastest. `reporting.find_break_even`
and `PlacementEngine.break_even` identify (a) the point where TFHE-assisted control beats
CKKS approximation, and (b) the point where conversion overhead cancels the benefit of
switching schemes.

### Scheme-faithful cost & accuracy models (two axes the benchmark separates)

A placement is judged on **both** cost and control accuracy, so each stage is modeled under
the scheme its design actually assigns:

- **Generation under TFHE (`alt_hybrid` / `tfhe_only`).** When a design forces the
  transformer block into TFHE (`s5_generation` scheme = `tfhe`), `generation_block` models
  every multiply-accumulate as a PBS-based integer multiply (~2 programmable bootstraps via
  the square-LUT construction). A small MAC tile is executed and scaled to the block's full
  `O(3h² + 2h·ffn + 2T·h)` MAC count. The result is *orders of magnitude* above the CKKS
  path (≈10⁷ PBS / block) — the quantitative form of the BLB critique that a coarse
  layer-wise partition is impractical. Keeping generation in CKKS (the proposed design) is
  ~0.6 s; forcing it into TFHE is ~hours.
- **CKKS-only control accuracy (`ckks_only`).** A CKKS sign/comparison polynomial of finite
  degree cannot order two values within a resolution band `δ ≈ 2^-(sign_degree-2)`
  (Cheon et al., ASIACRYPT 2019). `topk._ckks_resolved_topk` / `token_control._ckks_resolved_argmax`
  quantize range-normalized scores to `δ`, so close-scoring documents near the top-k boundary
  lose their true rank — degrading top-k agreement (~0.94–0.97 on real BEIR/MiniLM scores,
  data-dependent) while a **TFHE** comparison (one exact PBS bit) stays at 1.0. `δ` sharpens
  with `sign_degree` (better accuracy) at the price of more multiplicative depth / bootstraps
  (already charged in the cost path) — making accuracy a tunable point on the break-even curve.

Together these make `tfhe_assisted` the unique design that is *both* exact on control
(agreement 1.0) *and* feasible in cost (CKKS generation), whereas `ckks_only` trades accuracy
for SIMD speed and `alt_hybrid`/`tfhe_only` trade feasibility for exactness.

---

## 4. Measured vs. modeled vs. extrapolated — the central honesty rule

Three different things can produce a "latency", and the suite never conflates them.

| Source | How produced | Backend | Record tag |
| --- | --- | --- | --- |
| **Measured** | genuine homomorphic evaluation, wall-clock via `time_repeat` | TenSEAL / OpenFHE / Concrete | `is_real_fhe = True` |
| **Modeled** | analytical per-op cost summed from the calibration table | `cost_model` | `crypto.modeled = True` |
| **Emulated** | real plaintext numerics with CKKS-style noise (for *utility*, **not** timing) | `numpy` | neither `is_real_fhe` nor `modeled` as a timing source |
| **Extrapolated** | measured component costs analytically scaled to a large workload | `analytical_compose` (Level 4) | `is_extrapolated = True` |

Key invariants:

1. **Op counts are recorded identically by every backend.** A cost-model run and a real
   run produce the *same* rotation/mul/rescale/bootstrap/PBS/conversion counts for the
   same work; only the latency source differs. This is what makes modeled and measured
   numbers directly comparable on the cryptographic axis.
2. **Cost-model outcomes** set `modeled=True`, carry `payload=None`, `decrypt` returns
   `None`, and accumulate `modeled_seconds` per op (`OpCounter.total_modeled_seconds()`
   becomes the latency when no wall-clock was taken).
3. **Numpy emulation** sets `computes_values=True, is_real=False`. It is the source of
   correctness and utility metrics, never of a measured latency.
4. **Level-4 records keep the measured basis separate** in
   `extra["measured_basis"]`, so a reader can see exactly which pieces were measured and
   which were scaled.
5. Each run's `summary.json` reports `n_modeled`, `n_real_fhe`, `n_extrapolated` so the
   split is auditable at a glance.

---

## 5. Cost-model calibration sources

The analytical backend (`crag_bench.backends.cost_model`) performs **no** cryptography:
each operator increments its `OpType` counter and adds a *modeled* latency drawn from a
module-level `CALIBRATION` table of per-op seconds at a **reference parameter set**, then
scaled by the actual `ring_dim` / `mult_depth` / `lwe_dim` / `pbs_level`.

Reference parameter set:

- **CKKS:** ring dimension `N = 2^16`, ~12 RNS limbs in the ciphertext modulus.
- **TFHE/binFHE:** STD128-class set, LWE dimension `n = 630`, 3-digit decomposition,
  accumulator ring `N_acc = 1024`.

Calibration constants and their public sources (cited in the module comments):

| Operator | Reference cost | Source |
| --- | --- | --- |
| CKKS ct×ct multiply (+ relin + rescale) | a few ms at `N=2^16` | OpenFHE CKKS benchmark suite; Kim et al. (WAHC 2022) |
| CKKS rotation (automorphism + key-switch) | ~2.2 ms | OpenFHE CKKS benchmarks |
| CKKS bootstrapping | ~15 s amortized at `N=2^16` | Cheon et al., *Bootstrapping for Approximate HE* (EUROCRYPT 2018); OpenFHE FHECKKSRNS |
| TFHE PBS / compare / sign | ~9 ms (range 5–15 ms) per call | Chillotti et al., *TFHE* (J. Cryptology 2020); TFHE-rs, OpenFHE binFHE |
| TFHE LWE add | a few µs (no bootstrap) | TFHE-rs |
| Conversion (extract + keyswitch + repack) | a few ms per scalar | OpenFHE binFHE key-switch + repack benchmarks |

Scaling rules: CKKS multiply/rotation/rescale scale roughly as `O(L · N log N)` (one
NTT per limb of size `N`); CKKS bootstrap scales with depth and ring; TFHE PBS scales as
`O(n · ell · N_acc log N_acc)`. Security parameters themselves are chosen by
`crag_bench.crypto_params.security` from the Homomorphic Encryption Standard tables
(`select_ckks_params`, `select_tfhe_params`), so the parameters the cost model is
calibrated against are the same parameters the suite *reports*.

The cost model is intended for **extrapolation and cross-design comparison on the op
axis**, not as a substitute for measured wall-clock — which is why Level-4 records are
explicitly tagged `is_extrapolated=True`.

---

## 6. Determinism

All randomness flows through `crag_bench.utils.seed.rng(seed)` /
`set_global_seed(seed)` (numpy + stdlib `random` + torch when present). Given a seed, a
run is reproducible: synthetic datasets are byte-identical, embeddings are cached and
deterministic (the hashing-embedding fallback is purely a function of text + dimension),
and timing uses median-over-repeats after warmup (`RunControl.repeats=5`, `warmup=1`,
`seed=1234` by default).
