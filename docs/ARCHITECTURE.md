# Architecture

`crag_bench` is built around one idea: **the whole benchmark is written against abstract
backend interfaces, never a concrete FHE library.** Swapping an analytical cost model for
real CKKS/TFHE is a one-line change in the `BackendSelection`, and the same op counts are
recorded by every backend so modeled and measured runs are directly comparable.

---

## Layered design

```
                 runner.cli  (crag-bench: run / report / list / probe)
                       │
                 runner.experiment  (dispatch by Level, write records.jsonl/csv/summary.json)
        ┌──────────────┼───────────────────────────────┐
   kernels (L1)   components (L2)            pipeline (L3 e2e, L4 compose)
        └──────────────┴───────────────┬───────────────┘
                                        │  (every op expressed against the ABCs)
                    backends.base  ── CKKSBackend / TFHEBackend / ConversionBackend (ABCs)
                                        │  + OpType, OpCounter, CT, BackendBundle
        ┌───────────────┬──────────────┼───────────────┬──────────────┐
   cost_model        numpy          tenseal          openfhe        concrete
   (modeled)       (emulated)     (real CKKS)   (real CKKS+TFHE)   (real TFHE)
        └───────────────┴──────────────┴───────────────┴──────────────┘
                                        │  built + degraded by
                                 backends.registry
```

- **Backend ABCs (`backends/base.py`)** define the homomorphic op set and the cost
  accounting (`OpType`, `OpCounter`, `CT` ciphertext handle, `BackendBundle`). Composite
  ops (`inner_sum`, `dot`, `matvec`, `sign`, `argmax_pair`) are provided in terms of the
  primitives, so every backend gets a consistent, op-counted implementation.
- **Three backend families** implement the ABCs:
  - `cost_model` — analytical, literature-calibrated; counts ops + accumulates
    `modeled_seconds`; `payload=None`, `decrypt`→`None`. Always available.
  - `numpy` — plaintext emulation with CKKS-style noise; real numerics for
    utility/correctness; `computes_values=True, is_real=False`.
  - `tenseal` / `openfhe` / `concrete` — real homomorphic evaluation; `is_real=True`.
    Optional imports are guarded so a missing library raises only inside the constructor.
- **The registry (`backends/registry.py`)** is the single place that knows the concrete
  classes. It probes availability, resolves `auto`, and **degrades gracefully** (real →
  numpy / cost-model) while recording the degradation in the bundle label.
- **A `BackendBundle`** is a coherent `(ckks, tfhe, conversion)` triple. Components and
  the pipeline take a bundle and never import a concrete backend.

The **invariant**: op counts are recorded identically by every backend; only the latency
*source* differs (modeled vs. emulated vs. measured). See
[`METHODOLOGY.md`](METHODOLOGY.md) §4.

---

## Module map

| Package | Responsibility |
| --- | --- |
| `backends/base.py` | `OpType`, `OpCounter`, `CT`, `BackendCapabilities`, `CKKS/TFHE/Conversion` ABCs, `BackendBundle` |
| `backends/cost_model.py` | analytical modeled backend + `CALIBRATION` table |
| `backends/numpy_backend.py` | plaintext-emulation backend (utility/correctness) |
| `backends/tenseal_ckks.py` | real CKKS via TenSEAL (Windows-friendly) |
| `backends/openfhe_ckks.py`, `openfhe_tfhe.py` | real CKKS + binFHE/TFHE (Linux/HPC) |
| `backends/concrete_tfhe.py` | real TFHE via Zama Concrete (Linux/WSL) |
| `backends/registry.py` | availability probing, `auto` resolution, `build_bundle`, `available_bundles` |
| `config/schema.py` | `Workload`, `DesignSpec`, `BackendSelection`, `Level`, `RunControl`, `ExperimentConfig` |
| `config/presets.py` | comparison designs (`make_designs`), per-level workload ladders |
| `crypto_params/security.py` | CKKS/TFHE parameter selection + key-size estimates (HE standard) |
| `kernels/` | Level-1 operator microbenchmarks (`ALL_KERNELS`, `run_kernel`) |
| `components/` | Level-2 RAG-stage benchmarks (`COMPONENTS`, `run_component`) |
| `pipeline/placement.py` | `PlacementEngine`: op-count → `Pi(S_j)` recommendation + break-even |
| `pipeline/rag_pipeline.py` | `ConfidentialRAGPipeline`: Level-3 end-to-end run |
| `pipeline/composition.py` | `analytical_compose`: Level-4 measured-basis → extrapolated record |
| `datasets/` | `RetrievalDataset`, synthetic + BEIR/MS MARCO/NQ loaders, embeddings (graceful) |
| `metrics/` | `OpOutcome`, `MeasurementRecord`, timing/memory, utility + crypto + leakage metrics |
| `reporting/` | aggregate records → LaTeX tables + matplotlib figures |
| `runner/experiment.py` | per-level dispatch, record sink (jsonl/csv/summary), provenance |
| `runner/cli.py` | `crag-bench` entry point (`run` / `report` / `list` / `probe`) |
| `utils/` | `seed`, `env` (provenance), `io`, `logging` |

---

## Data flow of one record

1. The runner resolves a `SecurityProfile` from the workload's `lambda` + depth and asks
   the registry for `BackendBundle`(s).
2. A kernel / component / pipeline runs the homomorphic work against the bundle, recording
   ops on `bundle.<sub>.counter` and timing via `time_repeat`, and returns an `OpOutcome`
   (Levels 1–2) or a `MeasurementRecord` (Level 3).
3. `metrics.crypto_metrics.aggregate_crypto` turns per-stage `StageResult`s into the
   `CryptoSystemsMetrics` headline; `metrics.leakage_metrics.build_leakage_profile`
   builds the `LeakageProfile`; utility is mapped onto `UtilityMetrics`.
4. The record — tagged `is_real_fhe` / `modeled` / `is_extrapolated` and carrying the
   captured environment + seed — is streamed to `records.jsonl`, accumulated into
   `records.csv`, and summarized in `summary.json`.
5. `reporting` aggregates records into the paper's tables and figures.
