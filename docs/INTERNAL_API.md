# Internal API Contract (authoritative)

Every module in `crag_bench` is built against the **spine** (already implemented) and the
signatures below. Do **not** change spine files; import from them. Conform to these exact
public names/signatures so parallel modules integrate without drift.

## Spine (already implemented — import, don't modify)

- `crag_bench.backends.base`:
  - `OpType` (enum), `ARITHMETIC_OPS/CONTROL_OPS/CONVERSION_OPS` (sets)
  - `OpCounter` — `.record(op, n=1, modeled_seconds=0.0)`, `.note_depth(d)`, `.snapshot()`,
    `.diff(baseline)`, `.merge(other)`, `.as_dict()`, `.category_counts()`, `.dominant_category()`,
    `.total(op)`, `.total_modeled_seconds()`
  - `CT(payload, slots, level, scale_bits, kind, meta)` — ciphertext handle
  - `CKKSParams`, `TFHEParams`, `BackendCapabilities`
  - `CKKSBackend` (ABC): `setup(params)`, `capabilities` (property), `encrypt(values, slots=None)->CT`,
    `decrypt(ct)->Any`, `add/sub(a,b)->CT`, `add_plain(a,values)->CT`, `mul(a,b)->CT`,
    `mul_plain(a,values)->CT`, `rotate(a,k)->CT`, `rescale(a)->CT`, `bootstrap(a)->CT`,
    `key_bytes()->int`; provided composites: `inner_sum(a,span=None)`, `dot(a,b,span=None)`, `matvec(rows,x,span=None)`.
    Has `self.counter: OpCounter`, `self.params`.
  - `TFHEBackend` (ABC): `setup(params)`, `capabilities`, `encrypt_int(v)->CT`, `decrypt_int(ct)->Any`,
    `add(a,b)`, `scalar_mul(a,c)`, `pbs(a,lut)`, `compare(a,b,op=">=")`, `mux(sel,a,b)`,
    `key_bytes()`; provided: `sign(a)`, `argmax_pair(a,b)`. Has `self.counter`, `self.params`.
  - `ConversionBackend` (ABC): `__init__(ckks, tfhe)`, `capabilities`, `ckks_to_tfhe(ct, n_values)->list[CT]`,
    `tfhe_to_ckks(cts, slots)->CT`. Has `self.counter`.
  - `BackendBundle(label, ckks, tfhe, conversion)` — `.combined_counter`, `.reset_counters()`, `.total_key_bytes()`.
  - `estimate_bytes(obj)->int`.

- `crag_bench.config.schema`: `Workload(D,d,k,T_max,L_max,b,lam,hidden,layers,heads,vocab,vocab_subset,name)`,
  `DesignSpec(kind, placement, description)` with `.STAGES`, `.scheme_for(stage)`, `.conversion_boundaries()`,
  `DesignKind`, `BackendKind`, `BackendSelection`, `Level`, `RunControl`, `ExperimentConfig`.
- `crag_bench.config.presets`: `make_designs()->dict[str,DesignSpec]`, `WORKLOADS_BY_LEVEL`, `*_workloads()`.
- `crag_bench.crypto_params.security`: `resolve_security(lam, mult_depth, enable_bootstrap)->SecurityProfile`,
  `select_ckks_params(...)`, `select_tfhe_params(...)`, `ckks_keymaterial_bytes(p)`, `tfhe_keymaterial_bytes(p)`.
- `crag_bench.backends.registry`: `build_bundle(selection, security=None, label=None)->BackendBundle`,
  `available_bundles(security=None)->dict[str,BackendBundle]`, `probe_availability()->dict`.
- `crag_bench.metrics`: `OpOutcome`, `MeasurementRecord`, `CryptoSystemsMetrics`, `StageResult`,
  `UtilityMetrics`, `LeakageProfile`, `TimingStats`, `MemoryStats`, `timer`, `time_repeat`, `memory_probe`.

`OpOutcome(name, scheme, stage, timing:TimingStats, counter:OpCounter, modeled, is_real_fhe, correct,
error, memory:MemoryStats, ciphertext_count, comm_bytes, utility:dict, extra:dict)`, `.latency_s`.

## STAGE NAMES (canonical, 6 stages)
`s1_query_embed, s2_similarity, s3_topk, s4_context, s5_generation, s6_token_control`

---

## Backends to implement (`crag_bench/backends/`)

All concrete backends subclass the spine ABCs and **record op counts identically**.
Real ops compute and count; cost-model ops only count + accumulate `modeled_seconds`;
numpy ops compute real numerics (CKKS adds calibrated noise) and count.

### `cost_model.py` — `CostModelCKKS(CKKSParams)`, `CostModelTFHE(TFHEParams)`, `CostModelConversion(ckks,tfhe)`
Analytical, literature-calibrated. `payload=None`, `decrypt` returns `None`. Every op records its
`OpType` and adds a modeled latency from a calibration table scaled by ring dim / lwe dim. Provide a
module-level `CALIBRATION` dict (per-op seconds at a reference parameter set) with citations in comments
(OpenFHE CKKS: mul/rotate/rescale ~ms at N=2^16; bootstrap ~tens of seconds amortized; TFHE PBS ~5-15ms;
keyswitch/conversion costs). Latencies must scale sensibly with `ring_dim`, `mult_depth`, `lwe_dim`,
`pbs_level`. `capabilities.is_real=False, computes_values=False`.

### `numpy_backend.py` — `NumpyCKKS`, `NumpyTFHE`, `NumpyConversion`
Plaintext emulation for **utility + correctness**. CKKS `CT.payload` is an `np.ndarray` of slots;
`mul`/`add` operate elementwise; `rotate(a,k)` is `np.roll(payload, -k)`; `inner_sum` reduces; `decrypt`
returns the array. Inject CKKS-style approximation noise controlled by `scale_bits` (e.g. relative noise
~2**-scale_bits, accumulating with depth) so `score_*` error metrics are non-trivial. TFHE payload is an int;
`pbs` applies the LUT exactly; `compare` returns 0/1 exactly; `mux` selects. Conversion moves values between
array slots and ints losslessly (counts EXTRACT/REPACK/KEYSWITCH). `computes_values=True, is_real=False`.

### `tenseal_ckks.py` — `TenSEALCKKS(CKKSParams)`
REAL CKKS via `tenseal`. Guard `import tenseal` (raise clear ImportError if missing). Build a CKKS context
from params (poly_modulus_degree=ring_dim capped to a TenSEAL-supported value e.g. <=16384 unless memory
allows; coeff_mod_bit_sizes from first_mod/scale/depth; global_scale=2**scale_bits; generate galois+relin keys).
`encrypt`->`ts.ckks_vector`. Implement add/sub/mul/mul_plain/add_plain/rotate(use vector rotation)/dot via
`.dot`. `rescale`/`bootstrap`: TenSEAL rescales automatically — record the op (no-op compute) so counts match.
`decrypt`->`.decrypt()`. `key_bytes` from serialized context size. `computes_values=True, is_real=True`.
**Cap ring_dim to a value that constructs quickly; if params exceed support, downshift and note in capabilities.**

### `openfhe_ckks.py` — `OpenFHECKKS(CKKSParams)`  and  `openfhe_tfhe.py` — `OpenFHETFHE(TFHEParams)`
REAL via `openfhe` (CKKS CryptoContext; binFHE for TFHE). Guard imports; if the native extension is absent
(`from openfhe.openfhe import *` fails) raise ImportError so the registry degrades. Implement the full op set;
binFHE: `EvalBinGate`, `EvalDecomp`, bootstrapping for PBS/compare. Record op counts.

### `concrete_tfhe.py` — `ConcreteTFHE(TFHEParams)`
REAL TFHE via Zama `concrete.fhe` (Linux/WSL). Guard import. Compile small circuits for compare/pbs/mux over
the configured precision; measure. Record op counts. Document the WSL/Linux requirement in the module docstring.

---

## Kernels (`crag_bench/kernels/`) — Level 1
Functions measuring isolated operators. Each returns `OpOutcome`. Signature pattern:

```python
def bench_<name>(bundle: BackendBundle, workload: Workload, *, repeats=5, warmup=1) -> OpOutcome
```
Use `bundle.reset_counters()`; snapshot counter; run op inside `time_repeat(fn, repeats, warmup)`;
set `outcome.counter = bundle.<sub>.counter.diff(baseline)`; set `modeled=not is_real`, `is_real_fhe`,
correctness vs numpy where possible, and `outcome.timing`.

- `ckks_kernels.py`: `bench_ckks_dot`, `bench_ckks_matvec`, `bench_ckks_rotation`, `bench_ckks_rescale`,
  `bench_ckks_mul`, `bench_ckks_bootstrap`, plus `CKKS_KERNELS: dict[str, fn]`.
- `tfhe_kernels.py`: `bench_tfhe_compare`, `bench_tfhe_pbs_lut`, `bench_tfhe_argmax`, `bench_tfhe_mux`,
  plus `TFHE_KERNELS`.
- `conversion.py`: `bench_ckks_to_tfhe`, `bench_tfhe_to_ckks`, plus `CONVERSION_KERNELS`.
- `__init__.py`: `ALL_KERNELS: dict[str, fn]` merging the three, and `run_kernel(name, bundle, workload, **kw)`.

## Components (`crag_bench/components/`) — Level 2
Each returns `OpOutcome` with `.stage` set and `.utility` populated. Signatures:

- `similarity.py`: `run_similarity(bundle, workload, *, doc_emb=None, query_emb=None, metric="cosine", repeats=3, warmup=1) -> OpOutcome`
  (encrypted scoring of 1 query vs D docs of dim d; if emb omitted, synth random; utility: score_mae/rmse/max_abs_err/cosine vs plaintext). stage="s2_similarity".
- `topk.py`: `run_topk(bundle, scores, k, *, design_scheme="tfhe", repeats=3, warmup=1) -> OpOutcome`
  (`scores`: 1D np array of plaintext scores to select top-k from; emulate encrypted selection via the chosen
  scheme; utility: topk_agreement (set overlap vs true top-k), rank_kendall_tau). stage="s3_topk".
- `context_assembly.py`: `run_context_assembly(bundle, workload, *, scheme="tfhe", repeats=3, warmup=1) -> OpOutcome`
  (oblivious selection of k contexts into T_max fixed slots with padding; counts conversions/MUX; utility:
  padding_ratio, fixed_slots). stage="s4_context".
- `generation_block.py`: `run_generation_block(bundle, workload, *, n_tokens=1, repeats=2, warmup=1) -> OpOutcome`
  (one transformer block: QKV+attn+FFN matvecs under CKKS at hidden size; counts muls/rotations/rescales/
  bootstraps + depth; memory). stage="s5_generation".
- `token_control.py`: `run_token_control(bundle, workload, *, scheme="tfhe", repeats=3, warmup=1) -> OpOutcome`
  (argmax/sampling-proxy + stopping over vocab_subset; PBS count; utility: token decision correctness vs plaintext argmax). stage="s6_token_control".
- `__init__.py`: `COMPONENTS: dict[str, fn]`, and a `run_component(name, bundle, workload, **kw)`.

## Datasets (`crag_bench/datasets/`)
- `base.py`: `@dataclass RetrievalDataset(name, corpus: list[tuple[str,str]], queries: list[tuple[str,str]],
  qrels: dict[str,set[str]], doc_emb: np.ndarray|None, query_emb: np.ndarray|None)`. Methods:
  `subsample(n_docs=None, n_queries=None, seed=0)->RetrievalDataset`, `ensure_embeddings(model=None, dim=None)`,
  `num_docs`, `num_queries`. A `DATASET_REGISTRY: dict[str, callable]` mapping id->loader.
- `synthetic.py`: `make_synthetic(D, d, n_queries=20, k_relevant=5, n_clusters=10, seed=0)->RetrievalDataset`
  with planted relevant docs (so recall@k is meaningful). Registered ids: `synthetic`.
- `embeddings.py`: `embed_texts(texts, model_name="sentence-transformers/all-MiniLM-L6-v2", batch_size=64,
  cache_dir="results/emb_cache")->np.ndarray`. Graceful: if torch/ST/network unavailable, fall back to a
  deterministic hashing embedding of fixed `dim` (log a warning). `default_dim(model_name)->int`.
- `beir.py`: loaders for `scifact, nfcorpus, fiqa, arguana, scidocs, trec-covid, hotpotqa` via `ir_datasets`
  or HF `datasets`/BEIR; cache to disk; on failure fall back to `make_synthetic` sized similarly + warn. Register all ids.
- `msmarco.py`: `msmarco` (passage, subsampled) loader; fallback to synthetic. `nq.py`: `nq` loader; fallback.
  Register ids `msmarco`, `nq`.
- `__init__.py`: expose `RetrievalDataset`, `load_dataset(name, **kw)`, `DATASET_REGISTRY`, `make_synthetic`.

## Metrics helpers (`crag_bench/metrics/`)
- `utility_metrics.py`: `recall_at_k(retrieved, relevant, k)`, `ndcg_at_k(retrieved, relevant, k)`,
  `mrr(retrieved, relevant)`, `topk_set_agreement(approx_idx, true_idx)`, `kendall_tau(a,b)`, `spearman(a,b)`,
  `ckks_numerical_error(approx: np.ndarray, exact: np.ndarray)->dict(mae,rmse,max_abs_err,cosine)`,
  `token_agreement(approx_tokens, exact_tokens)`.
- `crypto_metrics.py`: `stage_result_from_outcome(outcome: OpOutcome, scheme: str)->StageResult`,
  `aggregate_crypto(stage_results: list[StageResult], *, eval_key_bytes=0, batch=1)->CryptoSystemsMetrics`.
  Pull rotations/muls/rescales/bootstraps/pbs/conversions from `OpCounter.counts` using `OpType` keys.
- `leakage_metrics.py`: `build_leakage_profile(design: DesignSpec, workload: Workload, *, conversions:int,
  secret_branches:int, branches_neutralized:int, data_independent=True, extra_leakage=None)->LeakageProfile`.
  `L_BASE_KEYS=("lambda","D","d","k","T_max","L_max","b","ct_sizes","op_schedule","padded_access","coarse_time")`.
  `PROTECTED_ASSETS=[...]` from Sec.4.1. Compute base_leakage dict from the workload.

## Pipeline (`crag_bench/pipeline/`)
- `placement.py`: `class PlacementEngine`: `__init__(design: DesignSpec)`; `scheme_for(stage)`;
  `conversion_boundaries()`; `classify(op_counts)->'arithmetic'|'control'|'conversion'`;
  `recommend(stage_dominance: dict[str,str])->dict[str,str]` returning Pi(S_j) in {CKKS,TFHE,Hybrid,Boundary};
  `break_even(ckks_cost, tfhe_cost)` helpers. Also `STAGE_TO_COMPONENT: dict[stage, component_name]`.
- `rag_pipeline.py`: `class ConfidentialRAGPipeline(bundle, design, *, dataset=None)`:
  `run(workload, *, repeats=3, warmup=1)->MeasurementRecord` executing the 6 stages via components,
  building StageResults, aggregating crypto via `aggregate_crypto`, utility from retrieval on the dataset,
  and leakage via `build_leakage_profile`. Set `is_real_fhe` from bundle, `is_extrapolated=False`.
- `composition.py`: `analytical_compose(component_outcomes: dict[str,OpOutcome], workload, design, bundle)
  ->MeasurementRecord` for Level 4: scale measured component costs to large workload (similarity ~O(D*d),
  topk ~O(D log D) or O(D) PBS, generation ~O(layers * tokens * hidden^2), token control ~O(L_max*vocab_subset)),
  mark `is_extrapolated=True`, keep measured pieces separate in `extra["measured_basis"]`.
- `__init__.py`: export `PlacementEngine`, `ConfidentialRAGPipeline`, `analytical_compose`.

## Reporting (`crag_bench/reporting/`)
- `aggregate.py`: `load_records(path)->list[dict]` (JSONL/JSON), `to_dataframe(records)->pd.DataFrame`
  (use `MeasurementRecord.flatten` shape), `summarize(df)`, `find_break_even(df, ...)`.
- `tables.py`: emit LaTeX to a string/file. `operator_map_table()`, `benchmark_template_table()`,
  `results_table(df, level)`, `design_comparison_table(df)`. Match the paper's `tabular` style; escape `_`.
- `figures.py`: matplotlib (Agg backend). `scaling_curves(df, x="wl_D", out=...)`, `breakeven_plot(...)`,
  `pareto_latency_utility(df, ...)`, `per_stage_breakdown(record, ...)`, `conversion_overhead(df, ...)`.
  Save both `.pdf` and `.png` at 300 dpi to `results/figures/`.

## Runner (`crag_bench/runner/`)
- `experiment.py`: `run_experiment(config: ExperimentConfig)->list[MeasurementRecord]` dispatching by
  `config.level`: kernel->run all kernels per backend/workload; component->run all components per
  design/workload; small_e2e->ConfidentialRAGPipeline on datasets; large->components(measured)+analytical_compose.
  Writes `results/<name>/records.jsonl`, `summary.json`, `records.csv`, captures env+seed. `run_config_file(path)`.
- `cli.py`: `main()` argparse: subcommands `run` (`--config|--level|--backend|--designs|--datasets|--out|--repeats`),
  `report` (`--results --out`), `list`, `probe`. Entry point `crag-bench`.
- `__init__.py`: export `run_experiment`, `run_config_file`.

## Conventions
- Pure-numpy where possible; guard every optional import; never let `import crag_bench` fail.
- All randomness via `crag_bench.utils.seed.rng(seed)`.
- Use `time_repeat`/`timer` for measurement; `memory_probe` for memory.
- Cost-model outcomes set `modeled=True`; real outcomes set `is_real_fhe=True`.
- Keep functions deterministic given a seed. Docstrings cite the relevant paper section.
