"""Experiment driver: turn an :class:`ExperimentConfig` into measurement records (Sec. 6).

This is the top of the benchmark stack: it dispatches one of the four ladder levels
(Sec. 6.1), iterates the right backends / designs / workloads / datasets, runs the
already-implemented kernels (Level 1), components (Level 2), end-to-end pipeline
(Level 3) or analytical composition (Level 4), and serialises every resulting
:class:`~crag_bench.metrics.MeasurementRecord` to disk under
``<output_dir>/<name>/`` as ``records.jsonl`` (append-only), ``summary.json``, and a
flattened ``records.csv``.

The runner owns *no* cryptography and *no* metric logic of its own -- it is pure wiring
over the spine:

  * Backends come from :func:`crag_bench.backends.registry.build_bundle` /
    :func:`available_bundles`, parameterised by a
    :class:`~crag_bench.crypto_params.security.SecurityProfile` resolved from each
    workload's ``lam`` / depth.
  * Kernels / components come from the canonical registries
    (:data:`crag_bench.kernels.ALL_KERNELS`, :data:`crag_bench.components.COMPONENTS`).
  * The Level-1 / Level-2 :class:`OpOutcome`\\ s are wrapped into single-stage
    :class:`MeasurementRecord`\\ s; Level 3 delegates to
    :class:`~crag_bench.pipeline.rag_pipeline.ConfidentialRAGPipeline`; Level 4 measures
    the components at sampled sizes and scales them with
    :func:`~crag_bench.pipeline.composition.analytical_compose`.

Provenance: every record carries the captured environment
(:func:`crag_bench.utils.env.capture_env`) and the global seed
(:func:`crag_bench.utils.seed.set_global_seed`); randomness is deterministic given the
seed (Sec. 6 reproducibility requirement).
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional

from ..backends.base import BackendBundle
from ..backends.registry import available_bundles, build_bundle
from ..components import COMPONENTS, run_component
from ..config.presets import WORKLOADS_BY_LEVEL, make_designs
from ..config.schema import (
    BackendKind,
    BackendSelection,
    DesignSpec,
    ExperimentConfig,
    Level,
    Workload,
)
from ..crypto_params.security import SecurityProfile, resolve_security
from ..kernels import ALL_KERNELS
from ..metrics import MeasurementRecord, OpOutcome
from ..metrics.crypto_metrics import aggregate_crypto, stage_result_from_outcome
from ..metrics.leakage_metrics import build_leakage_profile
from ..metrics.results import UtilityMetrics
from ..utils.env import capture_env
from ..utils.io import append_jsonl, ensure_dir, load_yaml, write_csv, write_json
from ..utils.logging import get_logger
from ..utils.seed import set_global_seed

_log = get_logger("crag_bench.runner")


# Component name -> canonical RAG stage it realises (the component is the unit of
# measurement at Level 2). Used to forward the design's per-stage scheme to the component.
_COMPONENT_STAGE: Dict[str, str] = {
    "similarity": "s2_similarity",
    "topk": "s3_topk",
    "context_assembly": "s4_context",
    "generation_block": "s5_generation",
    "token_control": "s6_token_control",
}


# --------------------------------------------------------------------------------------
# Security resolution per workload
# --------------------------------------------------------------------------------------
def _security_for_workload(workload: Workload) -> SecurityProfile:
    """Resolve a (CKKS, TFHE) parameter pair from a workload's lambda + a depth heuristic.

    The multiplicative depth a workload needs is dominated by the generation block, which
    scales with the number of transformer layers; we cap it to a sensible range so the
    ring dimension chosen by :func:`select_ckks_params` stays tabulated. Bootstrapping is
    enabled when the implied depth exceeds the single-bootstrap budget (Sec. 6.2).
    """
    layers = max(1, int(getattr(workload, "layers", 1)))
    # Each block consumes a few CKKS levels (QKV, attention, FFN); reserve a conservative
    # per-block depth and clamp so the HE-standard ring table is not exceeded.
    depth = min(30, max(6, 2 * layers))
    enable_boot = depth > 12
    return resolve_security(lam=int(workload.lam), mult_depth=depth,
                            enable_bootstrap=enable_boot)


# --------------------------------------------------------------------------------------
# Backend bundle selection
# --------------------------------------------------------------------------------------
def _bundles_for_config(config: ExperimentConfig,
                        security: SecurityProfile) -> Dict[str, BackendBundle]:
    """Return the backend bundles a run should iterate over.

    When the config's :class:`BackendSelection` is fully ``AUTO`` (the default), every
    practical bundle from :func:`available_bundles` is used so a single run spans
    cost-model, numpy, and any real backends present. Otherwise the explicit selection is
    honoured and a single bundle is built (graceful degradation handled by the registry).
    """
    sel = config.backends
    fully_auto = (sel.ckks == BackendKind.AUTO and sel.tfhe == BackendKind.AUTO
                  and sel.conversion == BackendKind.AUTO)
    if fully_auto:
        return available_bundles(security)
    bundle = build_bundle(sel, security)
    return {bundle.label: bundle}


# --------------------------------------------------------------------------------------
# Wrapping a single OpOutcome into a MeasurementRecord
# --------------------------------------------------------------------------------------
def _record_from_outcome(
    outcome: OpOutcome,
    *,
    level: Level,
    design: str,
    backend_label: str,
    workload: Workload,
    component: str,
    dataset: str = "synthetic",
    seed: int = 0,
    env: Optional[dict] = None,
) -> MeasurementRecord:
    """Wrap one kernel/component :class:`OpOutcome` into a single-stage record (Sec. 6.3).

    The single measured stage is aggregated through :func:`aggregate_crypto` (so the
    crypto/systems headline counters are derived identically to the pipeline), the
    outcome's utility dict is mapped onto :class:`UtilityMetrics`, and a minimal leakage
    profile is built from the design + workload. ``is_real_fhe`` follows the outcome; the
    record is not extrapolated.
    """
    scheme = outcome.scheme or "ckks"
    stage = outcome.stage or component
    stage_result = stage_result_from_outcome(outcome, scheme=scheme)
    if not stage_result.stage:
        stage_result.stage = stage
    crypto = aggregate_crypto([stage_result], eval_key_bytes=0,
                              batch=max(1, int(workload.b)))

    util = _utility_from_outcome(outcome)

    design_spec = _design_lookup(design)
    leakage = build_leakage_profile(
        design_spec, workload,
        conversions=stage_result.conversions,
        secret_branches=1 if scheme in ("tfhe", "hybrid") else 0,
        branches_neutralized=1 if scheme in ("tfhe", "hybrid") else 0,
        data_independent=True,
    )

    rec = MeasurementRecord(
        level=level.value,
        design=design,
        backend_label=backend_label,
        workload=workload.to_dict(),
        dataset=dataset,
        component=component,
        crypto=crypto,
        utility=util,
        leakage=leakage,
        is_real_fhe=bool(outcome.is_real_fhe),
        is_extrapolated=False,
        seed=int(seed),
        env=dict(env or {}),
    )
    rec.extra.update({
        "outcome": outcome.to_dict(),
        "modeled": bool(outcome.modeled),
    })
    return rec


def _utility_from_outcome(outcome: OpOutcome) -> UtilityMetrics:
    """Map an outcome's free-form ``utility`` dict onto the typed :class:`UtilityMetrics`."""
    u = outcome.utility or {}
    um = UtilityMetrics()
    for field_name in (
        "recall_at_k", "ndcg_at_k", "mrr", "topk_agreement", "rank_kendall_tau",
        "rank_spearman", "exact_match", "token_agreement",
        "score_mae", "score_rmse", "score_max_abs_err", "score_cosine",
    ):
        if field_name in u and u[field_name] is not None:
            setattr(um, field_name, u[field_name])
    return um


_DESIGN_CACHE: Optional[Dict[str, DesignSpec]] = None


def _design_lookup(name: str) -> DesignSpec:
    """Return the named :class:`DesignSpec` (cached), defaulting to the proposed hybrid."""
    global _DESIGN_CACHE
    if _DESIGN_CACHE is None:
        _DESIGN_CACHE = make_designs()
    if name in _DESIGN_CACHE:
        return _DESIGN_CACHE[name]
    # Fall back to the proposed stage-aware hybrid so leakage accounting stays defined.
    from ..config.schema import DesignKind
    return _DESIGN_CACHE.get(DesignKind.TFHE_ASSISTED.value,
                             next(iter(_DESIGN_CACHE.values())))


# --------------------------------------------------------------------------------------
# Output sink
# --------------------------------------------------------------------------------------
class _RecordSink:
    """Append-only writer for the three per-run output files.

    Each record is streamed to ``records.jsonl`` as it is produced (so a long run is
    crash-resilient), accumulated in memory for the flattened ``records.csv``, and the
    full set is summarised into ``summary.json`` at :meth:`finalize`.
    """

    def __init__(self, out_dir: str, config: ExperimentConfig) -> None:
        self.out_dir = ensure_dir(out_dir)
        self.config = config
        self.jsonl_path = os.path.join(out_dir, "records.jsonl")
        self.csv_path = os.path.join(out_dir, "records.csv")
        self.summary_path = os.path.join(out_dir, "summary.json")
        self.records: List[MeasurementRecord] = []
        # Fresh run: truncate any previous JSONL so re-running a config is idempotent.
        if os.path.exists(self.jsonl_path):
            os.remove(self.jsonl_path)

    def add(self, record: MeasurementRecord) -> None:
        self.records.append(record)
        append_jsonl(self.jsonl_path, record.to_dict())

    def finalize(self) -> None:
        rows = [r.flatten() for r in self.records]
        write_csv(self.csv_path, rows)
        write_json(self.summary_path, self._summary())

    def _summary(self) -> dict:
        n_modeled = sum(1 for r in self.records if r.crypto.modeled)
        n_real = sum(1 for r in self.records if r.is_real_fhe)
        n_extrap = sum(1 for r in self.records if r.is_extrapolated)
        backends = sorted({r.backend_label for r in self.records})
        designs = sorted({r.design for r in self.records})
        components = sorted({r.component for r in self.records if r.component})
        return {
            "name": self.config.name,
            "level": self.config.level.value,
            "fingerprint": self.config.fingerprint(),
            "n_records": len(self.records),
            "n_modeled": n_modeled,
            "n_real_fhe": n_real,
            "n_extrapolated": n_extrap,
            "backends": backends,
            "designs": designs,
            "components": components,
            "datasets": sorted({r.dataset for r in self.records}),
            "config": self.config.to_dict(),
            "env": capture_env(),
        }


# --------------------------------------------------------------------------------------
# Per-level dispatch
# --------------------------------------------------------------------------------------
def _level1_kernel(config: ExperimentConfig, sink: _RecordSink, env: dict) -> None:
    """Level 1: run every kernel on every backend bundle, per workload (Sec. 6.1)."""
    repeats = config.control.repeats
    warmup = config.control.warmup
    for workload in config.workloads:
        security = _security_for_workload(workload)
        bundles = _bundles_for_config(config, security)
        for label, bundle in bundles.items():
            for kname, kfn in ALL_KERNELS.items():
                try:
                    outcome = kfn(bundle, workload, repeats=repeats, warmup=warmup)
                except Exception as exc:  # pragma: no cover - defensive per-kernel guard
                    _log.warning("kernel %s on %s/%s failed: %s",
                                 kname, label, workload.label(), exc)
                    continue
                rec = _record_from_outcome(
                    outcome, level=Level.KERNEL, design="n/a",
                    backend_label=bundle.label, workload=workload,
                    component=kname, dataset="synthetic",
                    seed=config.control.seed, env=env,
                )
                sink.add(rec)


def _level2_component(config: ExperimentConfig, sink: _RecordSink, env: dict) -> None:
    """Level 2: run every component per design + workload, forwarding the design scheme."""
    repeats = config.control.repeats
    warmup = config.control.warmup
    designs = config.designs or list(make_designs().values())
    for design in designs:
        for workload in config.workloads:
            security = _security_for_workload(workload)
            bundles = _bundles_for_config(config, security)
            for label, bundle in bundles.items():
                for cname in COMPONENTS:
                    kw = _component_kwargs(cname, design, repeats, warmup)
                    try:
                        outcome = run_component(cname, bundle, workload, **kw)
                    except Exception as exc:  # pragma: no cover - defensive
                        _log.warning("component %s on %s/%s/%s failed: %s",
                                     cname, design.kind.value, label,
                                     workload.label(), exc)
                        continue
                    rec = _record_from_outcome(
                        outcome, level=Level.COMPONENT, design=design.kind.value,
                        backend_label=bundle.label, workload=workload,
                        component=cname, dataset="synthetic",
                        seed=config.control.seed, env=env,
                    )
                    sink.add(rec)


def _component_kwargs(cname: str, design: DesignSpec, repeats: int, warmup: int) -> dict:
    """Build the keyword arguments for a component, forwarding the design's stage scheme.

    ``topk`` receives the stage scheme as ``design_scheme``; ``context_assembly`` and
    ``token_control`` receive it as ``scheme``; the CKKS-fixed components ignore it. The
    score array ``topk`` selects from is derived by the component registry itself.
    """
    kw: dict = {"repeats": repeats, "warmup": warmup}
    stage = _COMPONENT_STAGE.get(cname)
    scheme = design.scheme_for(stage) if stage else "ckks"
    if cname == "topk":
        kw["design_scheme"] = scheme
    elif cname in ("similarity", "context_assembly", "token_control"):
        kw["scheme"] = scheme
    elif cname == "generation_block":
        # generation_block honors the s5 scheme (CKKS arithmetic vs. TFHE integer matvecs).
        kw["scheme"] = scheme
        kw["repeats"] = max(1, repeats)
    return kw


def _level3_small_e2e(config: ExperimentConfig, sink: _RecordSink, env: dict) -> None:
    """Level 3: bounded end-to-end RAG per design x dataset x workload (Sec. 6.1)."""
    from ..datasets import load_dataset
    from ..pipeline import ConfidentialRAGPipeline

    repeats = config.control.repeats
    warmup = config.control.warmup
    designs = config.designs or list(make_designs().values())
    dataset_ids = config.datasets or ["synthetic"]

    for design in designs:
        for dsid in dataset_ids:
            for workload in config.workloads:
                dataset = _load_dataset_safe(load_dataset, dsid, workload)
                security = _security_for_workload(workload)
                bundles = _bundles_for_config(config, security)
                for label, bundle in bundles.items():
                    pipeline = ConfidentialRAGPipeline(bundle, design, dataset=dataset)
                    try:
                        rec = pipeline.run(workload, repeats=repeats, warmup=warmup)
                    except Exception as exc:  # pragma: no cover - defensive
                        _log.warning("e2e %s/%s/%s/%s failed: %s",
                                     design.kind.value, dsid, label,
                                     workload.label(), exc)
                        continue
                    rec.seed = config.control.seed
                    rec.env = dict(env)
                    rec.dataset = dataset.name if dataset is not None else dsid
                    sink.add(rec)


def _load_dataset_safe(load_dataset, dsid: str, workload: Workload):
    """Load a dataset by id, sized to the workload; fall back to synthetic on any failure."""
    try:
        if dsid == "synthetic":
            ds = load_dataset("synthetic", D=int(workload.D), d=int(workload.d),
                              k_relevant=int(workload.k), seed=0)
        else:
            ds = load_dataset(dsid, max_docs=int(workload.D), seed=0)
    except Exception as exc:  # pragma: no cover - graceful dataset fallback
        _log.warning("dataset %r load failed (%s); using synthetic", dsid, exc)
        from ..datasets import make_synthetic
        ds = make_synthetic(D=int(workload.D), d=int(workload.d),
                            k_relevant=int(workload.k), seed=0)
    try:
        ds.ensure_embeddings(dim=int(workload.d))
    except Exception:  # pragma: no cover - embeddings are best-effort
        pass
    return ds


# Components measured at a *sampled* (tractable) size for the Level-4 basis. Conversion
# kernels supply the boundary basis carried through unscaled by analytical_compose.
_LARGE_BASIS_COMPONENTS = ("similarity", "topk", "context_assembly",
                           "generation_block", "token_control")


def _level4_large(config: ExperimentConfig, sink: _RecordSink, env: dict) -> None:
    """Level 4: measure components at sampled sizes, then analytically scale (Sec. 6.1).

    For each design the components are measured once at a *tractable sampled* workload
    (derived from the large target by capping ``|D|`` and the model shape) on a single
    bundle; those measured records are kept verbatim, then
    :func:`analytical_compose` scales them to each large workload and emits an
    ``is_extrapolated=True`` record.
    """
    from ..kernels.conversion import bench_ckks_to_tfhe, bench_tfhe_to_ckks
    from ..pipeline import analytical_compose

    repeats = config.control.repeats
    warmup = config.control.warmup
    designs = config.designs or list(make_designs().values())

    for design in designs:
        for workload in config.workloads:
            sampled = _sampled_workload(workload)
            security = _security_for_workload(sampled)
            bundles = _bundles_for_config(config, security)
            for label, bundle in bundles.items():
                # -- measure each component once at the sampled size --------------------
                outcomes: Dict[str, OpOutcome] = {}
                for cname in _LARGE_BASIS_COMPONENTS:
                    kw = _component_kwargs(cname, design, repeats, warmup)
                    try:
                        outcome = run_component(cname, bundle, sampled, **kw)
                    except Exception as exc:  # pragma: no cover - defensive
                        _log.warning("level4 basis component %s failed: %s", cname, exc)
                        continue
                    outcomes[cname] = outcome
                    # Keep the measured (non-extrapolated) basis record.
                    measured = _record_from_outcome(
                        outcome, level=Level.LARGE, design=design.kind.value,
                        backend_label=bundle.label, workload=sampled,
                        component=cname, dataset="synthetic",
                        seed=config.control.seed, env=env,
                    )
                    measured.extra["measured_basis"] = True
                    sink.add(measured)

                # -- measure the conversion boundaries (unscaled basis) -----------------
                try:
                    outcomes["ckks_to_tfhe"] = bench_ckks_to_tfhe(
                        bundle, sampled, repeats=repeats, warmup=warmup)
                    outcomes["tfhe_to_ckks"] = bench_tfhe_to_ckks(
                        bundle, sampled, repeats=repeats, warmup=warmup)
                except Exception as exc:  # pragma: no cover - defensive
                    _log.warning("level4 conversion basis failed: %s", exc)

                # -- analytically scale to the large workload ---------------------------
                try:
                    rec = analytical_compose(outcomes, workload, design, bundle)
                except Exception as exc:  # pragma: no cover - defensive
                    _log.warning("analytical_compose %s/%s/%s failed: %s",
                                 design.kind.value, label, workload.label(), exc)
                    continue
                rec.seed = config.control.seed
                rec.env = dict(env)
                sink.add(rec)


def _sampled_workload(workload: Workload) -> Workload:
    """Derive a tractable sampled workload from a large target (Sec. 6.1, Level 4 basis).

    The corpus size, model shape, and sequence lengths are capped so the components run in
    seconds; the original large fields drive the scaling inside
    :func:`analytical_compose` (which reads the sampled sizes from each outcome's extra).
    """
    d = min(int(workload.d), 512)
    hidden = min(int(workload.hidden), 256)
    return Workload(
        D=min(int(workload.D), 256),
        d=d,
        k=int(workload.k),
        T_max=min(int(workload.T_max), 64),
        L_max=min(int(workload.L_max), 16),
        b=int(workload.b),
        lam=int(workload.lam),
        hidden=hidden,
        layers=min(int(workload.layers), 2),
        heads=int(workload.heads),
        vocab=int(workload.vocab),
        vocab_subset=min(int(workload.vocab_subset), 128),
        name=f"{workload.label()}__sampled",
    )


_DISPATCH = {
    Level.KERNEL: _level1_kernel,
    Level.COMPONENT: _level2_component,
    Level.SMALL_E2E: _level3_small_e2e,
    Level.LARGE: _level4_large,
}


# --------------------------------------------------------------------------------------
# Public entry points
# --------------------------------------------------------------------------------------
def run_experiment(config: ExperimentConfig) -> List[MeasurementRecord]:
    """Run an experiment end-to-end and return its measurement records (Sec. 6).

    Dispatches on ``config.level``:

    * ``KERNEL``    -- every kernel on every backend bundle, per workload.
    * ``COMPONENT`` -- every component per design + workload (design scheme forwarded).
    * ``SMALL_E2E`` -- the full :class:`ConfidentialRAGPipeline` per design x dataset x
      workload.
    * ``LARGE``     -- components measured at sampled sizes then scaled via
      :func:`analytical_compose`, keeping the measured basis records too.

    Outputs are written under ``<config.output_dir>/<config.name>/`` as ``records.jsonl``
    (append-only), ``summary.json``, and ``records.csv`` (flattened). The global seed is
    set and the environment captured into every record for reproducibility / provenance.
    """
    set_global_seed(config.control.seed)
    env = capture_env()

    # Ensure the level has workloads; default to the level's preset ladder otherwise.
    if not config.workloads:
        config.workloads = list(WORKLOADS_BY_LEVEL[config.level]())

    out_dir = os.path.join(config.output_dir, config.name)
    sink = _RecordSink(out_dir, config)

    _log.info("running experiment %r (level=%s) -> %s",
              config.name, config.level.value, out_dir)
    _DISPATCH[config.level](config, sink, env)
    sink.finalize()
    _log.info("experiment %r produced %d records", config.name, len(sink.records))
    return sink.records


def run_config_file(path: str) -> List[MeasurementRecord]:
    """Load a YAML config from ``path``, build an :class:`ExperimentConfig`, and run it.

    The YAML maps directly onto :meth:`ExperimentConfig.from_dict` (name, level, backends,
    designs, workloads, datasets, control, output_dir, extra). Returns the produced
    measurement records.
    """
    raw = load_yaml(path)
    if not isinstance(raw, dict):
        raise ValueError(f"config file {path!r} did not parse to a mapping")
    config = ExperimentConfig.from_dict(raw)
    return run_experiment(config)
