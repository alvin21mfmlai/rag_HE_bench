"""End-to-end confidential-RAG pipeline (Level 3; Sec. 5 / Sec. 6.1).

This module wires the Level-2 components (:mod:`crag_bench.components`) into the full
six-stage confidential-RAG pipeline of the operator map (Table 1), driven by a
:class:`~crag_bench.config.schema.DesignSpec` placement and a concrete
:class:`~crag_bench.backends.base.BackendBundle`. It is the *bounded end-to-end* rung of
the benchmark ladder: every stage is actually executed (against the bundle's real / numpy
/ cost-model backend) and measured, conversion boundaries are materialised and timed, and
the three paper metric groups (Sec. 6.3) are assembled into a single
:class:`~crag_bench.metrics.MeasurementRecord`.

Stage execution (Sec. 5.3):

  * The six canonical stages ``s1_query_embed .. s6_token_control`` are dispatched through
    :data:`~crag_bench.pipeline.placement.STAGE_TO_COMPONENT`; each stage's scheme is the
    design's :meth:`DesignSpec.scheme_for`, forwarded to every component (``topk`` via
    ``design_scheme``; the others via ``scheme``), so an all-TFHE design pays TFHE cost
    for similarity and generation arithmetic as well as for control.
  * Each component returns an :class:`OpOutcome` which becomes a per-stage
    :class:`StageResult` via :func:`stage_result_from_outcome`.
  * At every conversion boundary derived from the design
    (:meth:`DesignSpec.conversion_boundaries`) a real conversion kernel is run through
    ``bundle.conversion`` so the CKKS<->TFHE hand-off is *counted and timed* as its own
    stage result (the price of hybridization the paper highlights, Sec. 4.3 / Sec. 5).

Metric assembly (Sec. 6.3):

  * Group 2 (crypto / systems) via :func:`aggregate_crypto`, with the bundle's evaluation
    -key size and the batch from ``workload.b``.
  * Group 3 (utility): when a :class:`RetrievalDataset` is supplied the *actual* plaintext
    retrieval is run to get recall@k / nDCG / MRR, and the top-k agreement of the
    emulated/real encrypted scores against the plaintext ranking is measured; otherwise the
    utility is pulled from the component outcomes (numerical error, top-k / token
    agreement).
  * Group 1 (leakage) via :func:`build_leakage_profile`: the conversion count equals the
    number of boundaries, the secret-dependent branches are the comparison / argmax / top-k
    decisions, and ``branches_neutralized`` equals that count when the design realises them
    obliviously under TFHE/padding, fewer for the CKKS-only design which only approximates.

``is_real_fhe`` is taken from the bundle (real iff its CKKS or TFHE backend performs genuine
homomorphic computation); ``is_extrapolated`` is ``False`` (this rung measures, it does not
scale).  The environment and seed are captured into the record for provenance.  All
randomness flows through :func:`crag_bench.utils.seed.rng`, so a run is deterministic given
its seed.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from ..backends.base import BackendBundle, OpType
from ..config.schema import DesignSpec, Workload
from ..metrics import MeasurementRecord, OpOutcome, StageResult, UtilityMetrics
from ..metrics.crypto_metrics import aggregate_crypto, stage_result_from_outcome
from ..metrics.leakage_metrics import build_leakage_profile
from ..metrics.timing import TimingStats
from ..metrics.utility_metrics import (
    mrr,
    ndcg_at_k,
    recall_at_k,
    topk_set_agreement,
)
from ..utils.env import capture_env
from ..utils.seed import rng
from .placement import STAGE_TO_COMPONENT, PlacementEngine

# Local imports of the components keep the dependency one-directional (pipeline -> components).
from ..components import (
    run_context_assembly,
    run_generation_block,
    run_similarity,
    run_token_control,
    run_topk,
)


# --------------------------------------------------------------------------------------
# Stage classification used for the leakage accounting (Sec. 4.1 / 4.3)
# --------------------------------------------------------------------------------------
# Stages whose plaintext algorithm contains a secret-dependent decision (a comparison,
# top-k membership test, or argmax) that an honest design must neutralise to stay within
# L_base. s2_similarity is pure arithmetic (no branch); s5_generation is pure arithmetic.
_SECRET_BRANCH_STAGES = ("s3_topk", "s4_context", "s6_token_control")

# Default seed for the pipeline's deterministic retrieval / scoring reference.
_PIPELINE_SEED = 1234


class ConfidentialRAGPipeline:
    """Execute and measure the full six-stage confidential-RAG pipeline (Sec. 5).

    Parameters
    ----------
    bundle
        The (CKKS, TFHE, Conversion) backend triple every stage and conversion runs on.
    design
        The placement under test; its :meth:`DesignSpec.scheme_for` decides each stage's
        scheme and its :meth:`DesignSpec.conversion_boundaries` the conversion hand-offs.
    dataset
        Optional :class:`RetrievalDataset`. When given, the pipeline runs the actual
        plaintext retrieval on it to populate recall@k / nDCG / MRR and to provide the
        plaintext ranking the encrypted top-k agreement is measured against. When omitted,
        utility is pulled from the per-component outcomes.

    The single public entry point is :meth:`run`.
    """

    def __init__(self, bundle: BackendBundle, design: DesignSpec, *,
                 dataset: Optional["object"] = None) -> None:
        self.bundle = bundle
        self.design = design
        self.dataset = dataset
        self.placement = PlacementEngine(design)

    # ----------------------------------------------------------------------------------
    # Public API
    # ----------------------------------------------------------------------------------
    def run(self, workload: Workload, *, repeats: int = 3, warmup: int = 1) -> MeasurementRecord:
        """Run the six-stage pipeline under ``workload`` and return its measurement record.

        Each of the six stages is executed via its component under the design's scheme,
        every conversion boundary is materialised and timed, the per-stage results are
        aggregated into the crypto/systems metrics, utility is computed from the dataset
        (or the component outcomes), and the leakage profile is assembled. See Sec. 6.3.
        """
        design = self.design
        bundle = self.bundle

        # -- prepare deterministic retrieval inputs (plaintext reference) --------------
        doc_emb, query_emb, relevant_ids, retrieval_idx = self._retrieval_context(workload)

        # Effective candidate pool: relevance-preserving subsampling retains every judged
        # -relevant document, so a dataset's real pool may exceed the nominal workload.D
        # budget (e.g. SciDocs 4020 for a 1000 budget). The record and its L_base must
        # describe the pool that was actually scored/ranked, not the nominal budget
        # (Sec. 4.3: the leakage tuple states the executed |D|).
        nominal_D = int(workload.D)
        ds = self.dataset
        if ds is not None and getattr(ds, "num_docs", 0) > 0:
            from dataclasses import replace
            workload = replace(workload, D=int(ds.num_docs))

        # -- execute the six stages ----------------------------------------------------
        stage_outcomes: Dict[str, OpOutcome] = {}
        stage_results: List[StageResult] = []

        # Scores produced by the similarity stage feed the top-k component so the encrypted
        # ranking the pipeline selects from is the one actually scored.
        score_vec = self._plaintext_scores(doc_emb, query_emb, workload)

        for stage in DesignSpec.STAGES:
            scheme = design.scheme_for(stage)
            outcome = self._run_stage(stage, scheme, workload, score_vec, doc_emb, query_emb,
                                      repeats=repeats, warmup=warmup)
            stage_outcomes[stage] = outcome
            stage_results.append(stage_result_from_outcome(outcome, scheme))

        # -- materialise + time the conversion boundaries ------------------------------
        boundaries = design.conversion_boundaries()
        for (src_stage, dst_stage) in boundaries:
            conv_result = self._run_conversion(src_stage, dst_stage, workload,
                                               repeats=repeats, warmup=warmup)
            stage_results.append(conv_result)

        # -- Group 2: crypto / systems -------------------------------------------------
        crypto = aggregate_crypto(
            stage_results,
            eval_key_bytes=bundle.total_key_bytes(),
            batch=max(1, int(workload.b)),
        )

        # -- Group 3: utility ----------------------------------------------------------
        utility = self._build_utility(workload, stage_outcomes, score_vec,
                                      relevant_ids, retrieval_idx)

        # -- Group 1: leakage ----------------------------------------------------------
        leakage = self._build_leakage(workload, len(boundaries))

        # -- assemble the record -------------------------------------------------------
        is_real_fhe = self._bundle_is_real()
        record = MeasurementRecord(
            level="level3_small_e2e",
            design=design.kind.value,
            backend_label=bundle.label,
            workload=workload.to_dict(),
            dataset=self._dataset_name(),
            component="",
            crypto=crypto,
            utility=utility,
            leakage=leakage,
            is_real_fhe=is_real_fhe,
            is_extrapolated=False,
            seed=_PIPELINE_SEED,
            env=capture_env(),
        )
        record.extra.update({
            "nominal_D": nominal_D,   # the subsampling budget; workload.D is the executed pool
            "placement": {s: design.scheme_for(s) for s in DesignSpec.STAGES},
            "conversion_boundaries": [list(b) for b in boundaries],
            "stage_dominance": {
                s: stage_outcomes[s].counter.dominant_category() for s in DesignSpec.STAGES
            },
            "repeats": int(repeats),
            "warmup": int(warmup),
        })
        return record

    # ----------------------------------------------------------------------------------
    # Stage dispatch
    # ----------------------------------------------------------------------------------
    def _run_stage(self, stage: str, scheme: str, workload: Workload,
                   score_vec: np.ndarray, doc_emb: Optional[np.ndarray],
                   query_emb: Optional[np.ndarray], *,
                   repeats: int, warmup: int) -> OpOutcome:
        """Execute one RAG stage with its component under ``scheme`` (Sec. 5.3).

        The component is chosen by :data:`STAGE_TO_COMPONENT`. Every component receives
        the design's stage scheme (``topk`` as ``design_scheme``, the rest as ``scheme``),
        so arithmetic stages forced into TFHE by a coarse design are costed as TFHE.
        """
        component = STAGE_TO_COMPONENT[stage]
        bundle = self.bundle

        if component == "similarity":
            # Honor the design's scheme: CKKS packed scoring for every design except the
            # tfhe_only stress baseline, whose s1/s2 are costed as TFHE integer MACs.
            outcome = run_similarity(
                bundle, workload,
                doc_emb=doc_emb, query_emb=query_emb,
                metric="cosine", scheme=scheme, repeats=repeats, warmup=warmup,
            )
            # The query-embedding stage reuses the similarity component; relabel its
            # stage so the StageResult carries the right stage id.
            outcome.stage = stage
            return outcome

        if component == "topk":
            return run_topk(
                bundle, score_vec, int(workload.k),
                design_scheme=scheme, repeats=repeats, warmup=warmup,
            )

        if component == "context_assembly":
            return run_context_assembly(
                bundle, workload, scheme=scheme, repeats=repeats, warmup=warmup,
            )

        if component == "generation_block":
            # Honor the design's s5 scheme: CKKS (arithmetic) for the proposed/ckks_only
            # designs, or TFHE (PBS-heavy integer matvecs) for the coarse alt_hybrid/tfhe_only.
            outcome = run_generation_block(
                bundle, workload, scheme=scheme, n_tokens=1,
                repeats=max(1, repeats), warmup=warmup,
            )
            outcome.stage = stage
            return outcome

        if component == "token_control":
            return run_token_control(
                bundle, workload, scheme=scheme, repeats=repeats, warmup=warmup,
            )

        # Defensive: an unmapped stage is a programming error in the placement table.
        raise KeyError(f"no component mapped for stage {stage!r}")

    # ----------------------------------------------------------------------------------
    # Conversion-boundary hand-offs
    # ----------------------------------------------------------------------------------
    def _run_conversion(self, src_stage: str, dst_stage: str, workload: Workload, *,
                        repeats: int, warmup: int) -> StageResult:
        """Materialise + time one CKKS<->TFHE conversion hand-off as a StageResult.

        The direction is inferred from the adjacent-stage schemes: a CKKS->TFHE boundary
        runs :meth:`ConversionBackend.ckks_to_tfhe` (s2->s3, s5->s6), a TFHE->CKKS boundary
        runs :meth:`ConversionBackend.tfhe_to_ckks` (s4->s5). The op-count diff and the
        measured latency are wrapped in an :class:`OpOutcome` and converted to a
        ``scheme="hybrid"`` :class:`StageResult` (Sec. 5 -- the conversion overhead axis).
        """
        from ..kernels.conversion import bench_ckks_to_tfhe, bench_tfhe_to_ckks

        src_scheme = self.design.scheme_for(src_stage)
        # CKKS -> TFHE if leaving an arithmetic stage for a control stage, else TFHE -> CKKS.
        if src_scheme == "ckks":
            outcome = bench_ckks_to_tfhe(self.bundle, workload, repeats=repeats, warmup=warmup)
        else:
            outcome = bench_tfhe_to_ckks(self.bundle, workload, repeats=repeats, warmup=warmup)

        # Name the synthetic conversion stage after the boundary it spans.
        outcome.stage = f"conv_{src_stage}->{dst_stage}"
        result = stage_result_from_outcome(outcome, scheme="hybrid")
        result.notes = f"conversion boundary {src_stage}->{dst_stage}"
        return result

    # ----------------------------------------------------------------------------------
    # Retrieval reference (plaintext)
    # ----------------------------------------------------------------------------------
    def _retrieval_context(
        self, workload: Workload
    ) -> Tuple[np.ndarray, np.ndarray, List[str], List[int]]:
        """Return (doc_emb, query_emb, relevant_doc_ids, true_topk_idx) for one query.

        When a dataset is attached its real embeddings + qrels drive the retrieval-quality
        metrics; otherwise deterministic synthetic embeddings are synthesised from the
        workload so the pipeline still scores a meaningful ranking (utility then comes from
        the components rather than recall@k).
        """
        D = max(1, int(workload.D))
        d = max(1, int(workload.d))
        k = max(1, int(workload.k))

        ds = self.dataset
        if ds is not None and getattr(ds, "num_docs", 0) > 0:
            # Ensure embeddings exist at the right dimension; pick the first query.
            ds.ensure_embeddings(dim=d)
            doc_emb = np.asarray(ds.doc_emb, dtype=float)
            q_emb_all = np.asarray(ds.query_emb, dtype=float)
            query_emb = q_emb_all[0] if q_emb_all.ndim == 2 and q_emb_all.shape[0] else \
                rng(_PIPELINE_SEED).standard_normal(doc_emb.shape[1])
            qid = ds.queries[0][0] if ds.queries else None
            relevant_ids = sorted(ds.qrels.get(qid, set())) if qid is not None else []
            # True plaintext top-k by cosine (embeddings are unit-norm in the suite).
            scores = doc_emb @ query_emb
            kk = min(k, scores.size)
            true_idx = np.argsort(-scores, kind="stable")[:kk].tolist()
            return doc_emb, np.asarray(query_emb, dtype=float), list(relevant_ids), list(true_idx)

        # -- no dataset: deterministic synthetic embeddings ---------------------------
        g = rng(_PIPELINE_SEED + D + 7 * d)
        doc_emb = g.standard_normal((min(D, 1024), d)).astype(float)
        query_emb = g.standard_normal(d).astype(float)
        scores = doc_emb @ query_emb
        kk = min(k, scores.size)
        true_idx = np.argsort(-scores, kind="stable")[:kk].tolist()
        return doc_emb, query_emb, [], list(true_idx)

    def _dataset_retrieval_quality(self, workload: Workload) -> Optional[dict]:
        """Average recall@k / nDCG@k / MRR over the *whole* query set (plaintext reference).

        Retrieval quality is a property of the dataset + retriever, not of a single query, so
        it is averaged over every query with a non-empty relevance set. This is a cheap
        plaintext computation (the encrypted scoring cost is measured separately on one
        representative query), and it gives a statistically meaningful utility number for the
        record (Sec. 6.3, Group 3). Returns ``None`` when no dataset / qrels are available.
        """
        ds = self.dataset
        if ds is None or getattr(ds, "num_docs", 0) == 0:
            return None
        ds.ensure_embeddings(dim=int(workload.d))
        De = np.asarray(ds.doc_emb, dtype=float)
        Qe = np.asarray(ds.query_emb, dtype=float)
        if Qe.ndim == 1:
            Qe = Qe[None, :]
        k = max(1, int(workload.k))
        recalls, ndcgs, mrrs = [], [], []
        for qi, (qid, _txt) in enumerate(ds.queries):
            if qi >= Qe.shape[0]:
                break
            rel = ds.qrels.get(qid, set())
            if not rel:
                continue
            scores = De @ Qe[qi]
            order = np.argsort(-scores, kind="stable")
            retrieved_ids = [ds.corpus[j][0] for j in order if j < len(ds.corpus)]
            recalls.append(recall_at_k(retrieved_ids, rel, k))
            ndcgs.append(ndcg_at_k(retrieved_ids, rel, k))
            mrrs.append(mrr(retrieved_ids, rel))
        if not recalls:
            return None
        return {
            "recall_at_k": float(np.mean(recalls)),
            "ndcg_at_k": float(np.mean(ndcgs)),
            "mrr": float(np.mean(mrrs)),
            "n_queries_scored": len(recalls),
        }

    def _dataset_topk_agreement(self, workload: Workload) -> Optional[float]:
        """Encrypted top-k vs plaintext top-k agreement, averaged over the query set.

        Uses the design's ``s3_topk`` scheme: a TFHE placement reproduces the plaintext
        ranking exactly (1.0); a CKKS-only placement applies the sign comparator's finite
        resolution (:func:`crag_bench.components.topk._ckks_resolved_topk`), so close-scoring
        documents near the top-k boundary can be mis-ordered (< 1.0). Returns ``None`` when no
        dataset is attached. This is the accuracy axis of the CKKS-vs-TFHE control trade-off
        (Sec. 5 / break-even).
        """
        ds = self.dataset
        if ds is None or getattr(ds, "num_docs", 0) == 0:
            return None
        ds.ensure_embeddings(dim=int(workload.d))
        De = np.asarray(ds.doc_emb, dtype=float)
        Qe = np.asarray(ds.query_emb, dtype=float)
        if Qe.ndim == 1:
            Qe = Qe[None, :]
        k = max(1, int(workload.k))
        scheme = self.design.scheme_for("s3_topk")
        from ..components.topk import (_CKKS_COMPARE_RESOLUTION, _QUANT_LEVELS,
                                       _ckks_resolved_topk, _hierarchical_resolved_topk,
                                       _quantize)
        agrs = []
        for qi in range(Qe.shape[0]):
            s = De @ Qe[qi]
            true_idx = np.sort(np.argsort(-s, kind="stable")[:min(k, s.size)])
            if scheme == "ckks":
                sel = _ckks_resolved_topk(s, k, _CKKS_COMPARE_RESOLUTION)
            elif scheme == "hybrid":
                # Hierarchical CKKS pre-screen + TFHE band refinement: honest clear-model
                # outcome (conservative pruning band, B_max cap, quantized exact refine).
                sel, _stats = _hierarchical_resolved_topk(s, k)
            else:
                # TFHE: PBS comparisons are exact *on the quantized scores* the counted
                # circuit operates over. Compute the selection empirically on the same
                # 12-bit quantization (ties broken by slot index) rather than asserting
                # agreement by construction.
                q = _quantize(s, _QUANT_LEVELS)
                order = np.lexsort((np.arange(s.size), -q))
                sel = np.sort(order[:min(k, s.size)])
            agrs.append(topk_set_agreement(sel.tolist(), true_idx.tolist()))
        return float(np.mean(agrs)) if agrs else None

    def _plaintext_scores(self, doc_emb: np.ndarray, query_emb: np.ndarray,
                          workload: Workload) -> np.ndarray:
        """Plaintext similarity scores feeding the top-k stage (1-D, length D')."""
        if doc_emb is None or doc_emb.size == 0:
            return rng(_PIPELINE_SEED).standard_normal(max(1, int(workload.D)))
        return np.asarray(doc_emb, dtype=float) @ np.asarray(query_emb, dtype=float)

    # ----------------------------------------------------------------------------------
    # Utility assembly (Sec. 6.3, group 3)
    # ----------------------------------------------------------------------------------
    def _build_utility(self, workload: Workload, stage_outcomes: Dict[str, OpOutcome],
                       score_vec: np.ndarray, relevant_ids: List[str],
                       retrieval_idx: List[int]) -> UtilityMetrics:
        """Combine dataset retrieval quality with per-stage component utility.

        Retrieval-quality numbers (recall@k / nDCG / MRR) are computed against the dataset's
        qrels when present; top-k agreement is taken from the s3 component (the encrypted
        selection vs the plaintext ranking) or recomputed from ``score_vec``. CKKS numerical
        error, token agreement, and rank correlation are surfaced from the relevant
        component outcomes.
        """
        util = UtilityMetrics()
        k = max(1, int(workload.k))

        # -- retrieval quality from the dataset, averaged over the query set ----------
        quality = self._dataset_retrieval_quality(workload)
        if quality is not None:
            util.recall_at_k = quality["recall_at_k"]
            util.ndcg_at_k = quality["ndcg_at_k"]
            util.mrr = quality["mrr"]
        elif relevant_ids:
            # Fallback: single-query quality (dataset present but only one usable query).
            retrieved_ids = [f"d{i}" for i in retrieval_idx]
            util.recall_at_k = recall_at_k(retrieved_ids, relevant_ids, k)
            util.ndcg_at_k = ndcg_at_k(retrieved_ids, relevant_ids, k)
            util.mrr = mrr(retrieved_ids, relevant_ids)

        # -- encrypted top-k agreement vs plaintext, averaged over the query set ------
        # This is the design-discriminating utility: a TFHE s3 placement selects exactly
        # (agreement 1.0), while a CKKS-only s3 loses true-rank order within the sign
        # comparator's resolution band (agreement < 1.0 on close scores). Averaging over the
        # whole query set (not a single representative query) makes the difference visible.
        agr = self._dataset_topk_agreement(workload)
        if agr is not None:
            util.topk_agreement = agr
        else:
            topk_outcome = stage_outcomes.get("s3_topk")
            if topk_outcome is not None and "topk_agreement" in topk_outcome.utility:
                util.topk_agreement = topk_outcome.utility.get("topk_agreement")
                util.rank_kendall_tau = topk_outcome.utility.get("rank_kendall_tau")

        # -- CKKS numerical fidelity from the similarity stage ------------------------
        sim_outcome = stage_outcomes.get("s2_similarity")
        if sim_outcome is not None:
            for key, attr in (("score_mae", "score_mae"), ("score_rmse", "score_rmse"),
                              ("score_max_abs_err", "score_max_abs_err"),
                              ("score_cosine", "score_cosine")):
                if key in sim_outcome.utility:
                    setattr(util, attr, sim_outcome.utility[key])

        # -- token agreement from the token-control stage -----------------------------
        tok_outcome = stage_outcomes.get("s6_token_control")
        if tok_outcome is not None and "token_agreement" in tok_outcome.utility:
            util.token_agreement = tok_outcome.utility.get("token_agreement")

        return util

    # ----------------------------------------------------------------------------------
    # Leakage assembly (Sec. 4.1 / 4.3 / 6.3, group 1)
    # ----------------------------------------------------------------------------------
    def _build_leakage(self, workload: Workload, n_boundaries: int):
        """Assemble the leakage profile for this design + workload (Sec. 4.3).

        The number of CKKS<->TFHE conversions equals the number of boundaries. The
        secret-dependent branches are the comparison / argmax / top-k decisions of the
        control stages (``s3_topk``, ``s4_context``, ``s6_token_control``). A design
        realises a branch *obliviously* (neutralising it) when it places that stage on TFHE
        (exact comparison / oblivious selection) -- so the proposed TFHE-assisted design
        neutralises all of them, while the CKKS-only design merely *approximates* the
        control with sign polynomials, leaving those branches only partially neutralised.
        """
        design = self.design
        secret_branches = len(_SECRET_BRANCH_STAGES)

        neutralized = 0
        for stage in _SECRET_BRANCH_STAGES:
            scheme = design.scheme_for(stage)
            if scheme in ("tfhe", "hybrid"):
                # Exact comparison / oblivious selection / tournament argmax under TFHE:
                # the branch is data-independent (padded / removed).
                neutralized += 1
            # CKKS-only: polynomial sign / argmax approximates the decision but the cloud
            # still observes a data-independent op schedule, so it is *not* counted as a
            # fully neutralised secret branch (it trades obliviousness for approximation).

        # A design is data-independent at the cloud's view by construction (fixed op
        # schedule, oblivious padded access); approximation does not reintroduce a branch.
        return build_leakage_profile(
            design, workload,
            conversions=int(n_boundaries),
            secret_branches=int(secret_branches),
            branches_neutralized=int(neutralized),
            data_independent=True,
        )

    # ----------------------------------------------------------------------------------
    # Bundle / dataset introspection
    # ----------------------------------------------------------------------------------
    def _bundle_is_real(self) -> bool:
        """True iff the bundle performs genuine homomorphic computation on either scheme."""
        try:
            return bool(self.bundle.ckks.capabilities.is_real
                        or self.bundle.tfhe.capabilities.is_real)
        except Exception:
            return False

    def _dataset_name(self) -> str:
        ds = self.dataset
        if ds is None:
            return "synthetic"
        return str(getattr(ds, "name", "synthetic"))
