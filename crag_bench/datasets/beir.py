"""BEIR retrieval-dataset loaders for the confidential-RAG benchmark (Sec. 6.1, 6.2).

The Level-3 *small end-to-end* benchmark runs the confidential RAG pipeline over real
retrieval corpora so that utility metrics (recall@k, nDCG, MRR) are meaningful. This
module provides loaders for the BEIR tasks the paper uses as retrieval workloads
(Sec. 6.2's |D| / d axes): ``scifact, nfcorpus, fiqa, arguana, scidocs, trec-covid,
hotpotqa``.

Each loader is *robust to missing data and missing network*: it tries ``ir_datasets``
first, then Hugging Face ``datasets`` (the ``BeIR/*`` mirrors), and finally falls back to
:func:`crag_bench.datasets.synthetic.make_synthetic` sized to a corpus typical for that
task, logging a clear warning. ``import crag_bench`` never fails because ``ir_datasets``
or ``datasets`` is absent, and a loader never raises -- it always returns a usable
:class:`~crag_bench.datasets.base.RetrievalDataset`.

The loader signature is uniform across every dataset module::

    loader(max_docs=None, max_queries=None, seed=0, embed=False, model=None) -> RetrievalDataset
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

from ..utils.logging import get_logger
from .base import DATASET_REGISTRY, RetrievalDataset, register
from .synthetic import make_synthetic

_log = get_logger(__name__)


# --------------------------------------------------------------------------------------
# Per-task descriptors: ir_datasets id, HF dataset id, and a synthetic-fallback size.
# --------------------------------------------------------------------------------------
# ``ir_id``   : the ir_datasets identifier (test split where a qrels split exists).
# ``hf_id``   : the Hugging Face BeIR corpus/queries repo.
# ``synth_D`` : approximate corpus size used when falling back to synthetic data. Kept
#               modest (the e2e benchmark subsamples anyway) so the fallback is cheap.
# ``synth_q`` : approximate number of queries for the synthetic fallback.
# ``d``       : embedding dimension for the synthetic fallback (MiniLM-class = 384).
class _BeirSpec:
    __slots__ = ("ir_id", "hf_id", "synth_D", "synth_q", "d", "k_relevant")

    def __init__(self, ir_id: str, hf_id: str, synth_D: int, synth_q: int,
                 d: int = 384, k_relevant: int = 5) -> None:
        self.ir_id = ir_id
        self.hf_id = hf_id
        self.synth_D = synth_D
        self.synth_q = synth_q
        self.d = d
        self.k_relevant = k_relevant


# Synthetic sizes are deliberately a small but representative proxy for each corpus so the
# fallback returns instantly while preserving the |D|/n_queries ratio's flavor.
BEIR_SPECS: Dict[str, _BeirSpec] = {
    "scifact": _BeirSpec("beir/scifact/test", "BeIR/scifact", synth_D=5183, synth_q=300),
    "nfcorpus": _BeirSpec("beir/nfcorpus/test", "BeIR/nfcorpus", synth_D=3633, synth_q=323),
    "fiqa": _BeirSpec("beir/fiqa/test", "BeIR/fiqa", synth_D=57638, synth_q=648),
    "arguana": _BeirSpec("beir/arguana", "BeIR/arguana", synth_D=8674, synth_q=1406),
    "scidocs": _BeirSpec("beir/scidocs", "BeIR/scidocs", synth_D=25657, synth_q=1000),
    "trec-covid": _BeirSpec("beir/trec-covid", "BeIR/trec-covid", synth_D=171332, synth_q=50),
    "hotpotqa": _BeirSpec("beir/hotpotqa/test", "BeIR/hotpotqa", synth_D=5233329, synth_q=7405),
}


# --------------------------------------------------------------------------------------
# Backend loaders (each returns a RetrievalDataset or raises so the caller can fall back)
# --------------------------------------------------------------------------------------
def _load_via_ir_datasets(name: str, spec: _BeirSpec,
                          max_docs: Optional[int],
                          max_queries: Optional[int]) -> RetrievalDataset:
    """Load a BEIR task through ``ir_datasets``.

    Streaming is used so that, when ``max_docs``/``max_queries`` are given, we never
    materialize the full (potentially multi-million-doc) corpus -- important for tasks
    like ``hotpotqa``/``trec-covid``.
    """
    import ir_datasets  # guarded optional dependency

    ds = ir_datasets.load(spec.ir_id)

    # Queries first so we can optionally restrict qrels/corpus to what is needed.
    queries: List[Tuple[str, str]] = []
    for q in ds.queries_iter():
        text = getattr(q, "text", None) or getattr(q, "title", None) or ""
        queries.append((str(q.query_id), str(text)))
        if max_queries is not None and len(queries) >= max_queries:
            break
    kept_qids: Optional[Set[str]] = (
        {qid for qid, _ in queries} if max_queries is not None else None
    )

    # qrels: query_id -> set(relevant doc_id) with positive relevance only.
    qrels: Dict[str, Set[str]] = {}
    for qrel in ds.qrels_iter():
        if int(getattr(qrel, "relevance", 0)) <= 0:
            continue
        qid = str(qrel.query_id)
        if kept_qids is not None and qid not in kept_qids:
            continue
        qrels.setdefault(qid, set()).add(str(qrel.doc_id))

    # Corpus. If we subsample docs, make sure every relevant doc is retained so recall@k
    # remains well-defined, then top up with other docs until ``max_docs``.
    needed_docs: Set[str] = set()
    for rel in qrels.values():
        needed_docs |= rel

    corpus: List[Tuple[str, str]] = []
    seen: Set[str] = set()
    if max_docs is not None:
        # First pass: pull the relevant docs (bounded by max_docs).
        extra_budget = max(0, max_docs - len(needed_docs))
        for doc in ds.docs_iter():
            did = str(doc.doc_id)
            text = _doc_text(doc)
            if did in needed_docs and did not in seen:
                corpus.append((did, text))
                seen.add(did)
            elif extra_budget > 0 and did not in seen:
                corpus.append((did, text))
                seen.add(did)
                extra_budget -= 1
            if len(corpus) >= max_docs and needed_docs <= seen:
                break
    else:
        for doc in ds.docs_iter():
            corpus.append((str(doc.doc_id), _doc_text(doc)))

    if not corpus or not queries:
        raise RuntimeError(f"ir_datasets returned empty corpus/queries for {spec.ir_id}")

    return RetrievalDataset(
        name=name, corpus=corpus, queries=queries, qrels=qrels,
        doc_emb=None, query_emb=None,
    )


def _doc_text(doc) -> str:
    """Concatenate the title + body fields ir_datasets exposes for a document."""
    title = getattr(doc, "title", "") or ""
    body = getattr(doc, "text", "") or getattr(doc, "body", "") or ""
    text = (str(title) + " " + str(body)).strip()
    return text or str(getattr(doc, "doc_id", ""))


def _load_via_hf(name: str, spec: _BeirSpec,
                 max_docs: Optional[int],
                 max_queries: Optional[int]) -> RetrievalDataset:
    """Load a BEIR task through the Hugging Face ``datasets`` BeIR mirrors.

    BeIR HF repos publish three configs: ``corpus`` (``_id,title,text``), ``queries``
    (``_id,text``) and a ``<repo>-qrels`` companion (``query-id,corpus-id,score``).
    Streaming keeps the memory bounded when subsampling.
    """
    from datasets import load_dataset as _hf_load  # guarded optional dependency

    # --- qrels FIRST ---------------------------------------------------------------
    # The BeIR `queries` config mixes train+test queries, but the qrels split only judges
    # the evaluation queries. So load qrels first and keep only *judged* queries downstream
    # (taking the first N queries blindly would yield queries with no relevance -> n=0).
    all_qrels: Dict[str, Set[str]] = {}
    qrels_repo = spec.hf_id + "-qrels"
    qrels_stream = None
    for split in ("test", "dev", "validation", "train"):
        try:
            qrels_stream = _hf_load(qrels_repo, split=split, streaming=True)
            break
        except Exception:
            qrels_stream = None
    if qrels_stream is None:
        raise RuntimeError(f"no qrels split for {qrels_repo}")
    for row in qrels_stream:
        score = int(row.get("score", row.get("relevance", 0)) or 0)
        if score <= 0:
            continue
        qid = str(row.get("query-id", row.get("query_id", "")))
        did = str(row.get("corpus-id", row.get("corpus_id", "")))
        all_qrels.setdefault(qid, set()).add(did)
    judged_qids: Set[str] = set(all_qrels)

    # --- queries (only those that are judged) --------------------------------------
    q_stream = _hf_load(spec.hf_id, "queries", split="queries", streaming=True)
    queries: List[Tuple[str, str]] = []
    for row in q_stream:
        qid = str(row.get("_id", row.get("id", "")))
        if qid not in judged_qids:
            continue
        text = str(row.get("text", "") or row.get("title", ""))
        queries.append((qid, text))
        if max_queries is not None and len(queries) >= max_queries:
            break
    kept_qids: Set[str] = {qid for qid, _ in queries}
    qrels: Dict[str, Set[str]] = {qid: all_qrels[qid] for qid in kept_qids}

    needed_docs: Set[str] = set()
    for rel in qrels.values():
        needed_docs |= rel

    # --- corpus (streaming so multi-million-doc repos do not blow up memory) ---
    c_stream = _hf_load(spec.hf_id, "corpus", split="corpus", streaming=True)
    corpus: List[Tuple[str, str]] = []
    seen: Set[str] = set()
    extra_budget = (max(0, max_docs - len(needed_docs))
                    if max_docs is not None else None)
    for row in c_stream:
        did = str(row.get("_id", row.get("id", "")))
        text = (str(row.get("title", "") or "") + " " + str(row.get("text", "") or "")).strip()
        if max_docs is None:
            corpus.append((did, text))
            continue
        if did in needed_docs and did not in seen:
            corpus.append((did, text))
            seen.add(did)
        elif extra_budget and did not in seen:
            corpus.append((did, text))
            seen.add(did)
            extra_budget -= 1
        if len(corpus) >= max_docs and needed_docs <= seen:
            break

    if not corpus or not queries:
        raise RuntimeError(f"HF datasets returned empty corpus/queries for {spec.hf_id}")

    return RetrievalDataset(
        name=name, corpus=corpus, queries=queries, qrels=qrels,
        doc_emb=None, query_emb=None,
    )


def _fallback_synthetic(name: str, spec: _BeirSpec,
                        max_docs: Optional[int],
                        max_queries: Optional[int],
                        seed: int) -> RetrievalDataset:
    """Build a synthetic stand-in sized like the real corpus, with planted relevants."""
    D = spec.synth_D if max_docs is None else min(spec.synth_D, max_docs)
    # Keep the synthetic fallback fast and memory-light even for huge corpora.
    D = max(spec.k_relevant + 1, min(D, 20000))
    n_q = spec.synth_q if max_queries is None else min(spec.synth_q, max_queries)
    n_q = max(1, min(n_q, 500))
    ds = make_synthetic(
        D=D, d=spec.d, n_queries=n_q, k_relevant=spec.k_relevant, seed=seed,
    )
    ds.name = name
    return ds


# --------------------------------------------------------------------------------------
# Loader factory
# --------------------------------------------------------------------------------------
def _make_loader(name: str):
    spec = BEIR_SPECS[name]

    def _loader(max_docs: Optional[int] = None, max_queries: Optional[int] = None,
                seed: int = 0, embed: bool = False, model: Optional[str] = None
                ) -> RetrievalDataset:
        """Load this BEIR retrieval dataset (Sec. 6.2).

        Tries ``ir_datasets`` then Hugging Face ``datasets``; on any failure (missing
        dependency, missing files, no network) falls back to a sized synthetic corpus and
        warns. Returns a deterministic dataset for a given ``seed``.
        """
        ds: Optional[RetrievalDataset] = None
        # HuggingFace first: its CDN is fast and streaming subsamples cheaply; ir_datasets
        # (the UKP mirror) is the slower fallback. Both yield identical BEIR corpora.
        for backend, fn in (("datasets", _load_via_hf),
                            ("ir_datasets", _load_via_ir_datasets)):
            try:
                ds = fn(name, spec, max_docs, max_queries)
                _log.info("Loaded BEIR '%s' via %s (%d docs, %d queries).",
                          name, backend, ds.num_docs, ds.num_queries)
                break
            except ImportError as exc:
                _log.debug("BEIR '%s': %s unavailable (%s).", name, backend, exc)
            except Exception as exc:  # noqa: BLE001 -- never raise to the caller
                _log.debug("BEIR '%s': %s load failed (%s).", name, backend, exc)

        if ds is None:
            _log.warning(
                "BEIR '%s' unavailable via ir_datasets/datasets (no data or network); "
                "falling back to synthetic corpus (~%d docs). Utility numbers are NOT "
                "comparable to published BEIR results.",
                name, spec.synth_D,
            )
            ds = _fallback_synthetic(name, spec, max_docs, max_queries, seed)
        elif max_docs is not None or max_queries is not None:
            # Backends already bound corpus growth, but enforce exact caps + keep relevants.
            ds = ds.subsample(n_docs=max_docs, n_queries=max_queries, seed=seed)

        if embed:
            ds.ensure_embeddings(model=model)
        return ds

    _loader.__name__ = f"load_{name.replace('-', '_')}"
    _loader.__qualname__ = _loader.__name__
    return _loader


# --------------------------------------------------------------------------------------
# Register every BEIR id (idempotent: safe even if imported more than once).
# --------------------------------------------------------------------------------------
def _safe_register(name: str, loader) -> None:
    """Register ``loader`` under ``name`` without ever breaking ``import crag_bench``."""
    try:
        register(name, loader)
    except Exception:  # noqa: BLE001 -- registration must never fail an import
        DATASET_REGISTRY[name] = loader


for _name in BEIR_SPECS:
    _safe_register(_name, _make_loader(_name))


__all__ = ["BEIR_SPECS", "DATASET_REGISTRY"]
