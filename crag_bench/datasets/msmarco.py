"""MS MARCO passage retrieval loader for the confidential-RAG benchmark (Sec. 6.2).

MS MARCO (passage) is the canonical large-scale dense-retrieval corpus (~8.8M passages).
For the Level-3 small end-to-end benchmark we **subsample heavily by default**
(``max_docs=20000``) so a confidential-RAG run is tractable while still exercising
realistic embeddings and query/relevance structure (the |D| axis of the workload tuple,
Sec. 6.2).

Like the BEIR loaders this module is robust to missing data and missing network: it tries
``ir_datasets`` (``msmarco-passage/...``) then Hugging Face ``datasets``, and finally
falls back to :func:`crag_bench.datasets.synthetic.make_synthetic`, logging a clear
warning. The loader never raises and always returns a usable
:class:`~crag_bench.datasets.base.RetrievalDataset`.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

from ..utils.logging import get_logger
from .base import DATASET_REGISTRY, RetrievalDataset, register
from .synthetic import make_synthetic

_log = get_logger(__name__)

# Default heavy subsample: the full corpus is ~8.8M passages -- far too large for an
# encrypted end-to-end run, so cap the candidate set unless the caller overrides it.
DEFAULT_MAX_DOCS = 20000
DEFAULT_MAX_QUERIES = 200
SYNTH_DIM = 384
SYNTH_K_RELEVANT = 5

# ir_datasets ids: the "dev/small" split carries a manageable qrels set for evaluation.
_IR_QREL_IDS = ("msmarco-passage/dev/small", "msmarco-passage/dev")
_IR_DOCS_ID = "msmarco-passage"


def _doc_text(doc) -> str:
    body = getattr(doc, "text", "") or getattr(doc, "body", "") or ""
    title = getattr(doc, "title", "") or ""
    text = (str(title) + " " + str(body)).strip()
    return text or str(getattr(doc, "doc_id", ""))


def _load_via_ir_datasets(max_docs: Optional[int],
                          max_queries: Optional[int]) -> RetrievalDataset:
    """Load MS MARCO passage through ``ir_datasets`` with streaming + subsampling."""
    import ir_datasets  # guarded optional dependency

    # Queries + qrels come from a dev split that ships relevance judgements.
    qds = None
    last_exc: Optional[Exception] = None
    for qid in _IR_QREL_IDS:
        try:
            qds = ir_datasets.load(qid)
            # Touch the iterators so a missing split fails here, not later.
            _ = qds.queries_count() if hasattr(qds, "queries_count") else None
            break
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            qds = None
    if qds is None:
        raise RuntimeError(f"no MS MARCO dev split available: {last_exc}")

    queries: List[Tuple[str, str]] = []
    for q in qds.queries_iter():
        queries.append((str(q.query_id), str(getattr(q, "text", "") or "")))
        if max_queries is not None and len(queries) >= max_queries:
            break
    kept_qids: Optional[Set[str]] = (
        {qid for qid, _ in queries} if max_queries is not None else None
    )

    qrels: Dict[str, Set[str]] = {}
    for qrel in qds.qrels_iter():
        if int(getattr(qrel, "relevance", 0)) <= 0:
            continue
        qid = str(qrel.query_id)
        if kept_qids is not None and qid not in kept_qids:
            continue
        qrels.setdefault(qid, set()).add(str(qrel.doc_id))

    needed_docs: Set[str] = set()
    for rel in qrels.values():
        needed_docs |= rel

    docs = ir_datasets.load(_IR_DOCS_ID)
    corpus: List[Tuple[str, str]] = []
    seen: Set[str] = set()
    extra_budget = (max(0, max_docs - len(needed_docs))
                    if max_docs is not None else None)
    for doc in docs.docs_iter():
        did = str(doc.doc_id)
        if max_docs is None:
            corpus.append((did, _doc_text(doc)))
            continue
        if did in needed_docs and did not in seen:
            corpus.append((did, _doc_text(doc)))
            seen.add(did)
        elif extra_budget and did not in seen:
            corpus.append((did, _doc_text(doc)))
            seen.add(did)
            extra_budget -= 1
        if len(corpus) >= max_docs and needed_docs <= seen:
            break

    if not corpus or not queries:
        raise RuntimeError("ir_datasets returned empty MS MARCO corpus/queries")

    return RetrievalDataset(
        name="msmarco", corpus=corpus, queries=queries, qrels=qrels,
        doc_emb=None, query_emb=None,
    )


def _load_via_hf(max_docs: Optional[int],
                 max_queries: Optional[int]) -> RetrievalDataset:
    """Load MS MARCO passage via the Hugging Face ``BeIR/msmarco`` mirror (streaming)."""
    from datasets import load_dataset as _hf_load  # guarded optional dependency

    repo = "BeIR/msmarco"
    q_stream = _hf_load(repo, "queries", split="queries", streaming=True)
    queries: List[Tuple[str, str]] = []
    for row in q_stream:
        qid = str(row.get("_id", row.get("id", "")))
        queries.append((qid, str(row.get("text", "") or "")))
        if max_queries is not None and len(queries) >= max_queries:
            break
    kept_qids: Optional[Set[str]] = (
        {qid for qid, _ in queries} if max_queries is not None else None
    )

    qrels: Dict[str, Set[str]] = {}
    try:
        qrels_stream = _hf_load(repo + "-qrels", split="validation", streaming=True)
    except Exception:
        qrels_stream = _hf_load(repo + "-qrels", split="train", streaming=True)
    for row in qrels_stream:
        if int(row.get("score", 0) or 0) <= 0:
            continue
        qid = str(row.get("query-id", row.get("query_id", "")))
        if kept_qids is not None and qid not in kept_qids:
            continue
        qrels.setdefault(qid, set()).add(str(row.get("corpus-id", row.get("corpus_id", ""))))

    needed_docs: Set[str] = set()
    for rel in qrels.values():
        needed_docs |= rel

    c_stream = _hf_load(repo, "corpus", split="corpus", streaming=True)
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
        raise RuntimeError("HF datasets returned empty MS MARCO corpus/queries")

    return RetrievalDataset(
        name="msmarco", corpus=corpus, queries=queries, qrels=qrels,
        doc_emb=None, query_emb=None,
    )


def load_msmarco(max_docs: Optional[int] = DEFAULT_MAX_DOCS,
                 max_queries: Optional[int] = DEFAULT_MAX_QUERIES,
                 seed: int = 0, embed: bool = False,
                 model: Optional[str] = None) -> RetrievalDataset:
    """Load the MS MARCO passage retrieval dataset (heavily subsampled; Sec. 6.2).

    Defaults subsample to ``max_docs=20000`` candidate passages so an encrypted
    end-to-end run is tractable. Tries ``ir_datasets`` then Hugging Face ``datasets``;
    on any failure (missing dependency / data / network) falls back to a sized synthetic
    corpus and warns. Deterministic for a given ``seed``.
    """
    ds: Optional[RetrievalDataset] = None
    for backend, fn in (("ir_datasets", _load_via_ir_datasets),
                        ("datasets", _load_via_hf)):
        try:
            ds = fn(max_docs, max_queries)
            _log.info("Loaded MS MARCO via %s (%d docs, %d queries).",
                      backend, ds.num_docs, ds.num_queries)
            break
        except ImportError as exc:
            _log.debug("MS MARCO: %s unavailable (%s).", backend, exc)
        except Exception as exc:  # noqa: BLE001 -- never raise to the caller
            _log.debug("MS MARCO: %s load failed (%s).", backend, exc)

    if ds is None:
        D = DEFAULT_MAX_DOCS if max_docs is None else min(DEFAULT_MAX_DOCS, max_docs)
        D = max(SYNTH_K_RELEVANT + 1, D)
        n_q = DEFAULT_MAX_QUERIES if max_queries is None else min(DEFAULT_MAX_QUERIES, max_queries)
        n_q = max(1, n_q)
        _log.warning(
            "MS MARCO unavailable via ir_datasets/datasets (no data or network); "
            "falling back to synthetic corpus (%d docs, %d queries). Utility numbers "
            "are NOT comparable to published MS MARCO results.", D, n_q,
        )
        ds = make_synthetic(D=D, d=SYNTH_DIM, n_queries=n_q,
                            k_relevant=SYNTH_K_RELEVANT, seed=seed)
        ds.name = "msmarco"
    elif max_docs is not None or max_queries is not None:
        ds = ds.subsample(n_docs=max_docs, n_queries=max_queries, seed=seed)

    if embed:
        ds.ensure_embeddings(model=model)
    return ds


try:
    register("msmarco", load_msmarco)
except Exception:  # noqa: BLE001 -- registration must never fail an import
    DATASET_REGISTRY["msmarco"] = load_msmarco


__all__ = ["load_msmarco", "DEFAULT_MAX_DOCS", "DATASET_REGISTRY"]
