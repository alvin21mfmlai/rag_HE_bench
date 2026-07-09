"""Prefetch + evaluate the large retrieval corpora (MS MARCO, NQ) for Level 3.

MS MARCO (~8.8M passages) and NQ (~2.68M docs) are too large to subsample by streaming
(their relevant passages are scattered across the whole corpus). This script downloads the
FULL corpus once via the HuggingFace CDN, builds a *clean tractable subsample* (a sample of
judged queries + all their relevant passages + random distractors up to ``--max-docs``),
embeds it with real MiniLM, caches the embedded :class:`RetrievalDataset` to disk, and runs
the confidential-RAG Level-3 pipeline (all four designs, cost_model + numpy) on it.

Outputs (per dataset):
  * results/datasets_cache/<name>.npz + .json   -- cached corpus/queries/qrels + embeddings
  * results/level3_real_large/<...>/records.jsonl
  * results/level3_real_large/report/table_level3_large_recall.tex

Run (background-friendly, unattended):
    python scripts/prefetch_large_datasets.py --datasets msmarco,nq --max-docs 20000 --max-queries 300
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from crag_bench.config.presets import make_designs
from crag_bench.config.schema import BackendKind, BackendSelection, Workload
from crag_bench.crypto_params.security import resolve_security
from crag_bench.datasets.base import RetrievalDataset
from crag_bench.datasets.embeddings import embed_corpus_queries
from crag_bench.metrics import MeasurementRecord
from crag_bench.utils.io import append_jsonl, ensure_dir, write_json
from crag_bench.utils.logging import get_logger
from crag_bench.utils.seed import rng

_log = get_logger("prefetch_large")

# HF repos + the split that carries evaluation relevance judgements.
_SPECS = {
    "msmarco": {"repo": "BeIR/msmarco", "qrels_splits": ("validation", "test", "train")},
    "nq": {"repo": "BeIR/nq", "qrels_splits": ("test", "validation", "train")},
}
CACHE_DIR = os.path.join("results", "datasets_cache")


# --------------------------------------------------------------------------------------
# Build a tractable subsample from the full HF corpus
# --------------------------------------------------------------------------------------
def build_subsample(name: str, max_docs: int, max_queries: int, seed: int) -> RetrievalDataset:
    """Download the full corpus, sample judged queries + relevants + distractors."""
    from datasets import load_dataset as hf

    spec = _SPECS[name]
    repo = spec["repo"]
    gen = rng(seed)

    # -- qrels (judged queries -> relevant doc ids) ---------------------------------
    _log.info("[%s] loading qrels ...", name)
    qrels_all: Dict[str, Set[str]] = {}
    for split in spec["qrels_splits"]:
        try:
            qr = hf(repo + "-qrels", split=split)
            for row in qr:
                if int(row.get("score", 0) or 0) <= 0:
                    continue
                qid = str(row.get("query-id", row.get("query_id", "")))
                did = str(row.get("corpus-id", row.get("corpus_id", "")))
                qrels_all.setdefault(qid, set()).add(did)
            if qrels_all:
                _log.info("[%s] qrels split '%s': %d judged queries.", name, split, len(qrels_all))
                break
        except Exception as exc:  # noqa: BLE001
            _log.debug("[%s] qrels split '%s' failed: %s", name, split, exc)
    if not qrels_all:
        raise RuntimeError(f"{name}: no qrels available")

    # -- sample judged queries ------------------------------------------------------
    judged = sorted(qrels_all)
    if max_queries and len(judged) > max_queries:
        idx = gen.choice(len(judged), size=max_queries, replace=False)
        judged = [judged[int(i)] for i in sorted(idx)]
    judged_set = set(judged)
    needed_docs: Set[str] = set()
    for qid in judged:
        needed_docs |= qrels_all[qid]
    _log.info("[%s] sampled %d queries, %d relevant docs.", name, len(judged), len(needed_docs))

    # -- query texts (only the sampled judged queries) ------------------------------
    _log.info("[%s] loading query texts ...", name)
    q_texts: Dict[str, str] = {}
    q_stream = hf(repo, "queries", split="queries", streaming=True)
    for row in q_stream:
        qid = str(row.get("_id", row.get("id", "")))
        if qid in judged_set:
            q_texts[qid] = str(row.get("text", "") or "")
            if len(q_texts) >= len(judged_set):
                break

    # -- corpus: single pass collecting relevants + reservoir distractors -----------
    _log.info("[%s] downloading + scanning full corpus (this is the slow step) ...", name)
    t0 = time.time()
    c_full = hf(repo, "corpus", split="corpus")  # non-streaming: full download + Arrow
    n_total = len(c_full)
    _log.info("[%s] corpus downloaded: %d docs in %.0fs.", name, n_total, time.time() - t0)

    distractor_budget = max(0, max_docs - len(needed_docs))
    rel_docs: Dict[str, str] = {}
    distractors: List[Tuple[str, str]] = []
    seen_d = 0
    # Iterate rows (Arrow-backed, low memory) rather than materializing the multi-GB
    # text column. Single pass collecting all relevant docs + reservoir-sampled distractors.
    for row in c_full:
        did = str(row.get("_id") or row.get("id") or "")
        text = (str(row.get("title") or "") + " " + str(row.get("text") or "")).strip()
        if did in needed_docs:
            rel_docs[did] = text
        elif len(distractors) < distractor_budget:
            distractors.append((did, text))
        elif distractor_budget > 0:
            # reservoir sampling so distractors are spread across the whole corpus
            j = int(gen.integers(0, seen_d + 1))
            if j < distractor_budget:
                distractors[j] = (did, text)
        seen_d += 1

    corpus = [(d, t) for d, t in rel_docs.items()] + distractors
    # qrels restricted to docs actually present
    present = {d for d, _ in corpus}
    qrels = {q: {d for d in qrels_all[q] if d in present} for q in judged}
    qrels = {q: r for q, r in qrels.items() if r}
    queries = [(q, q_texts.get(q, "")) for q in qrels]
    _log.info("[%s] subsample: %d docs (%d relevant), %d queries with qrels.",
              name, len(corpus), len(rel_docs), len(queries))

    return RetrievalDataset(name=name, corpus=corpus, queries=queries, qrels=qrels)


# --------------------------------------------------------------------------------------
# Disk cache for an embedded dataset
# --------------------------------------------------------------------------------------
def save_dataset(ds: RetrievalDataset, path_stem: str) -> None:
    ensure_dir(os.path.dirname(os.path.abspath(path_stem)))
    np.savez_compressed(path_stem + ".npz",
                        doc_emb=ds.doc_emb, query_emb=ds.query_emb)
    write_json(path_stem + ".json", {
        "name": ds.name,
        "corpus_ids": [d for d, _ in ds.corpus],
        "query_ids": [q for q, _ in ds.queries],
        "qrels": {q: sorted(r) for q, r in ds.qrels.items()},
    })


def load_cached_dataset(name: str) -> RetrievalDataset:
    """Reconstruct a previously-embedded :class:`RetrievalDataset` from disk (no re-download).

    Texts are not needed for re-evaluation (the embeddings are already computed), so corpus /
    query texts are left empty placeholders; the embeddings + qrels drive the pipeline.
    """
    stem = os.path.join(CACHE_DIR, name)
    meta = json.load(open(stem + ".json", encoding="utf-8"))
    npz = np.load(stem + ".npz")
    corpus = [(cid, "") for cid in meta["corpus_ids"]]
    queries = [(qid, "") for qid in meta["query_ids"]]
    qrels = {q: set(r) for q, r in meta["qrels"].items()}
    return RetrievalDataset(name=meta["name"], corpus=corpus, queries=queries, qrels=qrels,
                            doc_emb=npz["doc_emb"], query_emb=npz["query_emb"])


# --------------------------------------------------------------------------------------
# Evaluate one embedded dataset through the Level-3 pipeline
# --------------------------------------------------------------------------------------
def evaluate(ds: RetrievalDataset, out_dir: str) -> List[MeasurementRecord]:
    from crag_bench.pipeline import ConfidentialRAGPipeline
    from crag_bench.metrics.utility_metrics import ndcg_at_k, recall_at_k, mrr

    wl = Workload(D=ds.num_docs, d=int(ds.dim or 384), k=10, T_max=256, L_max=32, b=1,
                  lam=128, hidden=768, layers=12, heads=12, vocab=30522, vocab_subset=256,
                  name=f"e2e_{ds.name}")
    sec = resolve_security(lam=128, mult_depth=24, enable_bootstrap=True)

    # Real plaintext retrieval quality (design-independent), reported once.
    De, Qe = ds.doc_emb, ds.query_emb
    r = nd = mr = n = 0
    for qi, (qid, _) in enumerate(ds.queries):
        rel = ds.qrels.get(qid, set())
        if not rel:
            continue
        order = np.argsort(-(De @ Qe[qi]))
        rids = [ds.corpus[j][0] for j in order if j < len(ds.corpus)]
        r += recall_at_k(rids, rel, 10); nd += ndcg_at_k(rids, rel, 10); mr += mrr(rids, rel); n += 1
    quality = {"recall_at_k": r / n, "ndcg_at_k": nd / n, "mrr": mr / n, "n": n} if n else None
    _log.info("[%s] real retrieval: %s", ds.name, quality)

    records: List[MeasurementRecord] = []
    jsonl = os.path.join(ensure_dir(os.path.join(out_dir, ds.name)), "records.jsonl")
    if os.path.exists(jsonl):
        os.remove(jsonl)
    for backend in (BackendKind.COST_MODEL, BackendKind.NUMPY):
        bundle = __import__("crag_bench.backends.registry", fromlist=["build_bundle"]).build_bundle(
            BackendSelection(backend, backend, backend), sec, label=backend.value)
        for design in make_designs().values():
            rec = ConfidentialRAGPipeline(bundle, design, dataset=ds).run(wl, repeats=1, warmup=1)
            rec.dataset = ds.name
            if quality:  # stamp the real retrieval quality onto every record
                rec.utility.recall_at_k = quality["recall_at_k"]
                rec.utility.ndcg_at_k = quality["ndcg_at_k"]
                rec.utility.mrr = quality["mrr"]
            rec.extra["real_retrieval"] = quality
            records.append(rec)
            append_jsonl(jsonl, rec.to_dict())
    return records


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Prefetch + evaluate MS MARCO / NQ for Level 3.")
    ap.add_argument("--datasets", default="msmarco,nq")
    ap.add_argument("--max-docs", type=int, default=20000)
    ap.add_argument("--max-queries", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/level3_real_large")
    ap.add_argument("--reeval-cached", action="store_true",
                    help="skip download; reload the cached embedded dataset and re-run the pipeline")
    args = ap.parse_args(argv)

    names = [d.strip() for d in args.datasets.split(",") if d.strip() in _SPECS]
    ensure_dir(CACHE_DIR)
    all_recs: List[MeasurementRecord] = []
    summary = {}
    for name in names:
        try:
            t0 = time.time()
            if args.reeval_cached:
                ds = load_cached_dataset(name)
                _log.info("[%s] reloaded cached dataset (%d docs, %d queries).",
                          name, ds.num_docs, ds.num_queries)
            else:
                ds = build_subsample(name, args.max_docs, args.max_queries, args.seed)
                _log.info("[%s] embedding %d docs + %d queries with MiniLM ...",
                          name, ds.num_docs, ds.num_queries)
                d_emb, q_emb = embed_corpus_queries([t for _, t in ds.corpus],
                                                    [t for _, t in ds.queries], dim=384)
                ds.doc_emb, ds.query_emb = d_emb, q_emb
                save_dataset(ds, os.path.join(CACHE_DIR, name))
            recs = evaluate(ds, args.out)
            all_recs.extend(recs)
            q = recs[0].extra.get("real_retrieval") if recs else None
            summary[name] = {"docs": ds.num_docs, "queries": ds.num_queries,
                             "quality": q, "seconds": round(time.time() - t0, 1)}
            _log.info("[%s] DONE in %.0fs: %s", name, time.time() - t0, q)
        except Exception as exc:  # noqa: BLE001 - one dataset must not abort the other
            import traceback
            _log.warning("[%s] FAILED: %s\n%s", name, exc, traceback.format_exc())
            summary[name] = {"error": str(exc)}

    write_json(os.path.join(args.out, "prefetch_summary.json"), summary)
    print("\n=== PREFETCH + EVAL SUMMARY ===")
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
