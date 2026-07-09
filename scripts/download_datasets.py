#!/usr/bin/env python
"""Pre-fetch and cache the benchmark's retrieval datasets + embeddings (Sec. 6.1/6.2).

The Level-3 small end-to-end benchmark runs over real retrieval corpora (BEIR / MS MARCO
/ NQ). Fetching and embedding them can be slow and needs network access, so this script
warms the caches *ahead of time* and offline-safely:

  * each dataset is loaded through its registered loader
    (:func:`crag_bench.datasets.load_dataset`), which streams + subsamples real corpora;
  * with ``--embed`` it also computes and caches dense embeddings via
    :func:`crag_bench.datasets.embeddings.embed_texts` (real encoder if installed, else a
    deterministic hashing fallback);
  * if a dataset (or the network, or an optional dependency) is unavailable, the loader
    transparently falls back to a sized **synthetic** corpus and this script reports the
    fallback and keeps going -- it never raises and always exits 0 on a clean run.

Real corpora are cached by ``ir_datasets`` / Hugging Face ``datasets`` in their standard
cache directories; embeddings are cached under ``--cache-dir`` (default
``results/emb_cache``) keyed by a content hash, so a later benchmark run re-uses them.

Examples
--------
    python scripts/download_datasets.py --datasets scifact,nfcorpus --max-docs 2000 --embed
    python scripts/download_datasets.py --datasets all --max-docs 5000
    python scripts/download_datasets.py --datasets msmarco,nq --max-docs 20000 --embed
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional

# Allow running as a plain script (``python scripts/download_datasets.py``) before
# ``pip install -e .`` by putting the project root on sys.path.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# Real retrieval datasets registered by crag_bench.datasets (synthetic is excluded from
# the default "all" set because it needs no pre-fetching -- it is generated on demand).
REAL_DATASET_IDS = [
    "scifact", "nfcorpus", "fiqa", "arguana", "scidocs", "trec-covid", "hotpotqa",
    "msmarco", "nq",
]


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="download_datasets",
        description="Pre-fetch + cache BEIR / MS MARCO / NQ datasets and embeddings "
                    "(offline-safe; falls back to synthetic).",
    )
    parser.add_argument(
        "--datasets", default="all",
        help="comma-separated dataset ids, or 'all' for every registered real dataset "
             f"({', '.join(REAL_DATASET_IDS)}).",
    )
    parser.add_argument(
        "--max-docs", type=int, default=20000,
        help="subsample cap on corpus size |D| (default: 20000). Use a large value or a "
             "negative value to disable the cap (None).",
    )
    parser.add_argument(
        "--max-queries", type=int, default=200,
        help="subsample cap on the number of queries (default: 200; negative disables).",
    )
    parser.add_argument(
        "--embed", action="store_true",
        help="also compute and cache dense embeddings for the corpus + queries.",
    )
    parser.add_argument(
        "--model", default=None,
        help="sentence-transformer model id for embeddings (default: the suite default, "
             "all-MiniLM-L6-v2; ignored when the encoder is unavailable).",
    )
    parser.add_argument(
        "--cache-dir", default="results/emb_cache",
        help="embedding cache directory (default: results/emb_cache).",
    )
    parser.add_argument(
        "--seed", type=int, default=0,
        help="RNG seed for subsampling / synthetic fallback (default: 0).",
    )
    return parser.parse_args(argv)


def _resolve_dataset_ids(spec: str) -> List[str]:
    """Resolve the ``--datasets`` spec into a concrete list of registered ids."""
    spec = spec.strip().lower()
    if spec in ("all", "*", ""):
        return list(REAL_DATASET_IDS)
    ids = [s.strip() for s in spec.split(",") if s.strip()]
    return ids


def _cap(value: int) -> Optional[int]:
    """Map a CLI cap (negative => unlimited) onto the loader's Optional[int] argument."""
    return None if value is not None and value < 0 else value


def _is_synthetic_fallback(ds, dsid: str) -> bool:
    """Heuristic: a real id that came back named 'synthetic...' fell back offline."""
    name = (getattr(ds, "name", "") or "").lower()
    return dsid not in ("synthetic",) and name.startswith("synthetic")


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)

    # Imported here (not at module top) so a partial install still prints --help.
    from crag_bench.datasets import DATASET_REGISTRY, load_dataset
    from crag_bench.utils.logging import get_logger

    log = get_logger("download_datasets")

    requested = _resolve_dataset_ids(args.datasets)
    max_docs = _cap(args.max_docs)
    max_queries = _cap(args.max_queries)

    n_ok = 0
    n_fallback = 0
    n_failed = 0

    for dsid in requested:
        if dsid not in DATASET_REGISTRY:
            log.warning("Unknown dataset id %r; registered: %s. Skipping.",
                        dsid, ", ".join(sorted(DATASET_REGISTRY)))
            n_failed += 1
            continue

        log.info("Fetching %r (max_docs=%s, max_queries=%s) ...",
                 dsid, max_docs, max_queries)
        try:
            # Real loaders accept (max_docs, max_queries, seed, embed, model). The
            # synthetic loader ignores the unknown kwargs (it accepts **_), so this call
            # is uniform across every registered id.
            ds = load_dataset(
                dsid,
                max_docs=max_docs,
                max_queries=max_queries,
                seed=args.seed,
                embed=args.embed,
                model=args.model,
            )
        except TypeError:
            # The synthetic id's loader has a different signature; call it plainly.
            ds = load_dataset(dsid, seed=args.seed)
            if args.embed:
                try:
                    ds.ensure_embeddings(model=args.model)
                except Exception as exc:  # noqa: BLE001 -- embeddings are best-effort
                    log.warning("Embedding %r failed: %s", dsid, exc)
        except Exception as exc:  # noqa: BLE001 -- never abort the whole batch
            log.warning("Dataset %r failed to load (%s); skipping.", dsid, exc)
            n_failed += 1
            continue

        # Embedding cache write (covers the synthetic-loader branch and any loader that
        # ignored embed=); harmless and cached if already done above.
        if args.embed and (ds.doc_emb is None or ds.query_emb is None):
            try:
                ds.ensure_embeddings(model=args.model)
            except Exception as exc:  # noqa: BLE001
                log.warning("Embedding %r failed: %s", dsid, exc)

        dim = ds.dim if ds.dim is not None else "n/a"
        if _is_synthetic_fallback(ds, dsid):
            n_fallback += 1
            log.warning(
                "%-12s -> SYNTHETIC FALLBACK (%d docs, %d queries, dim=%s). "
                "Real corpus unavailable (no data/network/dep). Utility numbers are NOT "
                "comparable to published results.",
                dsid, ds.num_docs, ds.num_queries, dim,
            )
        else:
            n_ok += 1
            log.info("%-12s -> cached (%d docs, %d queries, dim=%s).",
                     dsid, ds.num_docs, ds.num_queries, dim)

    log.info("Done. real=%d, synthetic_fallback=%d, failed=%d (requested %d).",
             n_ok, n_fallback, n_failed, len(requested))

    # Unknown ids are the only hard failures; missing data/network is an expected,
    # offline-safe fallback and does not fail the run.
    return 0 if n_failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
