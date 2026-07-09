# Datasets

`crag_bench` drives its retrieval-utility metrics (recall@k, nDCG, MRR, top-*k* and
ranking agreement — Sec. 6.3, Group 3) from dense-retrieval datasets. Every dataset is a
`crag_bench.datasets.base.RetrievalDataset` (corpus, queries, qrels, optional
`doc_emb` / `query_emb`). The **only always-available** dataset is the synthetic one;
real corpora are optional and **fall back to synthetic** when their dependency or the
network is missing. `import crag_bench` never fails for want of `ir_datasets` /
`datasets`.

List the registered ids at runtime:

```bash
crag-bench list                 # datasets: synthetic, scifact, ..., msmarco, nq
```

---

## 1. Registered datasets

| Id | Family | Approx. corpus size `|D|` | Approx. #queries | Loader module |
| --- | --- | --- | --- | --- |
| `synthetic` | synthetic (planted relevants) | caller-chosen `D` | caller-chosen | `datasets/synthetic.py` |
| `scifact` | BEIR | 5,183 | 300 | `datasets/beir.py` |
| `nfcorpus` | BEIR | 3,633 | 323 | `datasets/beir.py` |
| `fiqa` | BEIR | 57,638 | 648 | `datasets/beir.py` |
| `arguana` | BEIR | 8,674 | 1,406 | `datasets/beir.py` |
| `scidocs` | BEIR | 25,657 | 1,000 | `datasets/beir.py` |
| `trec-covid` | BEIR | 171,332 | 50 | `datasets/beir.py` |
| `hotpotqa` | BEIR | 5,233,329 | 7,405 | `datasets/beir.py` |
| `msmarco` | MS MARCO passage | ~8.8M (subsampled to 20,000) | ~ (subsampled to 200) | `datasets/msmarco.py` |
| `nq` | Natural Questions (BEIR `nq`) | ~2.68M (subsampled to 20,000) | ~ (subsampled to 200) | `datasets/nq.py` |

Sizes above are the *full-corpus* figures used to drive each loader's synthetic-fallback
sizing (`BEIR_SPECS` in `beir.py`); the actual loaded `|D|` is governed by `max_docs`
(see below). For the large open-domain corpora (`msmarco`, `nq`) the loaders **subsample
heavily by default** (`max_docs=20000`, `max_queries=200`) because an encrypted
end-to-end run over millions of passages is not tractable.

---

## 2. How datasets are loaded

Each real loader has a uniform signature and tries two real backends in order, then falls
back:

```python
loader(max_docs=None, max_queries=None, seed=0, embed=False, model=None) -> RetrievalDataset
```

1. **`ir_datasets`** — streamed (so multi-million-doc corpora like `hotpotqa` /
   `trec-covid` never fully materialize when subsampling).
2. **Hugging Face `datasets`** — the `BeIR/*` mirrors (`corpus`, `queries`, and the
   `<repo>-qrels` companion), also streamed.
3. **Synthetic fallback** — `make_synthetic` sized to the corpus, with planted relevant
   documents so recall@k stays well-defined.

When subsampling, **every relevant document for a kept query is force-retained** (and
counted toward the doc budget) before the remaining budget is filled with random
non-relevant docs, so retrieval utility stays meaningful on the subsample
(`RetrievalDataset.subsample`).

Resolve a dataset by id through the registry:

```python
from crag_bench.datasets import load_dataset
ds = load_dataset("scifact", max_docs=2000, max_queries=100, seed=0)
ds = load_dataset("synthetic", D=1000, d=384, k_relevant=5, seed=0)
```

The Level-3 runner sizes the corpus to the workload automatically
(`max_docs = workload.D`) and calls `ensure_embeddings(dim=workload.d)`.

---

## 3. Embeddings

`crag_bench.datasets.embeddings.embed_texts(texts, model_name=..., cache_dir="results/emb_cache")`
produces `(N, dim)` float embeddings:

- **Real encoder:** `sentence-transformers` (which pulls in `torch`). The default model
  is `sentence-transformers/all-MiniLM-L6-v2` (`dim=384`).
- **Deterministic fallback:** when `torch` / `sentence-transformers` are unavailable or a
  model can't be downloaded, a **deterministic feature-hashing embedding** is used
  (signed SHA-256 bucketing of whitespace tokens, L2-normalized). It is reproducible and
  needs no network, but is **not** semantically meaningful.
- **Caching:** results are cached to `results/emb_cache/<hash>.npy`, keyed by a content
  hash of `(model_name, texts)`. The cache is consulted before any encoder loads, so the
  fallback path is cached too.

`default_dim(model_name)` returns the encoder's output dimension (384 for MiniLM/E5-small
families, 768 default).

For purely synthetic corpora the texts are empty placeholders — `ensure_embeddings`
synthesizes random **unit** vectors of the requested dimension instead (the geometry, not
the tokens, carries the retrieval signal).

---

## 4. The synthetic dataset (offline fallback)

`make_synthetic(D, d, n_queries=20, k_relevant=5, n_clusters=10, seed=0)` builds a
dense-retrieval dataset with **planted relevant documents** so retrieval utility is
meaningful with no external data:

- documents are drawn around `n_clusters` cluster centers on the unit sphere;
- each query is anchored to a cluster and its `k_relevant` relevant docs are placed
  *near the query vector* (tight scatter) and snapped onto real corpus rows;
- `qrels` records exactly those planted documents.

Everything is unit-normalized (cosine similarity = inner product, matching the CKKS
similarity kernel), and fully deterministic given `seed`. The synthetic dataset is both
the lower-rung default and the **universal fallback** for every real loader.

When a real loader falls back, it logs a clear warning, e.g.:

```
BEIR 'scifact' unavailable via ir_datasets/datasets (no data or network);
falling back to synthetic corpus (~5183 docs). Utility numbers are NOT
comparable to published BEIR results.
```

so offline / fallback numbers are never mistaken for real-corpus numbers.

---

## 5. Pre-fetching and caching (offline-safe)

Pre-fetch and cache real corpora + embeddings with `scripts/download_datasets.py`:

```bash
# Pre-fetch a heavily-subsampled, embedded cache of several datasets.
python scripts/download_datasets.py --datasets scifact,nfcorpus,fiqa --max-docs 2000 --embed

# All registered real datasets, default caps.
python scripts/download_datasets.py --datasets all --max-docs 5000

# Safe to run with no network: every dataset that cannot be fetched is reported as a
# synthetic fallback and the script still exits 0.
python scripts/download_datasets.py --datasets msmarco,nq --max-docs 20000 --embed
```

Flags:

- `--datasets` — comma-separated ids, or `all` for every registered real dataset.
- `--max-docs` / `--max-queries` — subsample caps (default 20,000 / 200).
- `--embed` — also compute and cache embeddings (uses the encoder if installed, else the
  hashing fallback).
- `--model` — sentence-transformer model id for embeddings.
- `--cache-dir` — embedding cache directory (default `results/emb_cache`).
- `--seed` — RNG seed for subsampling / synthetic fallback.

The script falls back gracefully per dataset and never raises on a missing dependency or
absent network, so it is safe to run offline (it simply reports the synthetic fallback
and continues). Downloaded corpora are cached by `ir_datasets` / HF `datasets` in their
standard cache locations; embeddings are cached under `--cache-dir`.


## Dataset licenses and terms of use

This repository contains **no dataset content**. All corpora are fetched at runtime by
the user, and users are responsible for complying with each dataset's terms:

| Dataset | Source / loader | Terms |
| --- | --- | --- |
| BEIR suite (scifact, nfcorpus, fiqa, arguana, scidocs, trec-covid, hotpotqa) | `ir_datasets` / HuggingFace | Per-dataset licenses (e.g., HotpotQA CC BY-SA 4.0; TREC-COVID dataset license); see the BEIR repository for the full matrix |
| MS MARCO | `ir_datasets` / HuggingFace | Microsoft terms: **non-commercial research purposes only** |
| Natural Questions | HuggingFace | CC BY-SA 3.0 |
| synthetic | generated locally | no restrictions |
