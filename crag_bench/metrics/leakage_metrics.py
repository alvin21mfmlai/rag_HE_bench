"""Security & leakage metrics (paper metric group 1, Sec. 4.1 / 4.3 / 6.3).

The threat model (Sec. 4.1) fixes a *permitted leakage* set L_base: under the same
workload tuple B = (|D|, d, k, T_max, L_max, b, lambda) every design is allowed to leak
the workload shape, the (data-independent) ciphertext sizes, the operation schedule, the
padded/oblivious access pattern, and a coarse timing signal -- and nothing more. A design
is *leakage-consistent* iff its only observable metadata equals L_base, all secret
-dependent branches have been padded or removed, and control flow is data-independent
(Sec. 4.3). This module builds the :class:`LeakageProfile` recording exactly that.
"""

from __future__ import annotations

from typing import List, Optional

from ..config.schema import DesignSpec, Workload
from .results import LeakageProfile


# --------------------------------------------------------------------------------------
# L_base: the permitted-leakage tuple (Sec. 4.1 / 4.3)
# --------------------------------------------------------------------------------------
# Workload-shape members (public by assumption) followed by the structural markers a
# correct oblivious implementation is allowed to expose: ciphertext sizes, the operation
# schedule, the padded access pattern, and a coarse-grained timing signal.
L_BASE_KEYS = (
    "lambda", "D", "d", "k", "T_max", "L_max", "b",
    "ct_sizes", "op_schedule", "padded_access", "coarse_time",
)


# --------------------------------------------------------------------------------------
# Protected assets the confidential-RAG design must keep secret (Sec. 4.1, items (a)-(j))
# --------------------------------------------------------------------------------------
PROTECTED_ASSETS: List[str] = [
    "prompt_x",                 # (a) the client's plaintext prompt
    "query_embedding_q",        # (b) the encrypted query representation
    "similarity_scores",        # (c) per-document relevance scores s_i
    "selected_indices",         # (d) top-k identities I_k
    "selected_context",         # (e) the assembled context C_k
    "intermediate_activations", # (f) transformer activations
    "logits",                   # (g) generation logits
    "token_identifiers",        # (h) generated token values
    "stopping_decisions",       # (i) whether/when generation halts
    "output_y",                 # (j) the final answer
]

# Additional asset protected only in the client-/consortium-owned corpus setting
# (Sec. 4.1): under the public-corpus similarity default, document embeddings are the
# cloud's own plaintext rows and are NOT a protected asset of the run.
PRIVATE_CORPUS_ASSET = "document_embeddings"


def build_leakage_profile(
    design: DesignSpec,
    workload: Workload,
    *,
    conversions: int,
    secret_branches: int,
    branches_neutralized: int,
    data_independent: bool = True,
    extra_leakage: Optional[List[str]] = None,
    corpus_private: bool = False,
) -> LeakageProfile:
    """Assemble the leakage accounting for one design + workload.

    ``conversions`` is the number of CKKS<->TFHE boundary crossings the pipeline performs;
    ``secret_branches`` is the count of secret-dependent decisions in the clear algorithm
    and ``branches_neutralized`` how many were made data-independent (padded / replaced by
    oblivious selection). ``data_independent`` is the cloud-side control-flow flag and
    ``extra_leakage`` lists any observable metadata *beyond* L_base (empty for a
    leakage-consistent design). The ``base_leakage`` dict instantiates L_base from the
    workload: the numeric workload-shape members plus the structural markers that a correct
    oblivious implementation is permitted to expose (Sec. 4.1 / 4.3). ``corpus_private``
    adds document embeddings to the protected-asset list (client-/consortium-owned corpus
    setting, Sec. 4.1); the public-corpus similarity default leaves them public.
    """
    base_leakage = {
        "lambda": int(workload.lam),
        "D": int(workload.D),
        "d": int(workload.d),
        "k": int(workload.k),
        "T_max": int(workload.T_max),
        "L_max": int(workload.L_max),
        "b": int(workload.b),
        # Structural markers (Sec. 4.3): present and data-independent by construction.
        "ct_sizes": "data_independent",
        "op_schedule": "fixed",
        "padded_access": "oblivious",
        "coarse_time": "bounded",
    }

    assets = list(PROTECTED_ASSETS)
    if corpus_private:
        assets.append(PRIVATE_CORPUS_ASSET)

    return LeakageProfile(
        protected_assets=assets,
        base_leakage=base_leakage,
        secret_dependent_branches=int(secret_branches),
        branches_padded_or_removed=int(branches_neutralized),
        ckks_tfhe_conversions=int(conversions),
        data_independent=bool(data_independent),
        extra_leakage=list(extra_leakage) if extra_leakage else [],
    )
