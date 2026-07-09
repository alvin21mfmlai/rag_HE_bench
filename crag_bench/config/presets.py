"""Named presets: placement designs, workload ladders, and security tiers.

These encode the paper's default operator map (Table 1) and the four-level benchmark
ladder (Sec. 6.1) so experiments can be assembled by name.
"""

from __future__ import annotations

from .schema import DesignKind, DesignSpec, Level, Workload


# --------------------------------------------------------------------------------------
# Designs under comparison
# --------------------------------------------------------------------------------------
# Stage order: s1_query_embed, s2_similarity, s3_topk, s4_context, s5_generation, s6_token_control
# Default operator map (Table 1): CKKS for arithmetic-heavy stages, TFHE for control-heavy
# stages, with conversion boundaries derived automatically between differing schemes.

PROPOSED_PLACEMENT = {
    "s1_query_embed": "ckks",   # packed linear algebra
    "s2_similarity": "ckks",    # dot products / distances
    "s3_topk": "tfhe",          # comparisons / membership bits / routing
    "s4_context": "tfhe",       # oblivious selection / fixed slots
    "s5_generation": "ckks",    # attention / FFN / residual arithmetic
    "s6_token_control": "tfhe", # argmax / sampling proxy / stopping
}


def make_designs() -> dict:
    """Return the canonical {name -> DesignSpec} comparison set."""
    return {
        DesignKind.CKKS_ONLY.value: DesignSpec(
            kind=DesignKind.CKKS_ONLY,
            placement={s: "ckks" for s in DesignSpec.STAGES},
            description=("Monolithic CKKS: comparisons, top-k, argmax and stopping are "
                         "evaluated with polynomial / sign approximations. No conversion "
                         "boundaries, but control accuracy and depth suffer."),
        ),
        DesignKind.TFHE_ASSISTED.value: DesignSpec(
            kind=DesignKind.TFHE_ASSISTED,
            placement=dict(PROPOSED_PLACEMENT),
            description=("Proposed stage-aware hybrid: CKKS keeps SIMD arithmetic "
                         "(embedding, similarity, generation); TFHE handles compact "
                         "control (top-k, context selection, token control). Conversions "
                         "at s2->s3, s4->s5, s5->s6."),
        ),
        DesignKind.ALT_HYBRID.value: DesignSpec(
            kind=DesignKind.ALT_HYBRID,
            placement={
                "s1_query_embed": "ckks", "s2_similarity": "ckks",
                "s3_topk": "tfhe", "s4_context": "tfhe",
                "s5_generation": "tfhe", "s6_token_control": "tfhe",
            },
            description=("Coarse layer-wise hybrid (the partition BLB critiques): once "
                         "control forces a switch to TFHE after similarity, the pipeline "
                         "stays in TFHE, forcing generation arithmetic into TFHE. Single "
                         "conversion boundary at s2->s3 but very costly generation."),
        ),
        DesignKind.TFHE_ONLY.value: DesignSpec(
            kind=DesignKind.TFHE_ONLY,
            placement={s: "tfhe" for s in DesignSpec.STAGES},
            description=("Monolithic TFHE stress baseline: all arithmetic emulated with "
                         "PBS-heavy integer circuits. Maximal control fidelity, worst "
                         "arithmetic throughput."),
        ),
    }


def make_hierarchical_design() -> DesignSpec:
    """The proposed design with the hierarchical CKKS->TFHE top-k operator at s3.

    Identical to ``tfhe_assisted`` except that s3 uses the intra-stage hybrid: a packed
    CKKS pre-screen (oblivious bisection + band mask) eliminates every candidate provably
    below the top-k boundary, and exact TFHE selection runs only over a fixed public-size
    survivor band (components/topk.py). Not part of :func:`make_designs` so the standard
    four-design tables are unchanged; used by the dedicated hierarchical experiments.
    """
    placement = dict(PROPOSED_PLACEMENT)
    placement["s3_topk"] = "hybrid"
    return DesignSpec(
        kind=DesignKind.TFHE_ASSISTED,
        placement=placement,
        description=("Proposed stage-aware hybrid with hierarchical top-k: CKKS SIMD "
                     "pre-screen prunes to a fixed public-size band, exact TFHE "
                     "refinement selects within it. O(|D|/slots) SIMD ops + O(B_max) "
                     "PBS instead of O(|D|) PBS."),
    )


def design_from_dict(d: dict) -> DesignSpec:
    return DesignSpec(
        kind=DesignKind(d["kind"]),
        placement=dict(d.get("placement", {})),
        description=d.get("description", ""),
    )


# --------------------------------------------------------------------------------------
# Workload ladders per benchmark level
# --------------------------------------------------------------------------------------
def kernel_workloads() -> list:
    """Level 1: small, vary embedding dimension and candidate count for kernels."""
    out = []
    for d in (128, 256, 384, 768, 1024):
        out.append(Workload(D=64, d=d, k=5, T_max=64, L_max=16, b=1, lam=128,
                            name=f"kernel_d{d}"))
    for D in (16, 64, 256, 1024):
        out.append(Workload(D=D, d=384, k=5, T_max=64, L_max=16, b=1, lam=128,
                            name=f"kernel_D{D}"))
    return out


def component_workloads() -> list:
    """Level 2: moderate workloads exercising each component."""
    out = []
    for D in (256, 1024, 4096):
        for k in (3, 5, 10):
            out.append(Workload(D=D, d=384, k=k, T_max=128, L_max=32, b=1, lam=128,
                                name=f"comp_D{D}_k{k}"))
    return out


def small_e2e_workloads() -> list:
    """Level 3: bounded end-to-end RAG."""
    return [
        Workload(D=100, d=384, k=3, T_max=128, L_max=32, b=1, lam=128,
                 hidden=384, layers=6, heads=6, vocab=30522, vocab_subset=128,
                 name="e2e_tiny"),
        Workload(D=1000, d=384, k=5, T_max=256, L_max=64, b=1, lam=128,
                 hidden=768, layers=12, heads=12, vocab=30522, vocab_subset=256,
                 name="e2e_small"),
    ]


def large_workloads() -> list:
    """Level 4: medium-to-large sweep over |D|, d, k, T_max, L_max."""
    out = []
    for D in (10_000, 100_000, 1_000_000):
        out.append(Workload(D=D, d=768, k=10, T_max=512, L_max=128, b=1, lam=128,
                            hidden=768, layers=12, heads=12, vocab=32000, vocab_subset=256,
                            name=f"large_D{D}"))
    for d in (384, 768, 1024, 1536):
        out.append(Workload(D=100_000, d=d, k=10, T_max=512, L_max=128, b=1, lam=128,
                            hidden=1024, layers=24, heads=16, vocab=32000, vocab_subset=512,
                            name=f"large_d{d}"))
    for L in (64, 128, 256, 512):
        out.append(Workload(D=100_000, d=768, k=10, T_max=1024, L_max=L, b=1, lam=128,
                            hidden=1024, layers=24, heads=16, vocab=32000, vocab_subset=512,
                            name=f"large_L{L}"))
    for lam in (128, 192, 256):
        out.append(Workload(D=100_000, d=768, k=10, T_max=512, L_max=128, b=1, lam=lam,
                            hidden=768, layers=12, heads=12, vocab=32000, vocab_subset=256,
                            name=f"large_lam{lam}"))
    return out


WORKLOADS_BY_LEVEL = {
    Level.KERNEL: kernel_workloads,
    Level.COMPONENT: component_workloads,
    Level.SMALL_E2E: small_e2e_workloads,
    Level.LARGE: large_workloads,
}


SECURITY_TIERS = (128, 192, 256)
