"""Level-2 generation-block component (Sec. 6.1; Sec. 5, stage s5_generation).

Cost of evaluating *one* transformer block under CKKS at the workload's hidden size -- the
arithmetic-heavy decode stage of the operator map (Table 1). A block comprises:

  * QKV projections   -- three hidden x hidden matvecs (Q, K, V).
  * attention scores  -- Q.K^T inner products + the (linearized) value aggregation.
  * FFN up / down     -- hidden x ffn and ffn x hidden matvecs (ffn = 4*hidden by default).

Each linear is realized as packed CKKS matvecs / muls (``MUL_CC``/``MUL_CP`` + ``ROTATE``
for the rotate-and-add reductions + ``RESCALE``), so the component records the
multiplications, rotations and rescales the paper reports, tracks the consumed
*multiplicative depth*, and triggers a CKKS bootstrap whenever the depth would exceed
``params.mult_depth`` (Sec. 2.3 -- the depth pressure that stage-aware placement keeps off
the critical path). Peak memory is captured via :func:`memory_probe`.

For real CKKS the hidden dimension is capped to a measured tile (``_HIDDEN_TILE``) so the
component remains a bounded microbenchmark; the tiling factor is recorded in ``extra`` so
the Level-4 composition can scale the cost to the full hidden size (generation is
~O(layers * tokens * hidden^2), Sec. 5 / composition.py). The block is deterministic given
the workload.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from ..backends.base import CT, BackendBundle, OpType
from ..config.schema import Workload
from ..metrics import OpOutcome, memory_probe, time_repeat
from ..utils.seed import rng

STAGE = "s5_generation"

# Tile the hidden dimension to this size so a real-CKKS block stays a bounded measurement;
# the realized tiling factor is recorded so cost scales to the full hidden size downstream.
_HIDDEN_TILE = 128
# Number of encrypted rows used to represent each projection (a measured sample of the
# hidden x hidden matrix), scaled by the tiling factor in the cost model.
_ROW_SAMPLE = 8


def _matvec_block(ckks, rows: List[CT], x_ct: CT, span: int) -> List[CT]:
    """One packed matvec over a sample of ``rows`` (dot per row): MUL + INNER_SUM chain."""
    return [ckks.dot(r, x_ct, span=span) for r in rows]


# A TFHE integer ciphertext-ciphertext multiply has no native primitive; the standard
# construction (square look-up tables: a*b = ((a+b)^2 - (a-b)^2)/4) costs ~2 programmable
# bootstraps. Each multiply-accumulate is therefore ~2 PBS + a couple of LWE adds. This is
# the per-MAC cost that makes dense arithmetic ruinous under TFHE (Sec. 5).
_TFHE_PBS_PER_MAC = 2
# Tile of MACs actually executed (then scaled to the full block) so the measurement stays
# bounded even though the modeled MAC count is in the millions.
_TFHE_MAC_TILE = 6


def _block_mac_count(hidden: int, ffn: int, t_max: int, n_tokens: int) -> int:
    """Multiply-accumulates in one transformer block: QKV + attention + FFN, per token.

    QKV = 3*h^2, FFN up+down = 2*h*ffn (= 8*h^2 for ffn=4h), attention (QK^T + A.V) ~ 2*T*h.
    """
    per_token = 3 * hidden * hidden + 2 * hidden * ffn + 2 * t_max * hidden
    return int(per_token * max(1, n_tokens))


def _generation_block_tfhe(bundle: BackendBundle, workload: Workload, *,
                           n_tokens: int, repeats: int, warmup: int) -> OpOutcome:
    """Cost of one transformer block evaluated under TFHE integer arithmetic (s5_generation).

    Models every multiply-accumulate as a PBS-based integer multiply (~``_TFHE_PBS_PER_MAC``
    programmable bootstraps) plus LWE additions. A small tile of MACs is actually executed on
    ``bundle.tfhe`` and the op-count diff is then scaled by ``full_MACs / tile_MACs`` -- so the
    reported PBS count and modeled latency reflect the full block (millions of PBS) while the
    measurement itself stays bounded. This makes the cost of the ``alt_hybrid`` / ``tfhe_only``
    placements (which force generation into TFHE) explicit and comparable to the CKKS path.
    """
    tfhe = bundle.tfhe
    caps = tfhe.capabilities
    hidden = max(1, int(workload.hidden))
    ffn = 4 * hidden
    t_max = max(1, int(workload.T_max))
    full_macs = _block_mac_count(hidden, ffn, t_max, max(1, int(n_tokens)))
    tile = _TFHE_MAC_TILE
    tile_macs = tile * tile

    g = rng(9700 + hidden + 13 * t_max)
    vmax = max(1, (1 << int(getattr(tfhe.params, "plaintext_bits", 4))) - 1)
    a_cts = [tfhe.encrypt_int(int(v)) for v in g.integers(0, vmax + 1, size=tile)]
    b_cts = [tfhe.encrypt_int(int(v)) for v in g.integers(0, vmax + 1, size=tile)]

    bundle.reset_counters()
    baseline = tfhe.counter.snapshot()

    def fn() -> None:
        # A tile_x x tile matvec: each (i,j) MAC = a TFHE integer multiply (~2 PBS) + an add.
        acc = tfhe.encrypt_int(0)
        for i in range(tile):
            for j in range(tile):
                s = tfhe.add(a_cts[i], b_cts[j])
                p1 = tfhe.pbs(s, lambda v: (v * v) // 4)          # square LUT (PBS)
                p2 = tfhe.pbs(a_cts[i], lambda v: (v * v) // 4)   # square LUT (PBS)
                acc = tfhe.add(acc, tfhe.add(p1, p2))

    with memory_probe() as mem:
        timing = time_repeat(fn, repeats=max(1, repeats), warmup=warmup)
    # Per-invocation tile counts, scaled up to the full block's MAC count.
    factor = float(full_macs) / float(max(1, tile_macs))
    counter = tfhe.counter.diff(baseline).scaled(1.0 / (repeats + warmup)).scaled(factor)

    out = OpOutcome(name="generation_block", scheme="tfhe", stage=STAGE,
                    timing=timing, counter=counter,
                    modeled=not caps.is_real, is_real_fhe=caps.is_real,
                    memory=mem, ciphertext_count=hidden)
    out.extra.update({
        "hidden": hidden, "ffn": ffn, "t_max": t_max, "n_tokens": n_tokens,
        "full_macs": full_macs, "tile_macs": tile_macs, "scale_factor": factor,
        "pbs": int(counter.total(OpType.PBS)),
        "pbs_per_mac": _TFHE_PBS_PER_MAC,
        "note": "generation arithmetic forced into TFHE (coarse-partition cost)",
    })
    return out


def run_generation_block(bundle: BackendBundle, workload: Workload, *,
                         scheme: str = "ckks", n_tokens: int = 1,
                         repeats: int = 2, warmup: int = 1) -> OpOutcome:
    """Cost of one transformer block at ``workload.hidden`` under CKKS (s5_generation).

    Evaluates QKV projections, attention scores, and the FFN up/down projections as packed
    CKKS matvecs over a measured row sample, for ``n_tokens`` decode positions. Tracks
    multiplicative depth and bootstraps when the depth budget is exhausted.

    Returns an :class:`OpOutcome` with ``stage="s5_generation"``, ``scheme="ckks"``, the
    op-count diff (multiplications / rotations / rescales / bootstraps), the noted
    ``mult_depth``, peak memory, and ``extra`` recording the hidden-dimension tiling factor
    for downstream cost scaling.

    When ``scheme="tfhe"`` (the placement forced by the ``alt_hybrid`` / ``tfhe_only``
    designs) the block's dense arithmetic is instead modeled as TFHE integer matvecs --
    every multiply-accumulate is a PBS-heavy circuit, so the cost is orders of magnitude
    larger than CKKS. This quantifies the BLB critique that a coarse layer-wise partition,
    which forces generation arithmetic into TFHE, is impractical (Sec. 3 / Sec. 5).
    """
    if scheme == "tfhe":
        return _generation_block_tfhe(bundle, workload, n_tokens=n_tokens,
                                      repeats=repeats, warmup=warmup)
    ckks = bundle.ckks
    caps = ckks.capabilities
    hidden = max(1, int(workload.hidden))
    ffn = 4 * hidden
    n_tokens = max(1, int(n_tokens))

    # Tile the hidden dimension for a bounded measurement (real CKKS especially).
    tile = min(hidden, _HIDDEN_TILE)
    rows = min(_ROW_SAMPLE, tile)
    tiling_factor = float(hidden) / float(tile) if tile else 1.0
    ffn_factor = float(ffn) / float(tile) if tile else 1.0

    g = rng(9500 + hidden + 17 * n_tokens)
    x_vec = g.standard_normal(tile).astype(float)
    proj_rows = [g.standard_normal(tile).astype(float) for _ in range(rows)]

    bundle.reset_counters()
    x_ct = ckks.encrypt(x_vec.tolist())
    row_cts = [ckks.encrypt(r.tolist()) for r in proj_rows]
    baseline = ckks.counter.snapshot()

    result_box: Dict[str, list] = {}
    depth_budget = int(ckks.params.mult_depth)

    def fn() -> None:
        produced: List[CT] = []
        # Track consumed multiplicative depth across the block; bootstrap on overflow.
        consumed = 0

        def step_matvec(label: str) -> None:
            nonlocal consumed
            outs = _matvec_block(ckks, row_cts, x_ct, span=tile)
            # A matvec dot consumes one multiplicative level (the MUL_CC inside dot).
            consumed += 1
            if consumed >= depth_budget:
                # Depth budget exhausted: refresh the working ciphertext (Sec. 2.3).
                outs = [ckks.bootstrap(o) for o in outs]
                consumed = 0
            produced.extend(outs)

        for _ in range(n_tokens):
            step_matvec("q")
            step_matvec("k")
            step_matvec("v")
            # attention scores: Q.K^T as encrypted inner products over the tile.
            for q_ct in produced[:rows]:
                ckks.dot(q_ct, x_ct, span=tile)
            # FFN up then down projections.
            step_matvec("ffn_up")
            step_matvec("ffn_down")
        result_box["cts"] = produced

    with memory_probe() as mem:
        timing = time_repeat(fn, repeats=repeats, warmup=warmup)
    counter = ckks.counter.diff(baseline).scaled(1.0 / (repeats + warmup))

    out = OpOutcome(name="generation_block", scheme="ckks", stage=STAGE,
                    timing=timing, counter=counter,
                    modeled=not caps.is_real, is_real_fhe=caps.is_real,
                    memory=mem, ciphertext_count=1 + rows)
    # Correctness here is depth/level consistency rather than a numeric reference: the block
    # is a cost measurement. Flag whether any bootstrap was needed within the depth budget.
    bootstraps = int(counter.total(OpType.BOOTSTRAP))
    out.extra.update({
        "hidden": hidden, "ffn": ffn, "tile": tile, "rows_sampled": rows,
        "n_tokens": n_tokens,
        "tiling_factor": tiling_factor, "ffn_factor": ffn_factor,
        "mult_depth": int(counter.mult_depth),
        "depth_budget": depth_budget,
        "bootstraps": bootstraps,
        "multiplications": int(counter.total(OpType.MUL_CC) + counter.total(OpType.MUL_CP)),
        "rotations": int(counter.total(OpType.ROTATE)),
        "rescales": int(counter.total(OpType.RESCALE)),
    })
    return out
