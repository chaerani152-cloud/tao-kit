"""Validator template for subnet {{SUBNET_NAME}}.

validate() scores each miner output and applies the anti-gaming rules
from incentive.py: graduated copy penalty (L1 residual distance) +
diversity bonus, then a stake-weighted (log1p) emission split.

v1 (audit 15 Des 2026): copy detection previously used cosine
similarity of residuals > 0.98 — the same mechanism as SubnetScope's
weight-copy signal. Replaced with normalised L1 residual distance.
"""

import math

from incentive import residual_distance, score


def validate(outputs, task, stakes):
    """outputs: {miner_id: output vector}; stakes: {miner_id: stake}.

    Returns {miner_id: emission share} summing to 1.0.
    """
    scores = {}
    for mid, out in outputs.items():
        scores[mid] = score(out, task)

    # Copy penalty (GRADUATED): residual near-identical to the best
    # output (L1 distance < 0.35) is not original work. Compare
    # RESIDUALS (output - task), not raw outputs.
    residuals = {m: [o - t for o, t in zip(out, task)] for m, out in outputs.items()}
    best = max(outputs, key=lambda m: scores[m])
    for mid in outputs:
        if mid == best:
            continue
        d = residual_distance(residuals[mid], residuals[best])
        if d < 0.35:
            scores[mid] *= 0.1 + 0.8 * (d / 0.35)

    # Diversity bonus: output far from everyone else's is original.
    for mid in outputs:
        others = [o for o in outputs if o != mid]
        if others and all(
            residual_distance(residuals[mid], residuals[o]) > 0.8 for o in others
        ):
            scores[mid] *= 1.1

    weights = {m: math.log1p(max(stakes.get(m, 1.0), 0.0)) for m in outputs}
    denom = sum(scores[m] * weights[m] for m in outputs)
    if denom <= 0:
        return {m: 1.0 / len(outputs) for m in outputs}
    return {m: scores[m] * weights[m] / denom for m in outputs}
