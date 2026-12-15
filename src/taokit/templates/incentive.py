"""Incentive mechanism for subnet {{SUBNET_NAME}}.

Design goals (v1, rekonstruksi audit 15 Des 2026):
1. Reward quality (low error vs ground truth).
2. Punish copying with a GRADUATED penalty based on L1 residual
   distance to the leader — not cosine similarity (that mechanism is
   already used by SubnetScope's weight-copy signal).
3. Reward originality: miners whose outputs are far from everyone
   else's earn a diversity bonus.
4. Diminishing returns on stake: emission weight is log(1 + stake),
   so splitting stake across Sybil identities does not increase
   total share.
"""


def score(output, task):
    """Quality score in [0, 1]: 1 - normalised MSE vs ground truth."""
    mse = sum((o - t) ** 2 for o, t in zip(output, task)) / len(task)
    return max(0.0, 1.0 - mse)


def stake_weight(stake):
    """Diminishing-returns stake weight (log1p, v1)."""
    import math

    return math.log1p(stake)


def residual_distance(a, b):
    """Normalised L1 distance between two residual vectors.

    Near 0 = near-identical (copy); ~1.1 = independent noise.
    Copy threshold used by the simulator: < 0.35.
    """
    if not a or not b:
        return 1.0
    mean_abs_diff = sum(abs(x - y) for x, y in zip(a, b)) / len(a)
    scale = (sum(abs(x) for x in a) + sum(abs(y) for y in b)) / (2 * len(a))
    # Floor skala 0.01: bila satu residual nyaris nol, skala yang
    # mengecil akan membuat salinan kecil terlihat "jauh" dan lolos.
    scale = max(scale, 0.01)
    if scale < 1e-9:
        return 1.0
    return mean_abs_diff / scale
