"""Miner template for subnet {{SUBNET_NAME}}.

Replace produce() with your real commodity: model inference, data
collection, compute, etc. The validator calls produce(task) and scores
the output with incentive.score().
"""

import random


def produce(task, seed=None):
    """Return an output vector for the given task vector."""
    rng = random.Random(seed)
    return [t + rng.gauss(0, 0.05) for t in task]
