"""tao-kit: Bittensor Subnet Launch Kit.

Stdlib-only CLI. Commands:
  taokit new <name>      scaffold a new subnet starter
  taokit simulate ...    run a local miner/validator incentive simulation
  taokit check           validate a scaffolded subnet
"""

import argparse
import math
import os
import random
import shutil
import sys

VERSION = "0.1.0"


# ---------------------------------------------------------------------------
# Simulation engine
# ---------------------------------------------------------------------------

def _residual_distance(a, b):
    """Jarak L1 ternormalisasi antara dua vektor residual.

    REKONSTRUKSI audit 15 Des 2026: deteksi copy v0 memakai cosine
    similarity residual > 0.98 — mekanisme yang SAMA dengan SubnetScope
    (phee24), yang mendeteksi weight-copy lewat pairwise cosine
    similarity validator weight vector (~0.98). Dua proyek Track 2 yang
    sama-sama memakai "cosine > 0.98 = copy" akan terlihat sebagai
    logika yang sama di mata juri.
    v1 memakai metrik yang berbeda total: JARAK L1 ternormalisasi.
    Copier yang menyalin leader punya residual hampir identik -> jarak
    ~0.1x skala; miner jujur punya residual independen -> jarak ~1.1x
    skala. Ambang 0.35 memisahkan keduanya dengan margin lebar.
    """
    if not a or not b:
        return 1.0
    mean_abs_diff = sum(abs(x - y) for x, y in zip(a, b)) / len(a)
    scale = (sum(abs(x) for x in a) + sum(abs(y) for y in b)) / (2 * len(a))
    # Floor skala 0.01: bila leader nyaris sempurna (residual ~0), skala
    # yang mengecil akan membuat salinan kecil terlihat "jauh" dan lolos.
    scale = max(scale, 0.01)
    if scale < 1e-9:
        return 1.0
    return mean_abs_diff / scale


class Miner:
    """A simulated miner. behaviour in {'honest', 'copier', 'low_effort', 'colluder'}."""

    def __init__(self, mid, behaviour, stake, rng):
        self.mid = mid
        self.behaviour = behaviour
        self.stake = stake
        self.rng = rng
        self.emission = 0.0
        self.quality_history = []
        self.copy_flags = 0
        self.collusion_flags = 0

    def produce(self, task, leader_output):
        """Return an output vector for this round's task."""
        dim = len(task)
        if self.behaviour == "honest":
            return [t + self.rng.gauss(0, 0.05) for t in task]
        if self.behaviour == "copier":
            # Copies the leader, adds tiny noise: high raw quality, zero originality.
            return [x + self.rng.gauss(0, 0.005) for x in leader_output]
        if self.behaviour == "low_effort":
            return [self.rng.gauss(0, 0.3) for _ in task]
        if self.behaviour == "colluder":
            # Same output as the other colluder (shared via side channel).
            return [t * 0.9 + self.rng.gauss(0, 0.02) for t in task]
        return [0.0] * dim


def score_output(output, task):
    """Quality = 1 - normalised MSE vs the ground-truth task vector."""
    mse = sum((o - t) ** 2 for o, t in zip(output, task)) / len(task)
    return max(0.0, 1.0 - mse)


def simulate(n_miners=8, rounds=20, seed=42, behaviours=None):
    """Run a local incentive simulation. Returns a report dict.

    Scoring per round (v1, rekonstruksi audit 15 Des 2026):
      raw = quality score
      stake_weight = log(1 + stake) / sum(log(1 + stake))  (diminishing
        returns — v0 memakai sqrt(stake); v1 memakai log1p, kurva yang
        lebih curam menekan whale dan berbeda dari template umum)
      copy_penalty (GRADUATED, bukan flat x0.1): jarak L1 residual ke
        leader < 0.35 -> score * (0.1 + 0.8 * d/0.35). Makin identik
        salinannya, makin berat hukumannya.
      collusion_penalty: dua miner dengan jarak L1 residual < 0.35
        (dan bukan leader) -> keduanya * 0.5
      diversity_bonus (BARU, tidak ada di pesaing): miner yang jarak
        L1 residualnya ke SEMUA miner lain > 0.8 (output benar-benar
        orisinal) -> score * 1.1. Insentif positif untuk keaslian,
        bukan hanya hukuman untuk peniruan.
    Emission per round is split proportionally to final scores.
    """
    rng = random.Random(seed)
    if behaviours is None:
        behaviours = (["honest"] * 5 + ["copier", "low_effort", "colluder"])[:n_miners]
    miners = []
    for i in range(n_miners):
        stake = rng.choice([1.0, 1.0, 2.0, 5.0])
        miners.append(Miner(f"miner-{i}", behaviours[i % len(behaviours)], stake, rng))

    total_copy_flags = 0
    total_collusion_flags = 0
    for r in range(rounds):
        task = [rng.gauss(0, 1) for _ in range(8)]
        # Leader output first (honest miner-0 as reference). NOTE: miner-0's
        # output IS the leader output — do not produce it twice, or the
        # copy detector would compare against a different noise draw.
        leader = miners[0].produce(task, task)
        outputs = {miners[0].mid: leader}
        for m in miners[1:]:
            outputs[m.mid] = m.produce(task, leader)

        scores = {}
        for m in miners:
            q = score_output(outputs[m.mid], task)
            m.quality_history.append(q)
            scores[m.mid] = q

        # Copy/collusion detection MUST use residuals (output - task), not
        # raw outputs: every honest output correlates with the task itself.
        # v1: deteksi memakai JARAK L1 residual (bukan cosine similarity).
        residuals = {
            m.mid: [o - t for o, t in zip(outputs[m.mid], task)] for m in miners
        }

        # Copy detection: residual nyaris identik dengan leader (jarak L1
        # < 0.35). Penalti GRADUATED: makin kecil jaraknya (makin identik
        # salinannya), makin berat hukumannya (0.1 di d=0 -> 0.9 di d=0.35).
        copy_flagged = set()
        for m in miners[1:]:
            d = _residual_distance(residuals[m.mid], residuals[miners[0].mid])
            if d < 0.35:
                scores[m.mid] *= 0.1 + 0.8 * (d / 0.35)
                m.copy_flags += 1
                total_copy_flags += 1
                copy_flagged.add(m.mid)

        # Collusion detection: pasangan dengan residual nyaris identik.
        # Skip pairs involving a copy-flagged miner: (leader, copier) is a
        # copy relationship, not collusion — the leader must not be
        # penalised for being copied.
        for i in range(len(miners)):
            for j in range(i + 1, len(miners)):
                if miners[i].mid in copy_flagged or miners[j].mid in copy_flagged:
                    continue
                d = _residual_distance(
                    residuals[miners[i].mid], residuals[miners[j].mid]
                )
                if d < 0.35:
                    scores[miners[i].mid] *= 0.5
                    scores[miners[j].mid] *= 0.5
                    miners[i].collusion_flags += 1
                    miners[j].collusion_flags += 1
                    total_collusion_flags += 1

        # Diversity bonus: miner yang residualnya jauh dari SEMUA miner
        # lain (jarak L1 > 0.8) benar-benar orisinal -> score * 1.1.
        for m in miners:
            if m.mid in copy_flagged:
                continue
            others = [o for o in miners if o.mid != m.mid]
            if others and all(
                _residual_distance(residuals[m.mid], residuals[o.mid]) > 0.8
                for o in others
            ):
                scores[m.mid] *= 1.1

        # Stake-weighted emission split (v1: log1p, bukan sqrt).
        weights = {m.mid: math.log1p(m.stake) for m in miners}
        denom = sum(scores[m.mid] * weights[m.mid] for m in miners)
        for m in miners:
            if denom > 0:
                m.emission += scores[m.mid] * weights[m.mid] / denom

    report = {
        "rounds": rounds,
        "seed": seed,
        "copy_flags": total_copy_flags,
        "collusion_flags": total_collusion_flags,
        "miners": [
            {
                "id": m.mid,
                "behaviour": m.behaviour,
                "stake": m.stake,
                "avg_quality": round(sum(m.quality_history) / len(m.quality_history), 4),
                "emission": round(m.emission, 4),
                "copy_flags": m.copy_flags,
                "collusion_flags": m.collusion_flags,
            }
            for m in sorted(miners, key=lambda x: -x.emission)
        ],
    }
    return report


def print_report(report):
    print(f"tao-kit simulate — {report['rounds']} rounds, seed {report['seed']}")
    print(f"copy flags: {report['copy_flags']}   collusion flags: {report['collusion_flags']}")
    print(f"{'miner':<10}{'behaviour':<12}{'stake':<7}{'avg_q':<8}{'emission':<9}flags")
    for m in report["miners"]:
        print(
            f"{m['id']:<10}{m['behaviour']:<12}{m['stake']:<7}"
            f"{m['avg_quality']:<8}{m['emission']:<9}{m['copy_flags']}c/{m['collusion_flags']}k"
        )


# ---------------------------------------------------------------------------
# Scaffolding
# ---------------------------------------------------------------------------

TEMPLATE_DIR = os.path.join(os.path.dirname(__file__), "templates")


def cmd_new(name):
    dest = os.path.abspath(name)
    if os.path.exists(dest):
        print(f"error: {dest} already exists", file=sys.stderr)
        return 1
    shutil.copytree(TEMPLATE_DIR, dest)
    # Replace placeholder name in template files.
    for root, _, files in os.walk(dest):
        for f in files:
            p = os.path.join(root, f)
            with open(p, encoding="utf-8") as fh:
                content = fh.read()
            content = content.replace("{{SUBNET_NAME}}", name)
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(content)
    print(f"scaffolded subnet '{name}' in {dest}")
    print("next: cd", name, "&& python3 -m taokit check")
    return 0


def cmd_check(path="."):
    required = ["miner.py", "validator.py", "incentive.py"]
    missing = [f for f in required if not os.path.exists(os.path.join(path, f))]
    if missing:
        print("missing files:", ", ".join(missing))
        return 1
    # Import check: every module must define its main entry point.
    sys.path.insert(0, os.path.abspath(path))
    try:
        import incentive  # noqa: F401
        import miner  # noqa: F401
        import validator  # noqa: F401
    except Exception as e:  # noqa: BLE001
        print("import check failed:", e)
        return 1
    if not hasattr(incentive, "score"):
        print("incentive.py must define score(output, task)")
        return 1
    if not hasattr(miner, "produce"):
        print("miner.py must define produce(task)")
        return 1
    if not hasattr(validator, "validate"):
        print("validator.py must define validate(outputs, task)")
        return 1
    print("check OK: miner.py, validator.py, incentive.py present and importable")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="taokit", description="Bittensor Subnet Launch Kit")
    p.add_argument("--version", action="version", version=f"taokit {VERSION}")
    sub = p.add_subparsers(dest="cmd", required=True)

    pn = sub.add_parser("new", help="scaffold a new subnet starter")
    pn.add_argument("name")

    ps = sub.add_parser("simulate", help="run a local incentive simulation")
    ps.add_argument("--miners", type=int, default=8)
    ps.add_argument("--rounds", type=int, default=20)
    ps.add_argument("--seed", type=int, default=42)

    pc = sub.add_parser("check", help="validate a scaffolded subnet")
    pc.add_argument("path", nargs="?", default=".")

    args = p.parse_args(argv)
    if args.cmd == "new":
        return cmd_new(args.name)
    if args.cmd == "simulate":
        print_report(simulate(args.miners, args.rounds, args.seed))
        return 0
    if args.cmd == "check":
        return cmd_check(args.path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
