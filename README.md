# tao-kit — Bittensor Subnet Launch Kit

A developer tool for the **2026 Bittensor Global Hackathon, Track 2: Developer Tools & Infrastructure**.

`tao-kit` cuts subnet launch boilerplate to one command and ships a **local
miner/validator simulation harness** so builders can stress-test their
incentive mechanism *before* touching testnet — no TAO, no GPU, no live
network needed.

## What it does

1. **`taokit new <name>`** — scaffolds a complete subnet starter:
   `miner.py`, `validator.py`, `incentive.py`, `README.md`, `tests/`.
2. **`taokit simulate`** — runs a local simulation of miners + validator
   scoring over N rounds and reports:
   - emission distribution (who earned what, and why)
   - **weight-copy detection (v1, L1 residual distance)** — miners whose
     residuals are near-identical to a top miner's (normalised L1
     distance < 0.35) get a *graduated* penalty, not a flat cut
   - **collusion detection** (miners whose residuals move in lockstep)
   - **diversity bonus** — miners whose outputs are far from everyone
     else's earn +10%: originality is rewarded, not just punished
   - **Sybil resistance** (log(1+stake) weights: many low-stake
     identities cannot out-earn one honest high-quality miner)
3. **`taokit check`** — validates a scaffolded subnet (imports, required
   functions, incentive sanity) without a network.

## Install

```bash
pip install -e .
# or just: python3 -m taokit --help   (stdlib only, no dependencies)
```

## Usage

```bash
taokit new my-subnet
cd my-subnet
taokit simulate --miners 8 --rounds 20 --seed 42
taokit check
```

## Why this is different

Most subnet tooling assumes you already have a live subnet. `tao-kit`
targets the step *before* that: design the incentive mechanism, prove it
resists gaming locally, then deploy. The simulation is deterministic
(`--seed`) so results are reproducible and reviewable.

Deliberately NOT a live-monitoring dashboard: the hackathon already has
several (SubnetScope ×2, Yuma Watch, Subnet Pulse, Subnet Health &
Anomaly Monitor — all read-only monitors of live Finney data). `tao-kit`
does the opposite job: scaffold + simulate *before* testnet, with an
incentive mechanism whose copy detection uses normalised L1 residual
distance (not the cosine-similarity weight-copy signal the monitors
use), graduated penalties, a diversity bonus for original outputs,
and log(1+stake) Sybil weights.

## Hackathon

- Event: 2026 Bittensor Global Hackathon (HackQuest, Federation)
- Track: 2 — Developer Tools & Infrastructure ($3,000 pool)
- Status: new project, built during the hackathon (Dec 2026)
- Submission: GitHub repo + working prototype + demo video (to be added)

## License

MIT
