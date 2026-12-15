# {{SUBNET_NAME}}

Subnet starter scaffolded by `taokit new` (Bittensor Subnet Launch Kit).

## Files

- `miner.py` — produce(task) -> output vector
- `validator.py` — validate(outputs, task, stakes) -> emission shares
- `incentive.py` — score() + stake_weight(), the incentive mechanism

## Local test

```bash
python3 -m taokit check        # validate the scaffold
python3 -m taokit simulate --miners 8 --rounds 20 --seed 42
```

## Next steps

1. Replace `produce()` with your real commodity.
2. Tune thresholds in `validator.py` (copy similarity, penalties).
3. Deploy to Bittensor testnet and record the NetUID (Track 1 only).
