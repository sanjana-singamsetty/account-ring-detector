# account-ring-detector: rings that single-account models miss

Builds a time-aware graph of accounts linked by shared devices, cards and IPs, turns each account's
neighbourhood (as it looked when the account was scored, one day after sign-up) into features, and compares a
LightGBM on those features against a per-account LightGBM. Includes a leakage test and a daily review queue.
CPU only, about 2 minutes.

**Data is synthetic** (`src/rings/synth.py`, seeded): 23,405 sign-ups over 60 days with
160 planted rings of varying size, density and noise; families legitimately share IPs and
sometimes devices or cards.

## Results (test = last 10 days, review queue 40 accounts/day, from `reports/REPORT.md`)

| Model | test PR-AUC | precision at queue | ring recall (≥ 70% of members queued) |
|---|---|---|---|
| Per-account LightGBM | 0.434 | 0.310 | 0.000 |
| **+ time-aware graph features** | **0.984** | **0.625** | 0.667 |

- Targets: PR-AUC above baseline **pass**; precision at queue ≥ 0.50 **pass**; ring recall ≥ 0.80 **fail** (0.667 over 18 test rings).
- Leakage test: letting future links into the features inflates test PR-AUC by 1.2 points (0.995 vs 0.984); a unit test guards against it.
- Honest caveat: the graph model's near-perfect PR-AUC shows the synthetic rings are easier to spot than real ones.
  No GNN yet (PyTorch Geometric is in the TODO); the graph signal here is hand-built neighbourhood features.

## Install and run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.lock.txt
.venv/bin/pip install -e . --no-deps
.venv/bin/python -m pytest -q    # no-future-edge test
.venv/bin/rings all              # generate -> features -> models -> leakage test -> report
```

Demo: `cd space && python3 -m http.server` (evidence-board summary and one day's review queue; static Hugging Face Space).

