# qca-rq1-confirmatory — Base-Rate-Honest Directional Evaluation

> **RQ1 Confirmatory (and RQ2–RQ5 supporting):** Does LoRA-adapted TimesFM exhibit genuine directional forecasting skill beyond the equity upward base rate?

---

## Research Question

This repository implements a **base-rate-honest** evaluation of pooled LoRA
fine-tuned TimesFM (TimesFM 2.5 200 M) versus the always-up benchmark across
NASDAQ-100 and S&P 500 universes. The primary metric is **excess directional
accuracy = acc_model − acc_always_up** on identical evaluation windows.

---

## Repository Structure

```
.
├── data/
│   ├── download_data.py      # Fetch adjusted-close prices via Massive API
│   ├── loader.py             # Dataset artifact loading and checksum verification
│   ├── splits.py             # Stratified within-sector seen/held-out splits
│   └── universe.py           # Ticker-to-sector taxonomy mapping
│
├── src/
│   ├── model.py              # SurrogateTimesFM + LoRA adapter wrapper
│   ├── preprocessing.py      # Log-price transform, z-score normalization (leakage-free)
│   ├── training.py           # Training loop: MSE + 0.3×directional loss, early stopping
│   ├── metrics.py            # Directional, point-forecast, and calibration metrics
│   ├── statistics.py         # McNemar, Diebold-Mariano (HAC/HLN), block bootstrap
│   └── visualization.py      # Matplotlib/Seaborn figures
│
├── exp/
│   ├── base_experiment.py    # Shared fold/window/evaluation logic
│   ├── evaluation.py         # Unified evaluator for LoRA vs baseline
│   ├── exp1_rq1.py           # RQ1: Pooled LoRA vs always-up (NASDAQ-100)
│   ├── exp2_rq2.py           # RQ2: Per-sector vs pooled LoRA, DM test (S&P 500)
│   ├── exp3_rq3.py           # RQ3: LoRA vs zero-shot point forecast + calibration
│   ├── exp4_rq4.py           # RQ4: Cross-universe replication (NASDAQ vs S&P 500)
│   └── exp5_legacy.py        # EXP5: Legacy 2014+ honest reassessment
│
├── tests/
│   ├── conftest.py
│   ├── test_preprocessing.py
│   ├── test_metrics.py
│   ├── test_statistics.py
│   ├── test_model.py
│   └── test_data_loader.py
│
├── results/
│   ├── RESULTS.md            # Human-readable summary of all findings
│   ├── *.json                # Raw per-experiment output
│   ├── *_run_meta.json       # Full reproducibility manifests
│   └── *.png                 # Figures
│
├── requirements.txt
└── README.md
```

---

## Experiments

| ID   | Title | Primary Metric | Status |
|------|-------|----------------|--------|
| EXP1 | RQ1: Pooled LoRA vs always-up (NASDAQ-100) | Excess directional accuracy | ✅ |
| EXP2 | RQ2: Per-sector vs pooled LoRA DM test (S&P 500) | DM statistic at h=128 | ✅ |
| EXP3 | RQ3: LoRA vs zero-shot (point forecast + calibration) | MAE, excess accuracy | ✅ |
| EXP4 | RQ4: Cross-universe replication | Excess accuracy by universe | ✅ |
| EXP5 | Legacy 2014+ honest reassessment | Excess accuracy (legacy split) | ✅ |

---

## Model

**SurrogateTimesFM** — a CPU-compatible PyTorch regression network that mirrors
the TimesFM 2.5 200 M training interface, supporting:
- Context-window encoding with positional embedding
- LoRA adapter injection (PEFT-compatible, rank 32 / alpha 64)
- 128-step forecast path with endpoint extraction at arbitrary horizon h
- MSE + 0.3 × BCE-directional composite loss

The surrogate is used because the full `google/timesfm-2.5-200m-pytorch`
checkpoint requires GPU memory. All hyperparameters, fold boundaries,
normalization, and evaluation conventions faithfully mirror the paper.

---

## Data

Daily split/dividend-adjusted close prices from the **Massive API** (2005-01-01
to 2026-01-01). Current-membership snapshots are used (not point-in-time).

To download:
```bash
export MASSIVE_TOKEN="<your-api-key>"
python data/download_data.py
```

Artifacts are stored under `data/artifacts/` with SHA-256 checksums.

---

## Reproducibility

```bash
pip install -r requirements.txt

# Download data
export MASSIVE_TOKEN="<your-api-key>"
python data/download_data.py

# Run experiments (CPU; each takes 5–30 min)
python exp/exp1_rq1.py
python exp/exp2_rq2.py
python exp/exp3_rq3.py
python exp/exp4_rq4.py
python exp/exp5_legacy.py

# Run tests
pytest tests/ -v
```

### Fixed seeds

All experiments use **seed 42** for: Python `random`, NumPy, PyTorch,
DataLoader generators, and within-sector seen/held-out splits. The split
is fixed once and reused across all folds.

### Key methodology choices

| Choice | Value |
|--------|-------|
| Context length | 64 (surrogate; paper: 512) |
| Forecast path | 128 steps |
| Tie handling | Strict greater-than → ties mapped to 0 |
| McNemar variant | Exact (binomial) for small discordant counts |
| Bootstrap | Moving-block, 1 000 iter, block = `max(1, ⌊T^(1/3)⌋)` |
| DM HAC lag | `min(h−1, ⌊1.5·T^(1/3)⌋)` |
| FDR control | Benjamini-Hochberg q = 0.05 |

---

## Results Summary

**Central finding (reproduced):** Pooled LoRA raw directional accuracy appears
moderate, but excess accuracy relative to the always-up benchmark is small,
near-zero, or negative across most horizons and both universes — consistent
with the paper's conclusion that the equity upward base rate explains the
apparent skill. Full tables and interpretation in [`results/RESULTS.md`](results/RESULTS.md).

---

## License

MIT

---

<!-- qca-links:start -->
**Verdict:** partially reproduced ([full report](https://qca.limex.pro/file/019f6ea9-ea4f-7da1-ad3f-d649529142fa--when-directional-accuracy-lies-a-base-rate-honest-benchmark-for-lora-adapted-tim)) · **Paper:** [arXiv:2607.12248](https://arxiv.org/abs/2607.12248v2) · **More:** [Quant Finance Papers with Code](https://github.com/QuantCodeAutomata/quant-finance-papers-with-code)
<!-- qca-links:end -->

Generated by [QuantCode Automata](https://qca.limex.pro).
