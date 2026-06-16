# Portfolio Risk & Forecasting

![Python](https://img.shields.io/badge/python-3.11-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-FF4B4B?logo=streamlit&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A research-grade tool for **per-asset return forecasting** and **portfolio-level risk analysis**. The forecasting core is a probabilistic Transformer that predicts a full **conditional distribution** over future returns — by default a **Student-t** (fat-tailed), parameterised per observation. The payoff is not directional alpha but well-calibrated, **backtested** tail-risk metrics (VaR/CVaR).

---

## Features

- **Probabilistic forecasting** — Student-t (fat-tailed) and Gaussian distribution heads; outputs a full predictive density, not a point estimate
- **Transformer + LSTM** — shared distribution-head interface; swap architectures in one config line
- **GARCH hybrid** — leakage-free conditional volatility feature fed into the model
- **Walk-forward backtesting** — Kupiec POF and Christoffersen conditional-coverage tests; PIT calibration histogram; fold-by-fold breakdown
- **Portfolio risk engine** — Ledoit-Wolf shrinkage covariance, Gaussian MC and **t-copula** Monte Carlo (captures tail dependence), filtered historical simulation
- **Explainability** — attention rollout (when the model looks) + Integrated Gradients (which features drove the forecast), completeness-verified
- **Interactive Streamlit dashboard** — 5 tabs: Forecast · Risk · Explainability · Portfolio · Backtest; model checkpoints cached across sessions

---

## Calibration results

| Metric | Value |
|--------|-------|
| Out-of-sample VaR@5% hit-rate (5-ticker sweep: AAPL/MSFT/SPY/NVDA/JPM) | **5.84%** (target: 5%) |
| Mean calibration error | **~0.027** |
| Kupiec POF p-value | passes at α = 0.05 |

**Design note:** the mean head defaults to `loc_mode="constant"` — daily return *direction* is noise, and predicting it freely inflates scale and wrecks VaR calibration. With a constant mean, predicted vol matches realized (~0.9×) and exceedance rates land near the nominal tail probability.

---

## Dashboard

```
streamlit run app/dashboard.py
```

| Tab | What you see |
|-----|-------------|
| **Forecast** | Predictive mean ± 1σ band vs realized returns; conditional vol vs realized 21d rolling vol; training NLL curve |
| **Risk** | Parametric (Student-t / Gaussian) and FHS VaR/CVaR; predictive density with shaded tail; per-step VaR exceedance overlay |
| **Explainability** | Attention-rollout importance by lookback lag; Integrated Gradients feature attribution (mean or vol target) |
| **Portfolio** | Multi-asset Gaussian vs t-copula VaR/CVaR; Ledoit-Wolf shrinkage correlation heatmap; simulated return distributions |
| **Backtest** | Walk-forward fold results: NLL, CRPS, calibration error, Kupiec p, hit-rate; PIT histogram; reliability curve |

---

## Architecture

```
src/portfolio_risk/
├── data/           price loading (yfinance), feature engineering, windowed Dataset, GARCH scaler
├── models/         Transformer (probabilistic), LSTM baseline, Student-t & Gaussian heads, shared layers
├── training/       NLL/CRPS losses, GPU+AMP trainer, walk-forward runner, prediction engine
├── volatility/     GARCH conditional volatility (causal, leakage-free)
├── risk/           VaR/CVaR (analytic + FHS), portfolio aggregation (Ledoit-Wolf, MC, t-copula)
├── evaluation/     scoring (NLL, CRPS), PIT calibration, Kupiec/Christoffersen backtests
├── explain/        attention rollout, Integrated Gradients
└── service.py      headless orchestration layer (thin wrapper over modules; used by dashboard)
app/                Streamlit dashboard (presentation only — no business logic)
scripts/            CLI entry points: train, backtest, sweep
config/             default.yaml (all hyperparameters)
tests/              24 unit/smoke tests
```

---

## Setup (Windows, Python 3.11)

> Use **Python 3.11**, not 3.14 — PyTorch and arch/statsmodels wheels lag the newest CPython release.

```powershell
# From the repo root
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip

# Install PyTorch — CUDA build for RTX 4090 (recommended):
pip install torch --index-url https://download.pytorch.org/whl/cu124
# CPU-only alternative:
# pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install -e .   # installs the package + remaining deps
```

Verify GPU:

```powershell
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

---

## Quick start

```powershell
# Run all tests (24 tests, ~5 s)
pytest -q

# Interactive dashboard (trains on first launch, caches checkpoint)
streamlit run app/dashboard.py

# Train on a single asset
python scripts/train.py --ticker AAPL

# Leakage-free walk-forward backtest
python scripts/backtest.py --ticker AAPL

# Multi-horizon backtest (5-day horizon)
python scripts/backtest.py --ticker AAPL --horizon 5

# Calibration sweep across a basket
python scripts/sweep.py --tickers AAPL,MSFT,SPY,NVDA,JPM
```

The dashboard saves trained models to `checkpoints/` (keyed by config hash) and reloads them across sessions. Use the sidebar **Retrain** button to force a rebuild.

---

## Configuration

All hyperparameters live in [config/default.yaml](config/default.yaml). Key options:

| Parameter | Default | Notes |
|-----------|---------|-------|
| `model.distribution` | `student_t` | `student_t` (fat tails) or `gaussian` |
| `model.loc_mode` | `constant` | `constant` best for VaR calibration; `free` if you need a mean forecast |
| `model.type` | `transformer` | `transformer` or `lstm` |
| `train.device` | `auto` | auto-selects CUDA if available |
| `train.amp` | `true` | mixed precision (CUDA only) |
| `risk.alpha` | `0.05` | tail probability for VaR/CVaR |
| `walk_forward.expanding` | `true` | expanding vs rolling window |

---

## Module status

| Area | Module | Status |
|------|--------|--------|
| Distribution heads (Student-t / Gaussian) | `portfolio_risk.models.heads` | ✅ |
| Probabilistic Transformer | `portfolio_risk.models.transformer` | ✅ |
| LSTM forecaster | `portfolio_risk.models.lstm` | ✅ |
| Sliding-window dataset | `portfolio_risk.data.dataset` | ✅ |
| Price loading + features | `portfolio_risk.data.loader` | ✅ |
| Training loop (GPU, AMP, early stopping) | `portfolio_risk.training.trainer` | ✅ |
| Walk-forward runner (leakage-free) | `portfolio_risk.training.runner` | ✅ |
| VaR / CVaR (Gaussian, Student-t, FHS) | `portfolio_risk.risk.metrics` | ✅ verified vs MC |
| Portfolio engine (Ledoit-Wolf, MC, t-copula) | `portfolio_risk.risk.portfolio` | ✅ verified vs MC |
| Explainability (attention rollout + IG) | `portfolio_risk.explain.*` | ✅ IG completeness-verified |
| GARCH conditional vol | `portfolio_risk.volatility.garch` | ✅ causal, leakage-free |
| Evaluation / calibration / backtests | `portfolio_risk.evaluation.*` | ✅ validated |
| Service orchestration layer | `portfolio_risk.service` | ✅ headless-tested |
| Streamlit dashboard (5 tabs, Plotly) | `app/dashboard.py` | ✅ boots clean (AppTest) |

---

## License

MIT
