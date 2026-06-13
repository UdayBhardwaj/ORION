# Portfolio Risk & Forecasting

A research tool for **per-asset return forecasting** and **portfolio-level risk
analysis**. The forecasting core is a probabilistic Transformer that predicts a
full **conditional distribution** over future returns — by default a
**Student-t** (fat-tailed), parameterised per observation. The payoff is not
directional alpha (daily return *direction* is near-unforecastable) but
well-calibrated, **backtested** tail-risk metrics (VaR/CVaR).

## Build roadmap

1. **Distributional core** — Student-t head, GPU/AMP trainer, analytic VaR/CVaR ✅
2. **Evaluation suite** — NLL/CRPS, calibration (PIT, coverage), VaR backtests (Kupiec, Christoffersen) ✅
3. **Leakage-free fold pipeline + GARCH hybrid** — per-fold scaling, GARCH vol as a feature, walk-forward runner ✅
4. **Risk + portfolio engine** — filtered historical simulation, Monte Carlo, Ledoit-Wolf covariance, t-copula ✅
5. **Explainability** — attention rollout + Integrated Gradients ✅
6. **Polished Streamlit dashboard** ✅

**Calibration note:** the mean head defaults to `loc_mode="constant"` — daily
return *direction* is noise, and predicting it freely inflates the scale and
wrecks VaR calibration. With a constant mean, on AAPL the predicted vol matches
realized (~0.9×) and VaR@5% exceedances land near 5% (vs ~0% with a free mean).

**Generalization** (5-ticker walk-forward sweep, AAPL/MSFT/SPY/NVDA/JPM): mean
out-of-sample VaR@5% hit-rate **5.84%**, calibration error **~0.027** — the
calibration holds across names (more epochs tighten the slight over-shoot on the
most volatile ones).

## Components

| Area | Module | Status |
|------|--------|--------|
| Distribution heads (Student-t / Gaussian) | `portfolio_risk.models.heads` | ✅ implemented |
| Probabilistic Transformer (distributional) | `portfolio_risk.models.transformer` | ✅ implemented |
| LSTM forecaster (same head interface) | `portfolio_risk.models.lstm` | ✅ implemented |
| Sliding-window dataset | `portfolio_risk.data.dataset` | ✅ implemented |
| Price loading + features | `portfolio_risk.data.loader` | ✅ implemented |
| Training loop (GPU, AMP, early stopping) | `portfolio_risk.training.trainer` | ✅ implemented |
| Walk-forward runner (leakage-free) | `portfolio_risk.training.runner` | ✅ implemented |
| VaR / CVaR (Gaussian, **Student-t**, FHS) | `portfolio_risk.risk.metrics` | ✅ verified vs Monte-Carlo |
| Portfolio engine (Ledoit-Wolf, MC, **t-copula**) | `portfolio_risk.risk.portfolio` | ✅ verified vs Monte-Carlo |
| Explainability (attention rollout + **Integrated Gradients**) | `portfolio_risk.explain.*` | ✅ IG verified (completeness) |
| GARCH conditional vol (feature + forecast) | `portfolio_risk.volatility.garch` | ✅ causal, leakage-free |
| Evaluation / calibration / backtests | `portfolio_risk.evaluation.*` | ✅ validated |
| Service orchestration layer | `portfolio_risk.service` | ✅ headless-tested |
| Streamlit dashboard (5 tabs, Plotly) | `app/dashboard.py` | ✅ boots clean (AppTest) |

## Setup (Windows, Python 3.11)

> Use **3.11**, not 3.14 — PyTorch / arch / statsmodels wheels lag the newest
> CPython release.

```powershell
# from E:\Stock
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
# Install PyTorch first. CUDA build for the RTX 4090 (recommended):
pip install torch --index-url https://download.pytorch.org/whl/cu124
# ...or CPU-only:  pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e .            # installs the package + remaining deps
```

Verify the GPU is visible: `python -c "import torch; print(torch.cuda.get_device_name(0))"`.

## Quick checks

```powershell
pytest -q                                          # 24 tests (~5s)
streamlit run app/dashboard.py                     # interactive dashboard (checkpoints models)
python scripts/train.py --ticker AAPL              # train on one asset
python scripts/backtest.py --ticker AAPL           # leakage-free walk-forward backtest
python scripts/backtest.py --ticker AAPL --horizon 5   # multi-horizon
python scripts/sweep.py --tickers AAPL,MSFT,SPY    # calibration sweep across a basket
```

The dashboard caches trained models to `checkpoints/` (keyed by config) and reloads
them across sessions; use the sidebar **Retrain** button to force a rebuild.

## Layout

```
src/portfolio_risk/
  data/        price loading, feature engineering, windowed Dataset
  models/      transformer (probabilistic), lstm baseline, shared layers
  training/    losses, trainer, walk-forward validation
  volatility/  GARCH volatility models
  risk/        VaR/CVaR metrics, covariance portfolio aggregation
  explain/     attention aggregation / rollout
  utils/       seeding, misc
app/           Streamlit dashboard
scripts/       CLI entry points
tests/         unit / smoke tests
```
