"""Application service layer.

Framework-agnostic orchestration that the Streamlit dashboard (and notebooks,
tests) call. Keeping this logic out of the UI means it can be cached, reused,
and tested headlessly. Everything here returns plain dataclasses / numpy arrays.

Pipeline per asset: load → train (leakage-aware) → forecast → risk → explain,
plus a multi-asset portfolio risk aggregation and a walk-forward backtest.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
@dataclass
class AssetData:
    ticker: str
    X: np.ndarray              # (T, F) unscaled features
    target: np.ndarray         # (T,) next-step return
    returns: np.ndarray        # (T,) realised current-step return
    feature_names: List[str]
    dates: object              # DatetimeIndex or RangeIndex


def load_asset(ticker: str, start: str = "2012-01-01", end: Optional[str] = None,
               synthetic: bool = False, n: int = 2500, seed: int = 0) -> AssetData:
    if synthetic:
        import pandas as pd
        from .data.synthetic import make_synthetic_asset
        X, target, returns, names = make_synthetic_asset(n=n, seed=seed)
        dates = pd.bdate_range(end="2025-01-01", periods=len(X))
        return AssetData(ticker, X, target, returns, names, dates)
    from .data.loader import download_prices, prepare_asset_dated
    prices = download_prices(ticker, start=start, end=end)[ticker]
    X, target, returns, names, dates = prepare_asset_dated(prices)
    return AssetData(ticker, X, target, returns, names, dates)


# --------------------------------------------------------------------------- #
# Forecasting
# --------------------------------------------------------------------------- #
@dataclass
class Forecaster:
    model: object
    scaler: object
    Xs: np.ndarray             # scaled features (full series)
    feature_names: List[str]
    seq_len: int
    distribution: str
    device: str
    val_start: int             # index where validation began (train/val split)
    history: Dict[str, list] = field(default_factory=dict)
    model_config: Dict = field(default_factory=dict)  # TransformerConfig (for rebuild)


def train_forecaster(data: AssetData, seq_len: int = 48, distribution: str = "student_t",
                     use_garch: bool = True, epochs: int = 40, device: str = "auto",
                     val_frac: float = 0.15, d_model: int = 64, num_layers: int = 2,
                     seed: int = 42) -> Forecaster:
    """Train the Transformer forecaster (leakage-aware split + optional GARCH feature)."""
    from .data.dataset import make_segment_dataset
    from .data.scaler import FeatureScaler
    from .models.transformer import ProbabilisticTransformer, TransformerConfig
    from .training.trainer import TrainConfig, resolve_device, train_model
    from .utils.seed import set_seed

    set_seed(seed)
    n = len(data.X)
    i_val = int(n * (1 - val_frac))

    X = data.X
    names = list(data.feature_names)
    if use_garch and data.returns is not None:
        from .volatility.garch import filtered_volatility
        gv = filtered_volatility(data.returns, train_end=i_val)
        X = np.column_stack([data.X, gv]).astype(np.float32)
        names = names + ["garch_vol"]

    scaler = FeatureScaler().fit(X[:i_val])
    Xs = scaler.transform(X)

    train_ds = make_segment_dataset(Xs, data.target, seq_len, 1, 0, i_val)
    val_ds = make_segment_dataset(Xs, data.target, seq_len, 1, i_val, n)

    import dataclasses
    cfg = TransformerConfig(
        n_features=Xs.shape[1], seq_len=seq_len, horizon=1, distribution=distribution,
        d_model=d_model, nhead=4, num_layers=num_layers, dim_feedforward=2 * d_model,
    )
    model = ProbabilisticTransformer(cfg)
    model, history = train_model(model, train_ds, val_ds,
                                 TrainConfig(epochs=epochs, device=device, patience=8, verbose=False))
    return Forecaster(model, scaler, Xs, names, seq_len, distribution,
                      str(resolve_device(device)), i_val, history, dataclasses.asdict(cfg))


def save_forecaster(fc: Forecaster, path: str) -> None:
    """Persist a trained forecaster (model weights + scaler + features) to disk."""
    import os
    import torch
    payload = {
        "model_state": fc.model.state_dict(),
        "model_config": fc.model_config,
        "scaler_mean": fc.scaler.mean_, "scaler_std": fc.scaler.std_,
        "Xs": fc.Xs, "feature_names": fc.feature_names, "seq_len": fc.seq_len,
        "distribution": fc.distribution, "val_start": fc.val_start, "history": fc.history,
    }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(payload, path)


def load_forecaster(path: str, device: str = "auto") -> Forecaster:
    """Rebuild a forecaster saved by :func:`save_forecaster`."""
    import torch
    from .data.scaler import FeatureScaler
    from .models.transformer import ProbabilisticTransformer, TransformerConfig
    from .training.trainer import resolve_device

    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = ProbabilisticTransformer(TransformerConfig(**payload["model_config"]))
    model.load_state_dict(payload["model_state"])
    dev = str(resolve_device(device))
    model.to(dev)
    scaler = FeatureScaler()
    scaler.mean_, scaler.std_ = payload["scaler_mean"], payload["scaler_std"]
    return Forecaster(model, scaler, payload["Xs"], payload["feature_names"], payload["seq_len"],
                      payload["distribution"], dev, payload["val_start"], payload["history"],
                      payload["model_config"])


def forecast_series(fc: Forecaster, data: AssetData) -> Dict[str, object]:
    """Predict the predictive distribution for every window in the series."""
    from .data.dataset import WindowedReturnsDataset
    from .training.predict import collect_predictions
    ds = WindowedReturnsDataset(fc.Xs, data.target, fc.seq_len, 1)
    pred = collect_predictions(fc.model, ds, fc.device)
    # dates aligned to the predicted target (one per window)
    pred["dates"] = data.dates[fc.seq_len:fc.seq_len + len(pred["target"])]
    pred["val_start_pos"] = max(0, fc.val_start - fc.seq_len)  # index into pred arrays
    return pred


# --------------------------------------------------------------------------- #
# Risk (single asset, latest forecast)
# --------------------------------------------------------------------------- #
def risk_summary(distribution: str, params_row: Dict[str, float], alpha: float,
                 std_residuals: Optional[np.ndarray] = None) -> Dict[str, Dict[str, float]]:
    """VaR & CVaR for one forecast, by several methods (positive losses)."""
    from .risk import metrics as m
    out: Dict[str, Dict[str, float]] = {}
    if distribution == "student_t":
        loc, scale, df = params_row["loc"], params_row["scale"], params_row["df"]
        out["parametric_student_t"] = {"var": float(m.student_t_var(loc, scale, df, alpha)),
                                       "cvar": float(m.student_t_cvar(loc, scale, df, alpha))}
        std = scale * np.sqrt(df / (df - 2))
    else:
        loc, scale = params_row["loc"], params_row["scale"]
        std = scale
    out["parametric_gaussian"] = {"var": float(m.gaussian_var(loc, std, alpha)),
                                  "cvar": float(m.gaussian_cvar(loc, std, alpha))}
    if std_residuals is not None and len(std_residuals) > 10:
        var, cvar = m.filtered_historical_var_cvar(std_residuals, mean=loc, sigma=std, alpha=alpha)
        out["filtered_historical"] = {"var": float(var), "cvar": float(cvar)}
    return out


def standardized_residuals(pred: Dict[str, object]) -> np.ndarray:
    """Historical standardized residuals z=(y-mean)/std, for FHS."""
    y = pred["target"][:, 0]
    mean = pred["mean"][:, 0]
    std = pred["std"][:, 0]
    return (y - mean) / np.clip(std, 1e-8, None)


# --------------------------------------------------------------------------- #
# Explainability (latest window)
# --------------------------------------------------------------------------- #
def explain_latest(fc: Forecaster, data: AssetData, target: str = "std") -> Dict[str, object]:
    """Attention rollout + Integrated Gradients for the most recent window."""
    import torch
    from .explain.attention import last_step_importance
    from .explain.integrated_gradients import feature_importance, integrated_gradients

    fc.model.eval()
    x = torch.tensor(fc.Xs[-fc.seq_len:], dtype=torch.float32)
    with torch.no_grad():
        out = fc.model(x.unsqueeze(0).to(fc.device), return_attention=True)
        attn_imp = last_step_importance(out["attention"]).squeeze(0).detach().cpu().numpy()
    attr = integrated_gradients(fc.model, x, target=target, steps=64)  # manages its own grad
    feat_imp = feature_importance(attr).cpu().numpy()
    return {
        "timestep_importance": attn_imp,                       # (seq_len,)
        "feature_importance": feat_imp,                        # (n_features,)
        "feature_names": fc.feature_names,
        "ig_target": target,
    }


# --------------------------------------------------------------------------- #
# Portfolio risk (multi-asset)
# --------------------------------------------------------------------------- #
def portfolio_risk(weights: np.ndarray, means: np.ndarray, vols: np.ndarray,
                   returns_matrix: np.ndarray, alpha: float = 0.05,
                   df: float = 6.0, n_sims: int = 100_000) -> Dict[str, object]:
    """Aggregate per-asset forecasts into portfolio VaR/CVaR.

    Uses a Ledoit-Wolf shrinkage correlation and compares Gaussian vs
    multivariate-t (tail-dependent) Monte-Carlo aggregation.
    """
    from .risk import portfolio as pf
    cov, shrink = pf.ledoit_wolf_covariance(returns_matrix)
    corr = pf.correlation_from_covariance(cov)
    gauss = pf.monte_carlo_portfolio_risk(weights, means, vols, corr, alpha, "gaussian", n_sims=n_sims)
    tdep = pf.monte_carlo_portfolio_risk(weights, means, vols, corr, alpha, "t", df=df, n_sims=n_sims)
    return {"correlation": corr, "shrinkage": shrink, "gaussian": gauss, "student_t": tdep}


# --------------------------------------------------------------------------- #
# Backtest
# --------------------------------------------------------------------------- #
def backtest_asset(data: AssetData, seq_len: int = 48, distribution: str = "student_t",
                   use_garch: bool = True, alpha: float = 0.05, epochs: int = 25,
                   device: str = "auto", train_size: int = 750, val_size: int = 125,
                   test_size: int = 125) -> Dict[str, object]:
    """Run the leakage-free walk-forward backtest and return the result dict."""
    from .models.transformer import ProbabilisticTransformer, TransformerConfig
    from .training.runner import WalkForwardConfig, run_walk_forward
    from .training.trainer import TrainConfig

    def factory(nf: int):
        return ProbabilisticTransformer(TransformerConfig(
            n_features=nf, seq_len=seq_len, horizon=1, distribution=distribution,
            d_model=64, nhead=4, num_layers=2, dim_feedforward=128))

    wf = WalkForwardConfig(train_size=train_size, val_size=val_size, test_size=test_size,
                           seq_len=seq_len, horizon=1, alpha=alpha, use_garch_feature=use_garch)
    return run_walk_forward(factory, data.X, data.target, wf,
                            TrainConfig(epochs=epochs, device=device, patience=6, verbose=False),
                            returns_for_garch=data.returns, verbose=False)
