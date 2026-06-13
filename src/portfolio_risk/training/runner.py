"""Walk-forward backtest runner.

Ties the whole pipeline together, leakage-free, for one asset:

  for each chronological fold:
    1. (optional) append a GARCH conditional-vol feature, params fit on train
    2. fit the feature scaler on the train slice only
    3. build train/val/test windowed datasets (causal history, no boundary leak)
    4. train a fresh model (early-stopped on val)
    5. predict the test segment and keep the forecasts

Then concatenate every fold's *out-of-sample* test forecasts and score them once
with the evaluation suite (NLL, CRPS, calibration) and a VaR exceedance backtest.
This aggregate is the headline credibility number for the model.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np
import torch

from ..data.dataset import make_segment_dataset
from ..data.scaler import FeatureScaler
from ..evaluation import backtest, calibration, scoring
from ..risk import metrics as riskmetrics
from .predict import collect_predictions
from .trainer import TrainConfig, resolve_device, train_model
from .walk_forward import walk_forward_splits


@dataclass
class WalkForwardConfig:
    train_size: int
    val_size: int
    test_size: int
    seq_len: int = 64
    horizon: int = 1
    step: Optional[int] = None
    expanding: bool = True
    alpha: float = 0.05            # VaR/CVaR tail level
    use_garch_feature: bool = True


# A factory taking the (possibly augmented) feature count and returning a fresh model.
ModelFactory = Callable[[int], torch.nn.Module]


def evaluate_distribution_forecast(pred: Dict[str, object], alpha: float, horizon_index: int = 0) -> Dict[str, object]:
    """Score collected predictions: NLL, CRPS, RMSE, calibration, VaR backtest."""
    dist = pred["distribution"]
    h = horizon_index
    y = pred["target"][:, h]
    mean = pred["mean"][:, h]
    p = {k: v[:, h] for k, v in pred["params"].items()}

    if dist == "student_t":
        nll = scoring.nll_student_t(p["loc"], p["scale"], p["df"], y)
        crps = scoring.crps_student_t(p["loc"], p["scale"], p["df"], y)
        pit = calibration.pit_student_t(p["loc"], p["scale"], p["df"], y)
        var = riskmetrics.student_t_var(p["loc"], p["scale"], p["df"], alpha)
        cvar = riskmetrics.student_t_cvar(p["loc"], p["scale"], p["df"], alpha)
    else:
        nll = scoring.nll_gaussian(p["loc"], p["scale"], y)
        crps = scoring.crps_gaussian(p["loc"], p["scale"], y)
        pit = calibration.pit_gaussian(p["loc"], p["scale"], y)
        var = riskmetrics.gaussian_var(p["loc"], p["scale"], alpha)
        cvar = riskmetrics.gaussian_cvar(p["loc"], p["scale"], alpha)

    var = np.broadcast_to(np.asarray(var, float), y.shape)
    return {
        "n": int(y.size),
        "nll": nll,
        "crps": crps,
        "rmse": scoring.rmse(mean, y),
        "calibration_error": calibration.calibration_error(pit),
        "pit_ks_pvalue": calibration.pit_ks_uniform(pit)["pvalue"],
        "var_backtest": backtest.var_backtest(y, var, alpha),
        "var_mean": float(np.mean(var)),
        "cvar_mean": float(np.mean(cvar)),
    }


def run_walk_forward(
    model_factory: ModelFactory,
    features: np.ndarray,
    target: np.ndarray,
    wf: WalkForwardConfig,
    train_cfg: TrainConfig,
    returns_for_garch: Optional[np.ndarray] = None,
    verbose: bool = True,
) -> Dict[str, object]:
    """Run the walk-forward backtest; return per-fold and aggregate results."""
    features = np.asarray(features, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    n = len(features)
    device = resolve_device(train_cfg.device)

    fold_reports: List[Dict[str, object]] = []
    pooled = {"params": {}, "mean": [], "std": [], "target": [], "distribution": None}

    splits = list(walk_forward_splits(n, wf.train_size, wf.val_size, wf.test_size, wf.step, wf.expanding))
    if not splits:
        raise ValueError("No walk-forward folds fit the series length; reduce train/val/test sizes")

    for split in splits:
        X = features
        if wf.use_garch_feature and returns_for_garch is not None:
            from ..volatility.garch import filtered_volatility
            gv = filtered_volatility(returns_for_garch, train_end=split.train_end)
            X = np.column_stack([features, gv]).astype(np.float32)

        scaler = FeatureScaler().fit(X[split.train_start:split.train_end])
        Xs = scaler.transform(X)

        train_ds = make_segment_dataset(Xs, target, wf.seq_len, wf.horizon, split.train_start, split.train_end)
        val_ds = make_segment_dataset(Xs, target, wf.seq_len, wf.horizon, split.train_end, split.val_end)
        test_ds = make_segment_dataset(Xs, target, wf.seq_len, wf.horizon, split.val_end, split.test_end)

        model = model_factory(Xs.shape[1])
        sub_cfg = TrainConfig(**{**train_cfg.__dict__, "verbose": False})
        model, _ = train_model(model, train_ds, val_ds, sub_cfg)

        pred = collect_predictions(model, test_ds, device, batch_size=train_cfg.batch_size)
        report = evaluate_distribution_forecast(pred, wf.alpha, horizon_index=0)
        report["fold"] = split.fold
        fold_reports.append(report)

        pooled["distribution"] = pred["distribution"]
        pooled["mean"].append(pred["mean"])
        pooled["std"].append(pred["std"])
        pooled["target"].append(pred["target"])
        for k, v in pred["params"].items():
            pooled["params"].setdefault(k, []).append(v)

        if verbose:
            bt = report["var_backtest"]["kupiec_pof"]
            print(f"fold {split.fold}: n={report['n']:4d} | NLL {report['nll']:.4f} | "
                  f"CRPS {report['crps']:.5f} | calib_err {report['calibration_error']:.3f} | "
                  f"VaR hits {bt['exceedances']}/{bt['n']} (exp {bt['expected']:.1f}, p={bt['pvalue']:.2f})")

    pooled_pred = {
        "distribution": pooled["distribution"],
        "mean": np.concatenate(pooled["mean"], axis=0),
        "std": np.concatenate(pooled["std"], axis=0),
        "target": np.concatenate(pooled["target"], axis=0),
        "params": {k: np.concatenate(v, axis=0) for k, v in pooled["params"].items()},
    }
    aggregate = evaluate_distribution_forecast(pooled_pred, wf.alpha, horizon_index=0)

    if verbose:
        bt = aggregate["var_backtest"]
        print(f"\nAGGREGATE ({len(splits)} folds, n={aggregate['n']}): "
              f"NLL {aggregate['nll']:.4f} | CRPS {aggregate['crps']:.5f} | "
              f"calib_err {aggregate['calibration_error']:.3f} (PIT-KS p={aggregate['pit_ks_pvalue']:.2f})")
        print(f"  VaR@{wf.alpha:.0%}: Kupiec p={bt['kupiec_pof']['pvalue']:.3f}, "
              f"Christoffersen-CC p={bt['christoffersen_cc']['pvalue']:.3f}, hit-rate {bt['hit_rate']:.3%}")

    return {"folds": fold_reports, "aggregate": aggregate, "pooled": pooled_pred}
