"""Multi-horizon forecasting + per-horizon VaR, and checkpoint round-trip."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from portfolio_risk.data.dataset import WindowedReturnsDataset
from portfolio_risk.models.transformer import ProbabilisticTransformer, TransformerConfig
from portfolio_risk.risk import metrics as m


def test_multi_horizon_forecast_and_per_horizon_var():
    H = 5
    cfg = TransformerConfig(n_features=4, seq_len=16, horizon=H, d_model=16, nhead=2,
                            num_layers=1, distribution="student_t")
    model = ProbabilisticTransformer(cfg)
    model.eval()

    x = torch.randn(7, cfg.seq_len, cfg.n_features)
    with torch.no_grad():
        out = model(x)
    assert out["mean"].shape == (7, H)
    assert out["std"].shape == (7, H)

    # Per-horizon VaR is computable and positive for every step.
    p = {k: v.detach().numpy() for k, v in out["params"].items()}
    for h in range(H):
        var = m.student_t_var(p["loc"][:, h], p["scale"][:, h], p["df"][:, h], 0.05)
        assert var.shape == (7,)
        assert np.all(var > 0)


def test_windowed_dataset_multi_horizon_targets():
    feats = np.random.randn(100, 3).astype(np.float32)
    target = np.random.randn(100).astype(np.float32)
    ds = WindowedReturnsDataset(feats, target, seq_len=10, horizon=4)
    x, y = ds[0]
    assert x.shape == (10, 3)
    assert y.shape == (4,)


def test_checkpoint_roundtrip(tmp_path):
    pytest.importorskip("pandas")
    from portfolio_risk import service as S

    d = S.load_asset("SYNTH", synthetic=True, n=600, seed=2)
    fc = S.train_forecaster(d, seq_len=16, epochs=3, use_garch=False, device="cpu")
    path = str(tmp_path / "fc.pt")
    S.save_forecaster(fc, path)

    fc2 = S.load_forecaster(path, device="cpu")
    pred1 = S.forecast_series(fc, d)
    pred2 = S.forecast_series(fc2, d)
    # Reloaded model reproduces the same forecasts.
    assert np.allclose(pred1["mean"], pred2["mean"], atol=1e-5)
    assert np.allclose(pred1["std"], pred2["std"], atol=1e-5)
