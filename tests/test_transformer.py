"""Smoke tests for the probabilistic models (require torch)."""
import math

import pytest

torch = pytest.importorskip("torch")

from portfolio_risk.models.transformer import ProbabilisticTransformer, TransformerConfig
from portfolio_risk.training.losses import gaussian_nll


def test_student_t_forward_shapes_and_attention():
    cfg = TransformerConfig(
        n_features=6, seq_len=32, horizon=1, d_model=32, nhead=4, num_layers=2,
        distribution="student_t",
    )
    model = ProbabilisticTransformer(cfg)
    model.eval()  # attention is extracted at inference time (no attn-dropout)
    x = torch.randn(8, cfg.seq_len, cfg.n_features)

    out = model(x, return_attention=True)
    params = out["params"]
    assert set(params) == {"loc", "scale", "df"}
    assert params["scale"].shape == (8, 1)
    assert torch.all(params["scale"] > 0)
    assert torch.all(params["df"] > 2.0)          # variance must be finite
    assert out["mean"].shape == (8, 1)
    assert torch.all(out["std"] > 0)

    # (batch, num_layers, nhead, seq, seq); attention rows are distributions
    assert out["attention"].shape == (8, 2, 4, 32, 32)
    rows = out["attention"].sum(dim=-1)
    assert torch.allclose(rows, torch.ones_like(rows), atol=1e-4)


def test_gaussian_head_variant():
    cfg = TransformerConfig(n_features=4, seq_len=16, horizon=1, d_model=16,
                            nhead=2, num_layers=1, distribution="gaussian")
    model = ProbabilisticTransformer(cfg)
    out = model(torch.randn(5, cfg.seq_len, cfg.n_features))
    assert set(out["params"]) == {"loc", "scale"}


def test_multi_horizon_and_pooling_variants():
    for pooling in ("last", "mean", "cls"):
        cfg = TransformerConfig(n_features=4, seq_len=16, horizon=3, d_model=16,
                                nhead=2, num_layers=1, pooling=pooling)
        model = ProbabilisticTransformer(cfg)
        out = model(torch.randn(5, cfg.seq_len, cfg.n_features))
        assert out["mean"].shape == (5, 3)
        assert out["std"].shape == (5, 3)


def test_nll_finite_and_backprops():
    cfg = TransformerConfig(n_features=6, seq_len=16, horizon=1, d_model=16,
                            nhead=2, num_layers=1)
    model = ProbabilisticTransformer(cfg)
    x = torch.randn(4, cfg.seq_len, cfg.n_features)
    y = torch.randn(4, 1)

    out = model(x)
    loss = model.nll(out["params"], y)
    loss.backward()

    assert torch.isfinite(loss)
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_gaussian_nll_matches_closed_form():
    mean = torch.zeros(1, 1)
    var = torch.ones(1, 1)
    target = torch.zeros(1, 1)
    val = gaussian_nll(mean, var, target).item()
    assert math.isclose(val, 0.5 * math.log(2 * math.pi), rel_tol=1e-5)
