"""Explainability tests: Integrated Gradients completeness + attention rollout."""
import pytest

torch = pytest.importorskip("torch")

from portfolio_risk.explain.attention import last_step_importance
from portfolio_risk.explain.integrated_gradients import (
    feature_importance,
    integrated_gradients,
    timestep_importance,
)
from portfolio_risk.models.transformer import ProbabilisticTransformer, TransformerConfig


def _model(seq_len=16, n_features=4):
    cfg = TransformerConfig(n_features=n_features, seq_len=seq_len, horizon=1,
                            d_model=16, nhead=2, num_layers=1, distribution="student_t")
    m = ProbabilisticTransformer(cfg)
    m.eval()
    return m, cfg


def test_ig_completeness_axiom():
    torch.manual_seed(0)
    model, cfg = _model()
    x = torch.randn(cfg.seq_len, cfg.n_features)
    baseline = torch.zeros_like(x)

    for target in ("mean", "std"):
        attr = integrated_gradients(model, x, target=target, baseline=baseline, steps=256)
        assert attr.shape == (cfg.seq_len, cfg.n_features)
        fx = model(x.unsqueeze(0))["std" if target == "std" else "mean"][0, 0].item()
        fb = model(baseline.unsqueeze(0))["std" if target == "std" else "mean"][0, 0].item()
        # Completeness: attributions sum to F(x) - F(baseline).
        assert abs(attr.sum().item() - (fx - fb)) < 1e-2


def test_ig_aggregations_shapes():
    model, cfg = _model()
    x = torch.randn(cfg.seq_len, cfg.n_features)
    attr = integrated_gradients(model, x, target="std", steps=32)
    assert feature_importance(attr).shape == (cfg.n_features,)
    assert timestep_importance(attr).shape == (cfg.seq_len,)


def test_attention_rollout_importance_is_distribution():
    model, cfg = _model()
    x = torch.randn(1, cfg.seq_len, cfg.n_features)
    out = model(x, return_attention=True)
    imp = last_step_importance(out["attention"])
    assert imp.shape == (1, cfg.seq_len)
    assert torch.allclose(imp.sum(dim=-1), torch.ones(1), atol=1e-4)
