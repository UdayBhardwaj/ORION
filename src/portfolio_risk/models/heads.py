"""Predictive distribution heads.

A *head* maps the encoder's pooled representation to the parameters of a
predictive distribution over future returns, and knows how to score itself
(negative log-likelihood), report its mean/std, and draw samples.

Two design choices that matter for tail-risk quality:

- **Student-t** default. Daily equity returns are leptokurtic; a Gaussian
  under-estimates tail risk. Student-t learns a degrees-of-freedom ``df`` per
  observation. ``df`` is floored at ``min_df > 2`` so variance is finite.

- **Location mode** (``loc_mode``). The conditional *mean* of daily returns is
  ~unforecastable; letting the head predict it freely injects noise that the
  likelihood compensates for by inflating the scale, which **wrecks VaR
  calibration** (empirically the predicted vol came out ~3× too large). So the
  default is ``"constant"`` — a single learned bias per horizon — which lets the
  model focus capacity on the conditional scale and tails. ``"zero"`` fixes the
  mean at 0 (classic risk-model assumption); ``"free"`` restores an
  input-dependent mean for when directional signal is genuinely expected.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.distributions as D
import torch.nn.functional as F
from torch import Tensor, nn

_LOC_MODES = ("constant", "zero", "free")


def _reduce(x: Tensor, reduction: str) -> Tensor:
    if reduction == "mean":
        return x.mean()
    if reduction == "sum":
        return x.sum()
    if reduction == "none":
        return x
    raise ValueError(f"Unknown reduction: {reduction!r}")


def _make_loc(in_features: int, horizon: int, loc_mode: str):
    if loc_mode not in _LOC_MODES:
        raise ValueError(f"loc_mode must be one of {_LOC_MODES}, got {loc_mode!r}")
    if loc_mode == "free":
        return nn.Linear(in_features, horizon)
    if loc_mode == "constant":
        return nn.Parameter(torch.zeros(horizon))
    return None  # "zero"


def _eval_loc(loc_obj, loc_mode: str, h: Tensor, horizon: int) -> Tensor:
    if loc_mode == "free":
        return loc_obj(h)
    if loc_mode == "constant":
        return loc_obj.expand(h.size(0), -1)
    return h.new_zeros(h.size(0), horizon)


class GaussianHead(nn.Module):
    """Gaussian predictive head: parameters ``(loc, scale)`` per horizon step."""

    name = "gaussian"

    def __init__(self, in_features: int, horizon: int, min_scale: float = 1e-4,
                 loc_mode: str = "constant"):
        super().__init__()
        self.horizon = horizon
        self.min_scale = min_scale
        self.loc_mode = loc_mode
        self.scale_proj = nn.Linear(in_features, horizon)
        self._loc = _make_loc(in_features, horizon, loc_mode)

    def forward(self, h: Tensor) -> Dict[str, Tensor]:
        loc = _eval_loc(self._loc, self.loc_mode, h, self.horizon)
        scale = F.softplus(self.scale_proj(h)) + self.min_scale
        return {"loc": loc, "scale": scale}

    def distribution(self, params: Dict[str, Tensor]) -> D.Distribution:
        return D.Normal(params["loc"], params["scale"])

    def nll(self, params, target, reduction: str = "mean") -> Tensor:
        return _reduce(-self.distribution(params).log_prob(target), reduction)

    def mean(self, params):
        return params["loc"]

    def stddev(self, params):
        return params["scale"]

    def sample(self, params, n: int):
        return self.distribution(params).sample((n,))


class StudentTHead(nn.Module):
    """Student-t predictive head: parameters ``(loc, scale, df)`` per step."""

    name = "student_t"

    def __init__(self, in_features: int, horizon: int, min_scale: float = 1e-4,
                 min_df: float = 2.1, max_df: float = 100.0, loc_mode: str = "constant"):
        super().__init__()
        self.horizon = horizon
        self.min_scale = min_scale
        self.min_df = min_df
        self.max_df = max_df
        self.loc_mode = loc_mode
        self.dist_proj = nn.Linear(in_features, 2 * horizon)  # scale, df
        self._loc = _make_loc(in_features, horizon, loc_mode)

    def forward(self, h: Tensor) -> Dict[str, Tensor]:
        loc = _eval_loc(self._loc, self.loc_mode, h, self.horizon)
        raw = self.dist_proj(h).view(h.size(0), self.horizon, 2)
        scale = F.softplus(raw[..., 0]) + self.min_scale
        df = (self.min_df + F.softplus(raw[..., 1])).clamp(max=self.max_df)
        return {"loc": loc, "scale": scale, "df": df}

    def distribution(self, params: Dict[str, Tensor]) -> D.Distribution:
        return D.StudentT(params["df"], params["loc"], params["scale"])

    def nll(self, params, target, reduction: str = "mean") -> Tensor:
        return _reduce(-self.distribution(params).log_prob(target), reduction)

    def mean(self, params):
        return params["loc"]

    def stddev(self, params):
        df = params["df"]
        return params["scale"] * torch.sqrt(df / (df - 2.0))

    def sample(self, params, n: int):
        return self.distribution(params).sample((n,))


_HEADS = {
    "gaussian": GaussianHead,
    "normal": GaussianHead,
    "student_t": StudentTHead,
    "studentt": StudentTHead,
    "t": StudentTHead,
}


def build_head(name: str, in_features: int, horizon: int, min_scale: float = 1e-4,
               min_df: float = 2.1, max_df: float = 100.0, loc_mode: str = "constant") -> nn.Module:
    """Construct a distribution head by name (``"gaussian"`` | ``"student_t"``)."""
    cls = _HEADS.get(name.lower())
    if cls is None:
        raise ValueError(f"Unknown distribution head: {name!r}. Options: {sorted(_HEADS)}")
    if cls is StudentTHead:
        return cls(in_features, horizon, min_scale=min_scale, min_df=min_df,
                   max_df=max_df, loc_mode=loc_mode)
    return cls(in_features, horizon, min_scale=min_scale, loc_mode=loc_mode)
