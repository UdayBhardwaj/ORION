"""Forecast evaluation: proper scores, calibration, and VaR backtests.

These turn "the model outputs a distribution" into evidence that the
distribution is *trustworthy*:

- :mod:`scoring`     — proper scoring rules (NLL, CRPS) + point-error metrics.
- :mod:`calibration` — PIT-based calibration (are the quantiles honest?).
- :mod:`backtest`    — VaR exceedance tests (Kupiec, Christoffersen).

All functions operate on plain numpy arrays of forecast parameters / realised
returns, so they are independent of torch and run in the dashboard or notebooks.
"""
