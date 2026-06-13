"""Portfolio risk & forecasting package.

Sub-package imports are kept lazy (not re-exported here) so that lightweight,
numpy-only modules such as :mod:`portfolio_risk.risk` can be used without
importing torch.
"""

# --- Windows compatibility shim (torch + pyarrow) ---------------------------
# On Windows, importing torch before pandas constructs a pyarrow-backed string
# array causes a hard segfault (DLL load-order conflict). Forcing pandas' Python
# string backend avoids the crashing code path. Set here, at package import, so
# it takes effect before any DataFrame is built downstream. Harmless elsewhere.
try:  # pragma: no cover - environment shim
    import pandas as _pd

    _pd.set_option("mode.string_storage", "python")
except Exception:
    pass

__version__ = "0.1.0"
