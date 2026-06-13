"""Pytest session setup.

On Windows, torch and pyarrow have a DLL load-order conflict: if torch is
imported first, pyarrow's native extension faults when it loads (see
``portfolio_risk/__init__`` for the related string-backend shim). Test modules
import torch at their top via ``importorskip``, so we import the package here
first — pytest loads conftest before collecting tests — which pulls in
pandas/pyarrow ahead of torch and avoids the fault. Mirrors how the real entry
points (scripts, dashboard) import the package before torch.
"""
import portfolio_risk  # noqa: F401  (side effect: loads pandas/pyarrow first)
