"""Portfolio Risk & Forecasting — interactive Streamlit dashboard.

Run:  streamlit run app/dashboard.py

Thin presentation layer over ``portfolio_risk.service``: every heavy computation
lives in the (testable, cached) service functions; this file only wires inputs
to plots. Five tabs: Forecast, Risk, Explainability, Portfolio, Backtest.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

from portfolio_risk import service as S

CKPT_DIR = "checkpoints"


def _ckpt_path(*parts) -> str:
    key = "_".join(str(p) for p in parts)
    return os.path.join(CKPT_DIR, f"fc_{hashlib.md5(key.encode()).hexdigest()[:12]}.pt")

st.set_page_config(page_title="Portfolio Risk & Forecasting", layout="wide",
                   initial_sidebar_state="expanded")

PRIMARY = "#2563eb"
DANGER = "#dc2626"
MUTED = "#94a3b8"
TEMPLATE = "plotly_white"


def _np_rolling_std(x, w):
    out = np.full_like(x, np.nan, dtype=float)
    for i in range(w, len(x)):
        out[i] = x[i - w:i].std()
    return out


def _per_step_var(dist, params, alpha):
    if dist == "student_t":
        return -stats.t.ppf(alpha, params["df"], loc=params["loc"], scale=params["scale"])
    return -stats.norm.ppf(alpha, loc=params["loc"], scale=params["scale"])


# --------------------------------------------------------------------------- #
# Cached service wrappers (primitive args only, so caching is clean)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def load_data(source, ticker, start, end, n, seed):
    return S.load_asset(ticker, start=start, end=end, synthetic=(source == "Synthetic"), n=n, seed=seed)


@st.cache_resource(show_spinner="Training forecaster…")
def get_forecaster(source, ticker, start, end, n, seed, seq_len, dist, garch, epochs, layers, device):
    # Persist across sessions: load a matching checkpoint if present, else train & save.
    path = _ckpt_path(source, ticker, start, end, n, seed, seq_len, dist, garch, epochs, layers)
    if os.path.exists(path):
        try:
            return S.load_forecaster(path, device)
        except Exception:
            pass  # stale/incompatible checkpoint -> retrain
    d = load_data(source, ticker, start, end, n, seed)
    fc = S.train_forecaster(d, seq_len=seq_len, distribution=dist, use_garch=garch,
                            epochs=epochs, num_layers=layers, device=device)
    S.save_forecaster(fc, path)
    return fc


@st.cache_data(show_spinner="Running walk-forward backtest…")
def run_backtest(source, ticker, start, end, n, seed, seq_len, dist, garch, alpha, epochs, device):
    d = load_data(source, ticker, start, end, n, seed)
    return S.backtest_asset(d, seq_len=seq_len, distribution=dist, use_garch=garch,
                            alpha=alpha, epochs=epochs, device=device)


# --------------------------------------------------------------------------- #
# Sidebar controls
# --------------------------------------------------------------------------- #
st.sidebar.title("⚙️ Configuration")
source = st.sidebar.radio("Data source", ["Synthetic", "Ticker"], horizontal=True,
                          help="Synthetic = offline fat-tailed data. Ticker = yfinance download.")
if source == "Ticker":
    ticker = st.sidebar.text_input("Ticker", "AAPL").upper().strip()
    start = st.sidebar.text_input("Start", "2015-01-01")
    end = st.sidebar.text_input("End (blank = today)", "") or None
    n, seed = 2500, 0
else:
    ticker, start, end = "SYNTH", "2015-01-01", None
    n = st.sidebar.slider("Synthetic length", 800, 4000, 2000, 200)
    seed = st.sidebar.number_input("Seed", 0, 999, 1)

st.sidebar.markdown("---")
dist = st.sidebar.selectbox("Distribution", ["student_t", "gaussian"],
                            help="Student-t models fat tails; Gaussian is the classic baseline.")
seq_len = st.sidebar.slider("Lookback (seq_len)", 16, 96, 48, 8)
layers = st.sidebar.slider("Transformer layers", 1, 4, 2)
epochs = st.sidebar.slider("Epochs", 5, 80, 30, 5)
garch = st.sidebar.checkbox("GARCH volatility feature", True)
alpha = st.sidebar.select_slider("VaR/CVaR tail α", [0.01, 0.025, 0.05, 0.1], 0.05)
device = "auto"

if st.sidebar.button("🔄 Retrain (ignore checkpoint)"):
    p = _ckpt_path(source, ticker, start, end, n, seed, seq_len, dist, garch, epochs, layers)
    if os.path.exists(p):
        os.remove(p)
    get_forecaster.clear()
    st.rerun()

st.title("📈 Portfolio Risk & Forecasting")
st.caption("Probabilistic **Student-t** Transformer · GARCH hybrid · VaR/CVaR · "
           "t-copula portfolio aggregation · attention + Integrated-Gradients explainability")

# Train (cached) + forecast the whole series once.
data = load_data(source, ticker, start, end, n, seed)
fc = get_forecaster(source, ticker, start, end, n, seed, seq_len, dist, garch, epochs, layers, device)
pred = S.forecast_series(fc, data)

dates = np.asarray(pred["dates"])
y = pred["target"][:, 0]
mean = pred["mean"][:, 0]
std = pred["std"][:, 0]
params = {k: v[:, 0] for k, v in pred["params"].items()}
latest = {k: float(v[-1]) for k, v in params.items()}
val_pos = pred["val_start_pos"]

tab_f, tab_r, tab_x, tab_p, tab_b = st.tabs(
    ["🔮 Forecast", "⚠️ Risk", "🔍 Explainability", "🧺 Portfolio", "🧪 Backtest"])


# --------------------------------------------------------------------------- #
# Forecast tab
# --------------------------------------------------------------------------- #
with tab_f:
    c = st.columns(4)
    c[0].metric("Predicted mean (next)", f"{latest['loc']*1e4:.1f} bps")
    c[1].metric("Predicted vol (next)", f"{(latest['scale']*np.sqrt(latest['df']/(latest['df']-2)) if dist=='student_t' else latest['scale'])*100:.2f} %")
    if dist == "student_t":
        c[2].metric("Tail (df)", f"{latest['df']:.1f}", help="Lower = fatter tails")
    var_next = (S.risk_summary(dist, latest, alpha)["parametric_student_t" if dist == "student_t" else "parametric_gaussian"]["var"])
    c[3].metric(f"Next-day VaR@{alpha:.0%}", f"{var_next*100:.2f} %")

    win = slice(max(0, len(dates) - 300), len(dates))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates[win], y=(mean + std)[win], line=dict(width=0),
                             showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=dates[win], y=(mean - std)[win], fill="tonexty",
                             fillcolor="rgba(37,99,235,0.15)", line=dict(width=0),
                             name="±1σ predictive band"))
    fig.add_trace(go.Scatter(x=dates[win], y=y[win], mode="markers",
                             marker=dict(size=3, color=MUTED), name="realised return"))
    fig.add_trace(go.Scatter(x=dates[win], y=mean[win], line=dict(color=PRIMARY, width=1.5),
                             name="predicted mean"))
    fig.update_layout(template=TEMPLATE, height=340, margin=dict(t=30, b=10),
                      title="Return forecast — mean and predictive uncertainty (last 300 steps)",
                      legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig, width="stretch")

    realized_vol = _np_rolling_std(y, 21)
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=dates, y=std, line=dict(color=PRIMARY), name="predicted vol"))
    fig2.add_trace(go.Scatter(x=dates, y=realized_vol, line=dict(color=MUTED, dash="dot"),
                              name="realised vol (21d)"))
    fig2.update_layout(template=TEMPLATE, height=260, margin=dict(t=30, b=10),
                       title="Conditional volatility: predicted vs realised",
                       legend=dict(orientation="h", y=1.15))
    st.plotly_chart(fig2, width="stretch")

    if fc.history.get("val"):
        figl = go.Figure()
        figl.add_trace(go.Scatter(y=fc.history["train"], name="train NLL", line=dict(color=MUTED)))
        figl.add_trace(go.Scatter(y=fc.history["val"], name="val NLL", line=dict(color=PRIMARY)))
        figl.update_layout(template=TEMPLATE, height=220, margin=dict(t=30, b=10),
                           title="Training curve (negative log-likelihood)")
        st.plotly_chart(figl, width="stretch")


# --------------------------------------------------------------------------- #
# Risk tab
# --------------------------------------------------------------------------- #
with tab_r:
    z = S.standardized_residuals(pred)
    methods = S.risk_summary(dist, latest, alpha, std_residuals=z)
    cols = st.columns(len(methods))
    for col, (name, vals) in zip(cols, methods.items()):
        col.metric(name.replace("_", " ").title() + " VaR", f"{vals['var']*100:.2f} %",
                   f"CVaR {vals['cvar']*100:.2f} %")

    # Predictive density of the latest forecast with VaR/CVaR markers.
    lo, hi = latest["loc"] - 6 * std[-1], latest["loc"] + 6 * std[-1]
    grid = np.linspace(lo, hi, 600)
    if dist == "student_t":
        pdf = stats.t.pdf(grid, latest["df"], loc=latest["loc"], scale=latest["scale"])
    else:
        pdf = stats.norm.pdf(grid, loc=latest["loc"], scale=latest["scale"])
    key = "parametric_student_t" if dist == "student_t" else "parametric_gaussian"
    var_v, cvar_v = methods[key]["var"], methods[key]["cvar"]
    figd = go.Figure()
    figd.add_trace(go.Scatter(x=grid, y=pdf, line=dict(color=PRIMARY), name="predictive density"))
    tail = grid <= -var_v
    figd.add_trace(go.Scatter(x=grid[tail], y=pdf[tail], fill="tozeroy",
                              fillcolor="rgba(220,38,38,0.25)", line=dict(width=0),
                              name=f"{alpha:.0%} tail"))
    figd.add_vline(x=-var_v, line=dict(color=DANGER, dash="dash"),
                   annotation_text=f"VaR {var_v*100:.2f}%")
    figd.add_vline(x=-cvar_v, line=dict(color="#7f1d1d", dash="dot"),
                   annotation_text=f"CVaR {cvar_v*100:.2f}%")
    figd.update_layout(template=TEMPLATE, height=320, margin=dict(t=30, b=10),
                       title="Next-step predictive distribution & tail risk",
                       legend=dict(orientation="h", y=1.15))
    st.plotly_chart(figd, width="stretch")

    # Per-step VaR overlay with exceedances on the validation/test portion.
    var_series = _per_step_var(dist, params, alpha)
    seg = slice(val_pos, len(dates))
    hits = y[seg] < -var_series[seg]
    fige = go.Figure()
    fige.add_trace(go.Scatter(x=dates[seg], y=y[seg], mode="markers",
                              marker=dict(size=3, color=MUTED), name="realised return"))
    fige.add_trace(go.Scatter(x=dates[seg], y=-var_series[seg], line=dict(color=DANGER),
                              name=f"-VaR@{alpha:.0%}"))
    fige.add_trace(go.Scatter(x=dates[seg][hits], y=y[seg][hits], mode="markers",
                              marker=dict(size=7, color=DANGER, symbol="x"), name="exceedance"))
    fige.update_layout(template=TEMPLATE, height=300, margin=dict(t=30, b=10),
                       title=f"VaR exceedances (val/test) — {int(hits.sum())} hits, "
                             f"{hits.mean()*100:.1f}% vs {alpha*100:.0f}% expected",
                       legend=dict(orientation="h", y=1.15))
    st.plotly_chart(fige, width="stretch")
    st.caption("Note: this overlay reuses one model over the held-out tail for intuition. "
               "The **Backtest** tab is the honest, retrained walk-forward evaluation.")


# --------------------------------------------------------------------------- #
# Explainability tab
# --------------------------------------------------------------------------- #
with tab_x:
    ig_target = st.radio("Explain which output?", ["std", "mean"], horizontal=True,
                         format_func=lambda s: "volatility (std)" if s == "std" else "mean")
    ex = S.explain_latest(fc, data, target=ig_target)

    cx = st.columns(2)
    lags = np.arange(fc.seq_len, 0, -1)  # lag 1 = most recent
    figa = go.Figure(go.Bar(x=lags, y=ex["timestep_importance"], marker_color=PRIMARY))
    figa.update_layout(template=TEMPLATE, height=340, margin=dict(t=40, b=10),
                       title="Attention: importance by lookback lag",
                       xaxis_title="lag (days back)", yaxis_title="rollout weight")
    cx[0].plotly_chart(figa, width="stretch")

    order = np.argsort(ex["feature_importance"])
    figf = go.Figure(go.Bar(x=ex["feature_importance"][order],
                            y=[ex["feature_names"][i] for i in order],
                            orientation="h", marker_color="#0ea5e9"))
    figf.update_layout(template=TEMPLATE, height=340, margin=dict(t=40, b=10),
                       title=f"Integrated Gradients: feature importance (→ {ig_target})",
                       xaxis_title="|attribution|")
    cx[1].plotly_chart(figf, width="stretch")
    st.caption("Attention shows **when** the model looks; Integrated Gradients shows **which "
               "features** drove this forecast (attributions satisfy the completeness axiom).")


# --------------------------------------------------------------------------- #
# Portfolio tab
# --------------------------------------------------------------------------- #
with tab_p:
    st.markdown("Aggregate several assets into portfolio tail risk. Per-asset volatilities use a "
                "GARCH-style estimate; dependence uses a Ledoit-Wolf shrinkage correlation, "
                "compared under Gaussian vs **t-copula** (tail-dependent) Monte-Carlo.")
    if source == "Ticker":
        names = st.text_input("Tickers (comma-separated)", "AAPL, MSFT, NVDA, SPY")
        tickers = [t.strip().upper() for t in names.split(",") if t.strip()]
    else:
        tickers = [f"SYNTH{i}" for i in range(4)]
        st.info("Synthetic mode: using 4 simulated assets.")
    w_str = st.text_input("Weights (blank = equal)", "")
    df_tail = st.slider("t-copula df (lower = fatter joint tails)", 3.0, 15.0, 6.0, 0.5)

    if st.button("Compute portfolio risk", type="primary"):
        with st.spinner("Loading assets and simulating…"):
            rets, mus, vols, used = [], [], [], []
            for i, tk in enumerate(tickers):
                try:
                    ad = load_data(source, tk, start, end, n, i + 1)
                except Exception as e:
                    st.warning(f"Skipping {tk}: {e}"); continue
                r = ad.returns[-500:]
                rets.append(r); used.append(tk)
                mus.append(float(r.mean()))
                from portfolio_risk.volatility.garch import filtered_volatility
                vols.append(float(filtered_volatility(ad.returns)[-1]))
            if len(used) >= 2:
                T = min(len(r) for r in rets)
                R = np.column_stack([r[-T:] for r in rets])
                w = (np.array([float(x) for x in w_str.split(",")]) if w_str.strip()
                     else np.ones(len(used)))
                w = w[:len(used)]; w = w / w.sum()
                res = S.portfolio_risk(w, np.array(mus), np.array(vols), R, alpha, df=df_tail)
                st.session_state["pf"] = {"res": res, "used": used, "R": R}

    if "pf" in st.session_state:
        pf = st.session_state["pf"]; res = pf["res"]
        m = st.columns(4)
        m[0].metric("Gaussian VaR", f"{res['gaussian']['var']*100:.2f} %")
        m[1].metric("Gaussian CVaR", f"{res['gaussian']['cvar']*100:.2f} %")
        m[2].metric("t-copula VaR", f"{res['student_t']['var']*100:.2f} %",
                    f"{(res['student_t']['var']-res['gaussian']['var'])*100:+.2f} pp")
        m[3].metric("t-copula CVaR", f"{res['student_t']['cvar']*100:.2f} %",
                    f"{(res['student_t']['cvar']-res['gaussian']['cvar'])*100:+.2f} pp")

        cc = st.columns([1, 1])
        figc = go.Figure(go.Heatmap(z=res["correlation"], x=pf["used"], y=pf["used"],
                                    colorscale="RdBu", zmid=0, zmin=-1, zmax=1))
        figc.update_layout(template=TEMPLATE, height=340, margin=dict(t=40, b=10),
                           title=f"Shrinkage correlation (λ={res['shrinkage']:.2f})")
        cc[0].plotly_chart(figc, width="stretch")

        figh = go.Figure()
        figh.add_trace(go.Histogram(x=res["gaussian"]["samples"], nbinsx=120, opacity=0.55,
                                    name="Gaussian", marker_color=MUTED))
        figh.add_trace(go.Histogram(x=res["student_t"]["samples"], nbinsx=120, opacity=0.55,
                                    name="t-copula", marker_color=PRIMARY))
        figh.add_vline(x=-res["student_t"]["cvar"], line=dict(color=DANGER, dash="dot"))
        figh.update_layout(template=TEMPLATE, height=340, margin=dict(t=40, b=10), barmode="overlay",
                           title="Simulated portfolio return distribution",
                           legend=dict(orientation="h", y=1.15))
        cc[1].plotly_chart(figh, width="stretch")


# --------------------------------------------------------------------------- #
# Backtest tab
# --------------------------------------------------------------------------- #
with tab_b:
    st.markdown("Leakage-free **walk-forward** validation: the model is retrained on each fold and "
                "scored out-of-sample. This is the credible measure of the forecaster.")
    if st.button("Run walk-forward backtest", type="primary"):
        st.session_state["bt"] = run_backtest(source, ticker, start, end, n, seed,
                                              seq_len, dist, garch, alpha, max(15, epochs // 2), device)
    if "bt" in st.session_state:
        bt = st.session_state["bt"]
        agg = bt["aggregate"]; pooled = bt["pooled"]
        kup = agg["var_backtest"]["kupiec_pof"]; cc_t = agg["var_backtest"]["christoffersen_cc"]

        m = st.columns(5)
        m[0].metric("NLL", f"{agg['nll']:.3f}")
        m[1].metric("CRPS", f"{agg['crps']:.4f}")
        m[2].metric("Calib. error", f"{agg['calibration_error']:.3f}")
        m[3].metric("Kupiec p", f"{kup['pvalue']:.3f}",
                    "pass" if kup["pvalue"] > 0.05 else "reject", delta_color="off")
        m[4].metric("Hit rate", f"{agg['var_backtest']['hit_rate']*100:.1f}%",
                    f"exp {alpha*100:.0f}%", delta_color="off")

        # PIT histogram (calibration) + reliability curve.
        from portfolio_risk.evaluation import calibration as C
        if dist == "student_t":
            pit = C.pit_student_t(pooled["params"]["loc"][:, 0], pooled["params"]["scale"][:, 0],
                                  pooled["params"]["df"][:, 0], pooled["target"][:, 0])
        else:
            pit = C.pit_gaussian(pooled["params"]["loc"][:, 0], pooled["params"]["scale"][:, 0],
                                 pooled["target"][:, 0])
        counts, edges = C.pit_histogram(pit, bins=12)
        cb = st.columns(2)
        figp = go.Figure(go.Bar(x=(edges[:-1] + edges[1:]) / 2, y=counts, marker_color=PRIMARY))
        figp.add_hline(y=1.0, line=dict(color=DANGER, dash="dash"))
        figp.update_layout(template=TEMPLATE, height=320, margin=dict(t=40, b=10),
                           title="PIT histogram (flat ≈ calibrated)", yaxis_title="density")
        cb[0].plotly_chart(figp, width="stretch")

        levels, emp = C.coverage_curve(pit)
        figr = go.Figure()
        figr.add_trace(go.Scatter(x=levels, y=levels, line=dict(color=MUTED, dash="dash"),
                                  name="ideal"))
        figr.add_trace(go.Scatter(x=levels, y=emp, line=dict(color=PRIMARY), name="empirical"))
        figr.update_layout(template=TEMPLATE, height=320, margin=dict(t=40, b=10),
                           title="Reliability: empirical vs nominal coverage",
                           xaxis_title="nominal", yaxis_title="empirical",
                           legend=dict(orientation="h", y=1.15))
        cb[1].plotly_chart(figr, width="stretch")

        st.markdown(f"**Christoffersen conditional-coverage p = {cc_t['pvalue']:.3f}** "
                    f"(tests both exceedance rate *and* independence/clustering). "
                    f"Folds: {len(bt['folds'])}.")
        import pandas as pd
        rows = [{"fold": f["fold"], "n": f["n"], "NLL": round(f["nll"], 3),
                 "CRPS": round(f["crps"], 4), "calib_err": round(f["calibration_error"], 3),
                 "Kupiec p": round(f["var_backtest"]["kupiec_pof"]["pvalue"], 3)}
                for f in bt["folds"]]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
