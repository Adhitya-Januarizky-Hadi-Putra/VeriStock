from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.blockchain_ledger import (
    build_decision_ledger,
    simulate_tamper,
    verify_ledger_data,
    verify_ledger_file,
)
from src.config import (
    DEFAULT_DATA_PATH,
    DEFAULT_OUTPUT_DIR,
    ExperimentConfig,
    InventoryPolicyConfig,
    LSTMConfig,
    PROJECT_ROOT,
    REQUIRED_COLUMNS,
)
from src.data_pipeline import load_raw_transactions, validate_dataset
from src.decision_engine import run_constraint_aware_decisions
from src.forecasting import compute_horizon_summary


st.set_page_config(
    page_title="VeriStock — Decision-Aware Restaurant Supply Chain",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');
:root { --ink:#e8fffb; --teal:#2dd4bf; --amber:#fbbf24; --coral:#fb7185; }
html, body, [class*="css"] { font-family: Inter, sans-serif; color:var(--ink); }
h1,h2,h3 { font-family: Manrope, sans-serif !important; letter-spacing:-.02em; }
.stApp { background:radial-gradient(circle at 82% 8%,rgba(45,212,191,.14),transparent 28%),linear-gradient(150deg,#06171b 0%,#092329 58%,#071a1e 100%); }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#0b3035,#071d21); border-right:1px solid rgba(94,234,212,.18); }
[data-testid="stSidebar"] * { color:#f7fffd !important; }
.hero { padding:1.6rem 2rem; border:1px solid rgba(94,234,212,.28); border-radius:20px; color:white; background:linear-gradient(120deg,#123e44,#0d655e); box-shadow:0 16px 40px rgba(0,0,0,.30); margin-bottom:1.1rem; }
.hero h1 { margin:0 0 .35rem; font-size:2.05rem; }
.hero p { margin:0; max-width:960px; color:#d8f5ee; font-size:1.0rem; }
[data-testid="stMetric"] { background:linear-gradient(145deg,rgba(20,62,67,.96),rgba(10,39,44,.96)); border:1px solid rgba(94,234,212,.20); border-radius:14px; padding:.9rem; box-shadow:0 6px 20px rgba(0,0,0,.20); }
[data-testid="stMetricLabel"], [data-testid="stMetricValue"] { color:#ecfeff; }
.callout { padding:.8rem 1rem; border-left:4px solid #2dd4bf; background:rgba(20,62,67,.78); border-radius:8px; margin:.4rem 0 1rem; color:#eafffb; }
.stButton>button { border-radius:10px; font-weight:700; min-height:2.7rem; }
[data-baseweb="tab-list"] { gap:.35rem; background:rgba(7,26,30,.55); padding:.35rem; border-radius:12px; }
[data-baseweb="tab"] { background:#11353a; border-radius:9px; padding:.6rem .95rem; }
[data-baseweb="tab"][aria-selected="true"] { background:#0f766e; }
[data-testid="stDataFrame"] { border:1px solid rgba(94,234,212,.18); border-radius:12px; overflow:hidden; }
</style>
""",
    unsafe_allow_html=True,
)

MODEL_COLORS = {
    "EventAwareLSTM": "#2dd4bf",
    "EventAwareHGBR": "#0f766e",
    "SARIMA": "#60a5fa",
    "MovingAverage28": "#fbbf24",
    "SeasonalNaive7": "#fb7185",
}


@st.cache_data(show_spinner=False)
def _load_csv_cached(path_text: str, modified_ns: int) -> pd.DataFrame:
    del modified_ns
    frame = pd.read_csv(path_text)
    if "date" in frame.columns:
        frame["date"] = pd.to_datetime(frame["date"], format="mixed", errors="coerce")
    return frame


def load_csv(path: Path) -> pd.DataFrame:
    return _load_csv_cached(str(path), path.stat().st_mtime_ns)


@st.cache_data(show_spinner=False)
def _load_json_cached(path_text: str, modified_ns: int) -> dict:
    del modified_ns
    return json.loads(Path(path_text).read_text(encoding="utf-8"))


def load_json(path: Path) -> dict:
    return _load_json_cached(str(path), path.stat().st_mtime_ns)


def out_file(name: str) -> Path:
    return DEFAULT_OUTPUT_DIR / name


def run_pipeline_subprocess(source: Path, horizon: int = 30) -> tuple[bool, str]:
    cmd = [
        sys.executable,
        "-m",
        "src.pipeline",
        "--input",
        str(source),
        "--out",
        str(DEFAULT_OUTPUT_DIR),
        "--horizon",
        str(horizon),
    ]
    res = subprocess.run(cmd, cwd=PROJECT_ROOT, text=True, capture_output=True, timeout=600)
    return res.returncode == 0, (res.stdout if res.returncode == 0 else res.stderr)


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
logo_png = PROJECT_ROOT / "assets" / "veristock_logo.png"
logo_svg = PROJECT_ROOT / "assets" / "veristock_banner.svg"
if logo_png.exists():
    st.sidebar.image(str(logo_png), use_container_width=True)
elif logo_svg.exists():
    st.sidebar.image(str(logo_svg), use_container_width=True)

st.sidebar.markdown("## VeriStock Control Center")
uploaded = st.sidebar.file_uploader("Upload Restaurant POS Dataset (CSV)", type=["csv"])

source_path = DEFAULT_DATA_PATH
is_default_source = True
if uploaded is not None:
    is_default_source = False
    raw_bytes = uploaded.getvalue()
    upload_hash = hashlib.sha256(raw_bytes).hexdigest()[:16]
    upload_dir = PROJECT_ROOT / "uploads"
    upload_dir.mkdir(exist_ok=True)
    source_path = upload_dir / f"uploaded_{upload_hash}.csv"
    if not source_path.exists():
        source_path.write_bytes(raw_bytes)
        st.cache_data.clear()

if not source_path.exists():
    st.error(f"Dataset file not found: {source_path}")
    st.stop()

try:
    raw = load_raw_transactions(source_path) if not is_default_source else load_csv(source_path)
except Exception as exc:
    st.error(f"Unable to read dataset: {exc}")
    st.stop()

issues = validate_dataset(raw)
st.sidebar.caption(f"Active source: `{source_path.name}`")
if issues:
    for err in issues:
        st.sidebar.error(err)
else:
    st.sidebar.success("Schema & chronological span valid")

selected_horizon = st.sidebar.slider(
    "Forecast & Decision Horizon (days)",
    min_value=7,
    max_value=30,
    value=28,
    step=1,
    help="Dynamically filters backtest horizon, recalculates restock decisions, and refreshes ledger view.",
)

st.sidebar.markdown("### Inventory Constraint Policy")
service_level_z = st.sidebar.select_slider(
    "Cycle Service Level (z-score)",
    options=[1.28, 1.65, 1.96, 2.33],
    value=1.65,
    format_func=lambda z: {1.28: "90% (z=1.28)", 1.65: "95% (z=1.65)", 1.96: "97.5% (z=1.96)", 2.33: "99% (z=2.33)"}[z],
)
enforce_shelf_life = st.sidebar.checkbox("Enforce Perishability Shelf-Life Cap", value=True)
enforce_moq = st.sidebar.checkbox("Enforce Supplier MOQ", value=True)

active_policy = InventoryPolicyConfig(
    service_level_z=float(service_level_z),
    enforce_shelf_life_cap=bool(enforce_shelf_life),
    enforce_moq=bool(enforce_moq),
)

if st.sidebar.button(
    "Re-run Full Benchmark & Ledger",
    type="primary",
    use_container_width=True,
    disabled=bool(issues),
):
    with st.spinner("Running 3-fold backtest (LSTM, HGBR, SARIMA, MA-28, SNaive-7), inventory replay & ledger..."):
        ok, msg = run_pipeline_subprocess(source_path, horizon=30)
    if ok:
        st.cache_data.clear()
        st.sidebar.success("Benchmark completed and artifacts updated.")
    else:
        st.sidebar.error("Pipeline execution failed.")
        st.sidebar.code(msg[-1500:])

st.sidebar.markdown("---")
st.sidebar.caption("Pipeline: POS Transactions -> Leakage-Free Panel -> Fair Multi-Model Forecast -> Constraint-Aware Decision Engine -> Cryptographic Ledger / EVM")

# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------
st.markdown(
    """
<section class="hero">
  <h1>VeriStock</h1>
  <p>Decision-Aware Blockchain Framework for Restaurant Food Supply Chain Management: Fair Event-Aware LSTM &amp; ML Demand Forecasting, Perishability/MOQ-Constrained Restock Optimization, and Tamper-Evident Audit Ledger.</p>
</section>
""",
    unsafe_allow_html=True,
)

tab_overview, tab_eda, tab_model, tab_decision, tab_ledger, tab_method = st.tabs(
    [
        "Overview & Data Quality",
        "Demand Exploration",
        "Model Benchmark & LSTM",
        "Restock Decisions & Waste Impact",
        "Blockchain & Tamper Audit",
        "Methodology & Contract Spec",
    ]
)

# ---------------------------------------------------------------------------
# TAB 1: Overview
# ---------------------------------------------------------------------------
with tab_overview:
    date_min, date_max = raw["date"].min(), raw["date"].max()
    n_menus = int(raw["menu_item_name"].nunique())
    n_outlets = int(raw["restaurant_id"].nunique())
    n_days = int(raw["date"].nunique())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Transactions", f"{len(raw):,}")
    c2.metric("Outlets", f"{n_outlets:,}")
    c3.metric("Menu Items", f"{n_menus:,}")
    c4.metric("Coverage", f"{n_days:,} days")

    dup_rows = int(raw.duplicated().sum())
    miss_cells = (
        int(raw[list(REQUIRED_COLUMNS)].isna().sum().sum())
        if REQUIRED_COLUMNS.issubset(raw.columns)
        else 0
    )
    q1, q2, q3 = st.columns(3)
    q1.metric("Duplicate Rows", f"{dup_rows:,}")
    q2.metric("Missing Core Cells", f"{miss_cells:,}")
    q3.metric("Data Readiness", "Verified" if (not issues and dup_rows == 0) else "Needs Review")

    source_note = (
        "Benchmark restaurant dataset (2024–2025). Normalized ingredient BOM and shelf-life/MOQ constraints are explicitly parameterized for reproducible evaluation."
        if is_default_source
        else f"User-uploaded dataset ({source_path.name})."
    )
    st.markdown(
        f"<div class='callout'><b>Observation Period:</b> {date_min:%d %b %Y} – {date_max:%d %b %Y}. {source_note}</div>",
        unsafe_allow_html=True,
    )

    daily_total = raw.groupby("date", as_index=False)["quantity_sold"].sum().sort_values("date")
    daily_total["rolling_7d"] = daily_total["quantity_sold"].rolling(7, min_periods=1).mean()

    fig_ov = go.Figure()
    fig_ov.add_trace(
        go.Scatter(
            x=daily_total["date"],
            y=daily_total["quantity_sold"],
            name="Daily Demand",
            line={"color": "#2dd4bf", "width": 1.8},
        )
    )
    fig_ov.add_trace(
        go.Scatter(
            x=daily_total["date"],
            y=daily_total["rolling_7d"],
            name="7-Day Rolling Mean",
            line={"color": "#fbbf24", "width": 2.4},
        )
    )
    fig_ov.update_layout(
        title="Aggregate Daily Restaurant Demand",
        xaxis_title="Date",
        yaxis_title="Quantity Sold",
        height=400,
        template="plotly_dark",
        hovermode="x unified",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(8,31,35,.78)",
    )
    st.plotly_chart(fig_ov, use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 2: Demand Exploration
# ---------------------------------------------------------------------------
with tab_eda:
    menu_agg = (
        raw.groupby("menu_item_name", as_index=False)
        .agg(
            total_qty=("quantity_sold", "sum"),
            mean_trx_qty=("quantity_sold", "mean"),
            std_trx_qty=("quantity_sold", "std"),
            avg_price=("actual_selling_price", "mean"),
            avg_cost=("typical_ingredient_cost", "mean"),
            promo_rate=("has_promotion", lambda s: float(s.astype(str).str.lower().isin({"true", "1"}).mean())),
            rows=("quantity_sold", "size"),
        )
        .sort_values("total_qty", ascending=False)
    )
    menu_agg["gross_margin_pct"] = (
        100.0 * (menu_agg["avg_price"] - menu_agg["avg_cost"]) / menu_agg["avg_price"].replace(0, np.nan)
    ).fillna(0.0)

    col_l, col_r = st.columns([1.2, 1.0])
    with col_l:
        fig_m = px.bar(
            menu_agg.head(12),
            x="total_qty",
            y="menu_item_name",
            orientation="h",
            title="Top Menu Items by Total Sales Volume",
            labels={"total_qty": "Total Quantity Sold", "menu_item_name": "Menu Item"},
        )
        fig_m.update_traces(marker_color="#2dd4bf")
        fig_m.update_layout(
            height=430,
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(8,31,35,.78)",
            yaxis={"categoryorder": "total ascending"},
        )
        st.plotly_chart(fig_m, use_container_width=True)

    with col_r:
        ctx = raw.copy()
        ctx["promo_label"] = np.where(
            ctx["has_promotion"].astype(str).str.lower().isin({"true", "1"}), "Promotion", "No Promotion"
        )
        ctx["event_label"] = np.where(
            ctx["special_event"].astype(str).str.lower().isin({"true", "1"}), "Special Event", "Regular Day"
        )
        eff = ctx.groupby(["weather_condition", "promo_label"], as_index=False)["quantity_sold"].mean()
        fig_ctx = px.bar(
            eff,
            x="weather_condition",
            y="quantity_sold",
            color="promo_label",
            barmode="group",
            title="Mean Demand by Weather Condition & Promotion",
            labels={"weather_condition": "Weather", "quantity_sold": "Mean Qty / Trx", "promo_label": "Status"},
            color_discrete_map={"Promotion": "#2dd4bf", "No Promotion": "#64748b"},
        )
        fig_ctx.update_layout(
            height=430,
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(8,31,35,.78)",
        )
        st.plotly_chart(fig_ctx, use_container_width=True)

    dow_df = raw.copy()
    dow_df["day_name"] = dow_df["date"].dt.day_name()
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow_agg = dow_df.groupby("day_name", as_index=False)["quantity_sold"].mean()
    dow_agg["day_name"] = pd.Categorical(dow_agg["day_name"], categories=day_order, ordered=True)
    dow_agg = dow_agg.sort_values("day_name")

    fig_dow = px.line(
        dow_agg,
        x="day_name",
        y="quantity_sold",
        markers=True,
        title="Day-of-Week Seasonality Pattern",
        labels={"day_name": "Day of Week", "quantity_sold": "Mean Qty Sold"},
    )
    fig_dow.update_traces(line_color="#fbbf24", line_width=2.8)
    fig_dow.update_layout(
        height=320,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(8,31,35,.78)",
    )
    st.plotly_chart(fig_dow, use_container_width=True)
    st.dataframe(menu_agg.round(2), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# TAB 3: Model Benchmark & LSTM Reproducibility
# ---------------------------------------------------------------------------
with tab_model:
    pred_path = out_file("backtest_predictions.csv")
    if not pred_path.exists():
        st.info("Click 'Re-run Full Benchmark & Ledger' in the sidebar to generate model evaluation results.")
    else:
        predictions = load_csv(pred_path)
        scores = compute_horizon_summary(predictions, selected_horizon)
        best_row = scores.iloc[0]
        best_model_name = str(best_row["model"])

        ma_rows = scores[scores["model"] == "MovingAverage28"]
        ma_rmse = float(ma_rows.iloc[0]["rmse_mean"]) if not ma_rows.empty else float(best_row["rmse_mean"])
        imp_vs_ma = 100.0 * (ma_rmse - float(best_row["rmse_mean"])) / max(ma_rmse, 1e-6)

        lstm_rows = scores[scores["model"] == "EventAwareLSTM"]
        sarima_rows = scores[scores["model"] == "SARIMA"]

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Best Model", best_model_name)
        m2.metric("Best RMSE (3-Fold)", f"{best_row['rmse_mean']:.2f}")
        m3.metric("Best WAPE", f"{best_row['wape_mean']:.2f}%")
        m4.metric("Gain vs MA-28", f"{imp_vs_ma:+.2f}%")
        m5.metric(
            "EventAwareLSTM RMSE",
            f"{lstm_rows.iloc[0]['rmse_mean']:.2f}" if not lstm_rows.empty else "N/A",
        )

        # Actual vs Predicted (Fold 3) comparing top models
        last_fold = int(predictions["fold"].max())
        compare_models = [m for m in ["EventAwareLSTM", "EventAwareHGBR", "SARIMA", "MovingAverage28"] if m in scores["model"].values]
        f3 = predictions[
            (predictions["fold"] == last_fold)
            & (predictions["horizon_day"] <= selected_horizon)
            & (predictions["model"].isin(compare_models))
        ]
        agg_actual = (
            f3[f3["model"] == compare_models[0]]
            .groupby("date", as_index=False)["quantity_sold"]
            .sum()
        )
        fig_tr = go.Figure()
        fig_tr.add_trace(
            go.Scatter(
                x=agg_actual["date"],
                y=agg_actual["quantity_sold"],
                name="Actual Demand",
                mode="lines+markers",
                line={"color": "#ffffff", "width": 2.6},
            )
        )
        for mname in compare_models:
            msub = f3[f3["model"] == mname].groupby("date", as_index=False)["prediction"].sum()
            fig_tr.add_trace(
                go.Scatter(
                    x=msub["date"],
                    y=msub["prediction"],
                    name=mname,
                    mode="lines+markers",
                    line={"color": MODEL_COLORS.get(mname, "#94a3b8"), "width": 2.0},
                )
            )
        fig_tr.update_layout(
            title=f"Actual vs Predicted Total Demand — Fold {last_fold} ({selected_horizon}-Day Horizon)",
            xaxis_title="Date",
            yaxis_title="Total Quantity Sold",
            height=390,
            template="plotly_dark",
            hovermode="x unified",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(8,31,35,.78)",
        )
        st.plotly_chart(fig_tr, use_container_width=True)

        c_bar, c_loss = st.columns(2)
        with c_bar:
            bar_colors = [MODEL_COLORS.get(m, "#94a3b8") for m in scores["model"]]
            fig_rmse = go.Figure(
                go.Bar(
                    x=scores["model"],
                    y=scores["rmse_mean"],
                    error_y={"type": "data", "array": scores["rmse_std"].fillna(0.0), "visible": True},
                    marker_color=bar_colors,
                    text=scores["rmse_mean"].round(2),
                    textposition="outside",
                )
            )
            fig_rmse.update_layout(
                title=f"3-Fold Mean RMSE (+/- Std) at Horizon {selected_horizon}d",
                xaxis_title="Model",
                yaxis_title="RMSE (lower is better)",
                height=390,
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(8,31,35,.78)",
            )
            st.plotly_chart(fig_rmse, use_container_width=True)

        with c_loss:
            hist_path = out_file("lstm_training_history.csv")
            if hist_path.exists():
                lhist = load_csv(hist_path)
                lavg = lhist.groupby("epoch", as_index=False).agg(
                    train_loss=("train_mse_norm", "mean"),
                    val_loss=("val_mse_norm", "mean"),
                )
                fig_loss = go.Figure()
                fig_loss.add_trace(
                    go.Scatter(x=lavg["epoch"], y=lavg["train_loss"], name="Train MSE (norm)", line={"color": "#2dd4bf", "width": 2.4})
                )
                fig_loss.add_trace(
                    go.Scatter(x=lavg["epoch"], y=lavg["val_loss"], name="Validation MSE (norm)", line={"color": "#fbbf24", "width": 2.4})
                )
                fig_loss.update_layout(
                    title="Event-Aware LSTM Learning Curve (Mean Across 3 Folds)",
                    xaxis_title="Epoch",
                    yaxis_title="Normalized MSE Loss",
                    height=390,
                    template="plotly_dark",
                    hovermode="x unified",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(8,31,35,.78)",
                )
                st.plotly_chart(fig_loss, use_container_width=True)
            else:
                st.info("LSTM training history not available.")

        st.subheader(f"Fold-Averaged Evaluation Table ({selected_horizon}-Day Horizon, {n_menus} Menus)")
        st.caption(
            "All models are evaluated on identical chronological rolling origins. Zero-actual demand days are excluded from MAPE denominator while retained in MAE, RMSE, sMAPE, and WAPE."
        )
        st.dataframe(scores.round(3), use_container_width=True, hide_index=True)

        fi_path = out_file("feature_importance.csv")
        if fi_path.exists():
            fi_df = load_csv(fi_path)
            fig_fi = px.bar(
                fi_df.head(10),
                x="importance_rmse_impact",
                y="feature",
                orientation="h",
                title="Event-Aware Feature Importance (Permutation RMSE Impact)",
                labels={"importance_rmse_impact": "RMSE Increase when Permuted", "feature": "Feature"},
            )
            fig_fi.update_traces(marker_color="#0f766e")
            fig_fi.update_layout(
                height=340,
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(8,31,35,.78)",
                yaxis={"categoryorder": "total ascending"},
            )
            st.plotly_chart(fig_fi, use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 4: Constraint-Aware Restock Decisions & Waste Impact
# ---------------------------------------------------------------------------
with tab_decision:
    pred_path = out_file("backtest_predictions.csv")
    bom_path = out_file("bom_normalized.csv")
    base_path = out_file("ingredient_inventory_baseline.csv")

    if not (pred_path.exists() and bom_path.exists() and base_path.exists()):
        st.info("Run the benchmark pipeline first to generate inventory decisions.")
    else:
        predictions = load_csv(pred_path)
        bom = load_csv(bom_path)
        hist_stats = load_csv(base_path)
        scores = compute_horizon_summary(predictions, selected_horizon)
        avail_models = scores["model"].tolist()

        chosen_model = st.selectbox(
            "Decision Forecast Model",
            options=avail_models,
            index=0,
            help="Defaults to the lowest-RMSE model for the selected horizon.",
        )

        last_fold = int(predictions["fold"].max())
        decisions_live = run_constraint_aware_decisions(
            predictions=predictions,
            bom=bom,
            hist_ing_stats=hist_stats,
            model_name=chosen_model,
            horizon_days=selected_horizon,
            policy=active_policy,
            fold=last_fold,
        )

        n_restock = int(decisions_live["need_restock"].sum())
        n_safe = int((~decisions_live["need_restock"]).sum())
        n_capped = int((decisions_live["decision_status"] == "CAPPED_PERISHABLE").sum())

        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Normalized Ingredients", len(decisions_live))
        d2.metric("RESTOCK Triggered", n_restock)
        d3.metric("NO_RESTOCK (Safe)", n_safe)
        d4.metric("Perishability-Capped", n_capped)

        top_orders = decisions_live[decisions_live["order_qty"] > 0].head(15)
        if not top_orders.empty:
            fig_dec = px.bar(
                top_orders,
                x="order_qty",
                y="ingredient",
                color="decision_status",
                orientation="h",
                title=f"Top Restock Priorities ({chosen_model}, {selected_horizon}d Horizon)",
                labels={"order_qty": "Recommended Order Qty", "ingredient": "Ingredient", "decision_status": "Decision Status"},
                color_discrete_map={"RESTOCK": "#2dd4bf", "CAPPED_PERISHABLE": "#fbbf24"},
            )
            fig_dec.update_layout(
                height=460,
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(8,31,35,.78)",
                yaxis={"categoryorder": "total ascending"},
            )
            st.plotly_chart(fig_dec, use_container_width=True)

        display_cols = [
            "prediction_id",
            "ingredient",
            "perishability_tier",
            "shelf_life_days",
            "moq_units",
            "lead_time_days",
            "available_stock",
            "safety_stock",
            "reorder_point",
            "required_qty_horizon",
            "order_qty",
            "decision_status",
            "constraint_note",
        ]
        st.dataframe(decisions_live[display_cols].round(2), use_container_width=True, hide_index=True)

        st.download_button(
            label="Download Restock Decisions (CSV)",
            data=decisions_live.to_csv(index=False).encode("utf-8"),
            file_name=f"veristock_restock_{chosen_model}_{selected_horizon}d.csv",
            mime="text/csv",
        )

        # Operational Impact Comparison (Food Waste & Stockouts across Models)
        impact_path = out_file("inventory_impact_comparison.csv")
        if impact_path.exists():
            st.markdown("---")
            st.subheader("Operational Impact Replay: Food Waste, Stockouts & Fill Rate Across Models")
            impact_df = load_csv(impact_path)
            st.caption(
                "All models start from the identical model-independent initial stock and replay actual Fold-3 daily ingredient demand under FIFO batch aging."
            )
            fig_imp = px.bar(
                impact_df,
                x="model",
                y=["stockout_units", "spoilage_waste_units"],
                barmode="group",
                title="Stockout Units vs Spoilage Food Waste by Forecasting Model",
                labels={"value": "Ingredient Index Units", "model": "Model", "variable": "Loss Type"},
                color_discrete_map={"stockout_units": "#fb7185", "spoilage_waste_units": "#fbbf24"},
            )
            fig_imp.update_layout(
                height=360,
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(8,31,35,.78)",
            )
            st.plotly_chart(fig_imp, use_container_width=True)
            st.dataframe(impact_df.round(2), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# TAB 5: Blockchain & Tamper-Evident Audit Ledger
# ---------------------------------------------------------------------------
with tab_ledger:
    ledger_path = out_file("decision_ledger.json")
    bench_path = out_file("system_benchmark.json")

    if not ledger_path.exists():
        st.info("Run the benchmark pipeline first to generate the cryptographic decision ledger.")
    else:
        ledger_doc = load_json(ledger_path)
        check = verify_ledger_data(ledger_doc)
        bench = load_json(bench_path) if bench_path.exists() else {}
        lperf = bench.get("ledger_performance", {})

        l1, l2, l3, l4 = st.columns(4)
        l1.metric("Chain Integrity", "VALID" if check["valid"] else "BROKEN")
        l2.metric("Blocks Recorded", check["block_count"])
        l3.metric("Ledger Throughput", f"{lperf.get('local_throughput_tps', 0):,.0f} tx/s")
        l4.metric("Verify Latency", f"{lperf.get('ledger_verify_ms', 0):.2f} ms")

        if check["valid"]:
            st.success(f"{check['reason']} | Merkle Root: `{ledger_doc.get('merkle_root', '')[:24]}...`")
        else:
            st.error(check["reason"])

        # Interactive Tamper Detection Test
        st.markdown("### Live Tamper-Detection Simulator")
        t_col1, t_col2 = st.columns([1, 2])
        with t_col1:
            tamper_idx = st.number_input(
                "Target Block Index to Tamper",
                min_value=0,
                max_value=max(0, ledger_doc.get("block_count", 1) - 1),
                value=0,
                step=1,
            )
            run_tamper_btn = st.button("Simulate Tampering (+500 order_qty)", type="secondary")
        with t_col2:
            if run_tamper_btn:
                _, t_res = simulate_tamper(ledger_doc, int(tamper_idx), field="order_qty", delta=500.0)
                st.error(
                    f"TAMPER DETECTED! Valid={t_res['valid']} | Broken Block=#{t_res['broken_index']} | Reason: {t_res['reason']}"
                )
            else:
                st.info(
                    "Click the button to mutate `order_qty` inside an in-memory copy of the selected block and verify immediate cryptographic hash-chain detection."
                )

        # Synchronized live preview notice when horizon differs from persisted 30d run
        blocks = ledger_doc.get("blocks", [])
        rows_view = [
            {
                "index": b["index"],
                "timestamp_utc": b["timestamp_utc"],
                "ingredient": b["payload"].get("ingredient"),
                "status": b["payload"].get("decision_status"),
                "order_qty": b["payload"].get("order_qty"),
                "shelf_life_d": b["payload"].get("shelf_life_days"),
                "previous_hash": b["previous_hash"][:14] + "...",
                "block_hash": b["hash"][:14] + "...",
            }
            for b in blocks
        ]
        st.dataframe(pd.DataFrame(rows_view), use_container_width=True, hide_index=True)

        with st.expander("Inspect Raw Block JSON Payload"):
            inspect_idx = st.slider("Select Block Index", 0, max(0, len(blocks) - 1), 0)
            if blocks:
                st.json(blocks[inspect_idx])

        st.download_button(
            label="Download Verified Ledger (JSON)",
            data=json.dumps(ledger_doc, indent=2).encode("utf-8"),
            file_name=f"veristock_ledger_{ledger_doc.get('run_id', 'latest')}.json",
            mime="application/json",
        )

        if bench:
            st.markdown("### System End-to-End Latency & EVM Sync Status")
            st.json(
                {
                    "preprocessing_ms": bench.get("preprocessing_ms"),
                    "model_avg_fold_latency_ms": bench.get("model_avg_fold_latency_ms"),
                    "decision_engine_and_replay_ms": bench.get("decision_engine_and_replay_ms"),
                    "ledger_performance": bench.get("ledger_performance"),
                    "operational_non_training_cycle_ms": bench.get("operational_non_training_cycle_ms"),
                    "evm_sync": bench.get("evm_sync"),
                }
            )

# ---------------------------------------------------------------------------
# TAB 6: Methodology & Smart Contract Spec
# ---------------------------------------------------------------------------
with tab_method:
    st.subheader("Design Science Research (DSR) Architecture & Reproducibility")
    lstm_cfg = LSTMConfig()
    st.markdown(
        f"""
1. **Leakage-Free Preprocessing:** Raw POS transactions are aggregated into a balanced daily menu panel. Price forward-filling never peeks across rolling fold boundaries.
2. **Fair Event-Aware Forecasting Benchmark:** Five models (`EventAwareLSTM`, `EventAwareHGBR`, `SARIMA(1,0,1)(1,0,0,7)`, `MovingAverage28`, `SeasonalNaive7`) are evaluated across **3 chronological rolling origins**. Both `EventAwareLSTM` and `EventAwareHGBR` receive identical target-day contextual covariates (price ratio, promotion, special event, weather, calendar).
3. **Reproducible LSTM Architecture:** `{lstm_cfg.num_layers}`-layer PyTorch LSTM (`hidden_size={lstm_cfg.hidden_size}`, `dropout={lstm_cfg.dropout}`, `lookback={lstm_cfg.lookback_days}d`, learned menu embedding `dim={lstm_cfg.embedding_dim}`), fused with target-day covariates via a 2-layer MLP head. Trained with `Adam(lr={lstm_cfg.learning_rate}, weight_decay={lstm_cfg.weight_decay})`, `batch_size={lstm_cfg.batch_size}`, chronological `80/20` train/validation split, gradient clipping (`{lstm_cfg.grad_clip_norm}`), and early stopping (`patience={lstm_cfg.early_stopping_patience}`).
4. **Constraint-Aware Inventory Decision Engine:** Incorporates lead-time variability in safety stock $SS = z \\sqrt{{L \\sigma_d^2 + \\bar{{d}}^2 \\sigma_L^2}}$, Reorder Point $ROP = \\bar{{d}} L + SS$, **ingredient perishability shelf-life caps**, and **supplier MOQ**.
5. **Smart Contract & Cryptographic Ledger:** Off-chain POS/ERP tables remain private; only compact `DecisionRecord` structs and SHA-256 hashes (with role-based access control via `onlyAuthorized` in `contracts/DecisionLogger.sol`) are committed for immutable auditability.
"""
    )

    sol_path = PROJECT_ROOT / "contracts" / "DecisionLogger.sol"
    if sol_path.exists():
        with st.expander("View Solidity Smart Contract (contracts/DecisionLogger.sol)"):
            st.code(sol_path.read_text(encoding="utf-8"), language="solidity")
