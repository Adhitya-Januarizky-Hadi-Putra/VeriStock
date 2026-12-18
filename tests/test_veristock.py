from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.blockchain_ledger import build_decision_ledger, simulate_tamper, verify_ledger_data
from src.config import DEFAULT_DATA_PATH, DEFAULT_OUTPUT_DIR, InventoryPolicyConfig
from src.data_pipeline import (
    build_daily_panel,
    extract_normalized_bom,
    load_raw_transactions,
    normalize_ingredient_name,
    validate_dataset,
)
from src.decision_engine import (
    compute_historical_ingredient_stats,
    run_constraint_aware_decisions,
)
from src.forecasting import build_feature_frame, compute_metrics


def test_dataset_validation_rejects_bad_inputs() -> None:
    empty_errors = validate_dataset(pd.DataFrame())
    assert any("zero rows" in e.lower() for e in empty_errors)

    bad_df = pd.DataFrame({"date": ["2024-01-01"], "quantity_sold": [-5]})
    errs = validate_dataset(bad_df)
    assert any("missing required columns" in e.lower() for e in errs)
    assert any("negative" in e.lower() for e in errs)


def test_menu_isolated_rolling_features_no_cross_menu_leakage() -> None:
    dates = pd.date_range("2024-01-01", periods=35, freq="D")
    df = pd.DataFrame(
        {
            "date": list(dates) * 2,
            "menu_item_name": ["MenuA"] * 35 + ["MenuB"] * 35,
            "quantity_sold": [100.0] * 35 + [10.0] * 35,
            "actual_selling_price": [20.0] * 35 + [5.0] * 35,
            "promotion_flag": [0.0] * 70,
            "event_flag": [0.0] * 70,
            "weather_code": [0.0] * 70,
        }
    )
    feat = build_feature_frame(df, {"MenuA": 20.0, "MenuB": 5.0})
    menu_b = feat[feat["menu_item_name"] == "MenuB"].sort_values("date")
    # First 7 rows of MenuB MUST have NaN roll_7 (never leaking MenuA's 100.0!)
    assert menu_b["roll_7"].iloc[:7].isna().all()
    assert np.isclose(menu_b["roll_7"].iloc[7], 10.0)


def test_zero_actual_mape_handling() -> None:
    y_true = np.array([0.0, 100.0, 200.0])
    y_pred = np.array([10.0, 110.0, 180.0])
    m = compute_metrics(y_true, y_pred)
    # Only non-zero actuals (100 and 200) contribute to MAPE -> (10% + 10%)/2 = 10%
    assert np.isclose(m["mape_pct"], 10.0)
    assert np.isfinite(m["smape_pct"])
    assert np.isfinite(m["wape_pct"])


def test_ingredient_normalization_merges_plurals() -> None:
    assert normalize_ingredient_name("Eggs") == "egg"
    assert normalize_ingredient_name("soft-boiled eggs") == "egg"
    assert normalize_ingredient_name("  Anchovies ") == "anchovy"


def test_constraint_aware_decision_engine_mix_and_perishability() -> None:
    raw = load_raw_transactions(DEFAULT_DATA_PATH)
    daily = build_daily_panel(raw)
    bom = extract_normalized_bom(raw)
    preds = pd.read_csv(DEFAULT_OUTPUT_DIR / "backtest_predictions.csv", parse_dates=["date"])
    hist_stats = compute_historical_ingredient_stats(daily, bom, pd.Timestamp("2024-12-02"))

    decisions = run_constraint_aware_decisions(
        predictions=preds,
        bom=bom,
        hist_ing_stats=hist_stats,
        model_name="EventAwareHGBR",
        horizon_days=28,
        policy=InventoryPolicyConfig(),
        fold=3,
    )
    # Must produce BOTH restock and no-restock decisions (fixes always-True bug)
    assert decisions["need_restock"].any()
    assert (~decisions["need_restock"]).any()
    # Perishability cap must never allow order_qty > max_perishable_order for capped items
    capped = decisions[decisions["decision_status"] == "CAPPED_PERISHABLE"]
    assert not capped.empty
    assert (capped["order_qty"] <= capped["max_perishable_order"] + 0.05).all()


def test_ledger_integrity_and_tamper_detection() -> None:
    sample = pd.DataFrame(
        [
            {"ingredient": "chicken", "order_qty": 120.0, "need_restock": True, "decision_status": "RESTOCK"},
            {"ingredient": "rice", "order_qty": 0.0, "need_restock": False, "decision_status": "NO_RESTOCK"},
        ]
    )
    ledger, perf = build_decision_ledger(
        sample, run_id="TEST-RUN", dataset_sha256="abc123", include_no_restock=True
    )
    assert perf["verified"] is True
    assert verify_ledger_data(ledger)["valid"] is True

    _, tampered_check = simulate_tamper(ledger, block_index=0, field="order_qty", delta=999.0)
    assert tampered_check["valid"] is False
    assert tampered_check["broken_index"] == 0


def test_streamlit_app_smoke() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 6
