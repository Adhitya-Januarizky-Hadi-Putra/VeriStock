from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .blockchain_ledger import build_decision_ledger, simulate_tamper
from .config import DEFAULT_DATA_PATH, DEFAULT_OUTPUT_DIR, ExperimentConfig
from .data_pipeline import (
    build_daily_panel,
    compute_dataset_profile,
    extract_normalized_bom,
    load_raw_transactions,
    validate_dataset,
)
from .decision_engine import (
    compute_historical_ingredient_stats,
    evaluate_operational_impact_across_models,
    run_constraint_aware_decisions,
)
from .evm_logger import EvmConfig, sync_decisions_to_evm
from .forecasting import HAS_TORCH, run_rolling_benchmark


def run_full_pipeline(
    input_path: Path = DEFAULT_DATA_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    cfg: ExperimentConfig | None = None,
) -> dict[str, Any]:
    """Run the complete VeriStock pipeline end-to-end with latency instrumentation."""
    cfg = cfg or ExperimentConfig()
    output_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()

    # 1. Load, validate, and preprocess
    t0 = time.perf_counter()
    raw = load_raw_transactions(input_path)
    errors = validate_dataset(raw)
    if errors:
        raise ValueError("Dataset validation failed: " + "; ".join(errors))

    daily = build_daily_panel(raw)
    bom = extract_normalized_bom(raw)
    profile = compute_dataset_profile(raw, daily, bom)
    preprocessing_ms = (time.perf_counter() - t0) * 1000.0

    # Save EDA artifacts
    daily.to_csv(output_dir / "daily_menu_panel.csv", index=False)
    bom.to_csv(output_dir / "bom_normalized.csv", index=False)
    pd.DataFrame(list(profile.items()), columns=["metric", "value"]).to_csv(
        output_dir / "dataset_profile.csv", index=False
    )

    menu_eda = (
        raw.groupby(["menu_item_name", "meal_type"], as_index=False)
        .agg(
            total_qty=("quantity_sold", "sum"),
            avg_qty=("quantity_sold", "mean"),
            std_qty=("quantity_sold", "std"),
            avg_price=("actual_selling_price", "mean"),
            avg_cost=("typical_ingredient_cost", "mean"),
            promo_rate=("has_promotion", lambda s: float(s.astype(str).str.lower().isin({"true", "1"}).mean())),
            restaurants=("restaurant_id", "nunique"),
        )
        .sort_values("total_qty", ascending=False)
    )
    menu_eda["gross_margin_pct"] = (
        100.0 * (menu_eda["avg_price"] - menu_eda["avg_cost"]) / menu_eda["avg_price"].replace(0, 1.0)
    )
    menu_eda.to_csv(output_dir / "eda_menu_summary.csv", index=False)

    # 2. Fair rolling-origin forecasting benchmark (LSTM, HGBR, SARIMA, MA28, SNaive7)
    t1 = time.perf_counter()
    fc = run_rolling_benchmark(daily, cfg)
    forecasting_ms = (time.perf_counter() - t1) * 1000.0

    predictions = fc["predictions"]
    by_fold = fc["by_fold"]
    summary = fc["summary"]
    lstm_history = fc["lstm_history"]
    feature_importance = fc["feature_importance"]
    horizon_used = fc["horizon_days"]

    predictions.to_csv(output_dir / "backtest_predictions.csv", index=False)
    by_fold.to_csv(output_dir / "backtest_by_fold.csv", index=False)
    summary.to_csv(output_dir / "backtest_summary.csv", index=False)
    if not lstm_history.empty:
        lstm_history.to_csv(output_dir / "lstm_training_history.csv", index=False)
    if not feature_importance.empty:
        feature_importance.to_csv(output_dir / "feature_importance.csv", index=False)

    # 3. Constraint-aware decision engine + operational impact replay across models
    t2 = time.perf_counter()
    last_fold = int(by_fold["fold"].max())
    fold_origin_str = str(by_fold[by_fold["fold"] == last_fold]["origin"].iloc[0])
    cutoff_date = pd.Timestamp(fold_origin_str)

    hist_ing_stats = compute_historical_ingredient_stats(daily, bom, cutoff_date)
    hist_ing_stats.to_csv(output_dir / "ingredient_inventory_baseline.csv", index=False)

    best_model = str(summary.iloc[0]["model"])
    decisions = run_constraint_aware_decisions(
        predictions=predictions,
        bom=bom,
        hist_ing_stats=hist_ing_stats,
        model_name=best_model,
        horizon_days=horizon_used,
        policy=cfg.inventory,
        fold=last_fold,
    )
    decisions.to_csv(output_dir / "restock_decisions.csv", index=False)

    impact_df = evaluate_operational_impact_across_models(
        predictions=predictions,
        bom=bom,
        hist_ing_stats=hist_ing_stats,
        policy=cfg.inventory,
        horizon_days=horizon_used,
        fold=last_fold,
    )
    impact_df.to_csv(output_dir / "inventory_impact_comparison.csv", index=False)
    decision_ms = (time.perf_counter() - t2) * 1000.0

    # 4. Optional EVM smart contract sync + Tamper-evident cryptographic ledger
    evm_cfg = EvmConfig.from_env()
    evm_receipts, evm_meta = sync_decisions_to_evm(decisions, evm_cfg)
    onchain_lookup = {r["ingredient"]: r for r in evm_receipts}
    if evm_receipts:
        pd.DataFrame(evm_receipts).to_csv(output_dir / "evm_receipts.csv", index=False)

    dataset_sha256 = hashlib.sha256(input_path.read_bytes()).hexdigest()
    run_id = datetime.now(timezone.utc).strftime("RUN-%Y%m%dT%H%M%SZ")

    ledger_doc, ledger_perf = build_decision_ledger(
        decisions,
        run_id=run_id,
        dataset_sha256=dataset_sha256,
        include_no_restock=True,
        onchain_lookup=onchain_lookup,
    )
    ledger_path = output_dir / "decision_ledger.json"
    ledger_path.write_text(json.dumps(ledger_doc, indent=2), encoding="utf-8")

    # Automated tamper-detection self-test (verifies security claim empirically)
    _, tamper_check = simulate_tamper(ledger_doc, block_index=0, field="order_qty", delta=250.0)

    total_e2e_ms = (time.perf_counter() - t_start) * 1000.0

    # Inference-only latency (operational daily cycle without retraining)
    op_cycle_ms = round(
        preprocessing_ms + decision_ms + ledger_perf["ledger_build_ms"] + ledger_perf["ledger_verify_ms"],
        2,
    )

    benchmark = {
        "run_id": run_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "preprocessing_ms": round(preprocessing_ms, 2),
        "forecasting_full_backtest_ms": round(forecasting_ms, 2),
        "model_avg_fold_latency_ms": fc["model_timings_ms"],
        "decision_engine_and_replay_ms": round(decision_ms, 2),
        "ledger_performance": ledger_perf,
        "tamper_detection_test": {
            "tampered_block_index": 0,
            "detected": not tamper_check["valid"],
            "detection_reason": tamper_check["reason"],
        },
        "evm_sync": evm_meta,
        "operational_non_training_cycle_ms": op_cycle_ms,
        "end_to_end_pipeline_ms": round(total_e2e_ms, 2),
    }
    (output_dir / "system_benchmark.json").write_text(
        json.dumps(benchmark, indent=2), encoding="utf-8"
    )

    manifest = {
        "app": "VeriStock",
        "version": "2.0.0",
        "run_id": run_id,
        "generated_at_utc": benchmark["generated_at_utc"],
        "input_file": str(input_path.name),
        "dataset_sha256": dataset_sha256,
        "dataset_profile": profile,
        "config": asdict(cfg),
        "horizon_days_used": horizon_used,
        "pytorch_available": HAS_TORCH,
        "best_model": best_model,
        "best_rmse": round(float(summary.iloc[0]["rmse_mean"]), 4),
        "restock_count": int(decisions["need_restock"].sum()),
        "no_restock_count": int((~decisions["need_restock"]).sum()),
        "capped_perishable_count": int((decisions["decision_status"] == "CAPPED_PERISHABLE").sum()),
        "ledger_blocks": ledger_doc["block_count"],
        "ledger_merkle_root": ledger_doc["merkle_root"],
        "ledger_sha256": hashlib.sha256(ledger_path.read_bytes()).hexdigest(),
    }
    (output_dir / "experiment_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    return {
        "manifest": manifest,
        "summary": summary,
        "impact": impact_df,
        "decisions": decisions,
        "benchmark": benchmark,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VeriStock Forecasting & Decision Pipeline")
    parser.add_argument("--input", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--horizon", type=int, default=28, choices=range(7, 31), metavar="7..30")
    args = parser.parse_args()

    cfg = ExperimentConfig(horizon_days=args.horizon)
    res = run_full_pipeline(args.input, args.out, cfg)
    print("\n=== FORECAST BENCHMARK SUMMARY ===")
    print(res["summary"].to_string(index=False))
    print("\n=== INVENTORY OPERATIONAL IMPACT ===")
    print(res["impact"].to_string(index=False))
    print("\n=== SYSTEM LATENCY & LEDGER ===")
    print(json.dumps(res["benchmark"], indent=2))


if __name__ == "__main__":
    main()
