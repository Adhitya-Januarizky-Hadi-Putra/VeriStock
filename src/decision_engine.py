from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import pandas as pd

from .config import InventoryPolicyConfig


def _deterministic_cover_days(ingredient: str, shelf_life_days: int) -> float:
    """Generate a reproducible, model-independent initial stock cover (in days).

    Produces realistic restaurant warehouse variety: some ingredients are below ROP
    (requiring restock) while others have adequate stock (NO_RESTOCK).
    """
    digest = int(hashlib.sha256(ingredient.encode("utf-8")).hexdigest()[:8], 16)
    frac = (digest % 1000) / 1000.0
    # Range from 1.2 days to min(8.5, shelf_life * 1.1) days
    max_cover = min(8.5, max(3.5, shelf_life_days * 1.05))
    return round(1.2 + frac * (max_cover - 1.2), 2)


def compute_historical_ingredient_stats(
    daily: pd.DataFrame, bom: pd.DataFrame, cutoff_date: pd.Timestamp
) -> pd.DataFrame:
    """Compute historical daily ingredient demand mean, std, and independent initial stock."""
    hist = daily[daily["date"] <= cutoff_date].copy()
    merged = hist[["date", "menu_item_name", "quantity_sold"]].merge(
        bom[
            [
                "menu_item_name",
                "ingredient",
                "bom_ratio",
                "unit_cost_est",
                "perishability_tier",
                "shelf_life_days",
                "moq_units",
                "lead_time_days",
                "lead_time_std_days",
            ]
        ],
        on="menu_item_name",
        how="inner",
    )
    merged["ing_daily_demand"] = merged["quantity_sold"] * merged["bom_ratio"]
    ing_daily = merged.groupby(["date", "ingredient"], as_index=False)["ing_daily_demand"].sum()

    stats = (
        ing_daily.groupby("ingredient", as_index=False)
        .agg(
            hist_daily_mean=("ing_daily_demand", "mean"),
            hist_daily_std=("ing_daily_demand", "std"),
        )
    )
    stats["hist_daily_std"] = stats["hist_daily_std"].fillna(0.0)

    meta = (
        bom.groupby("ingredient", as_index=False)
        .agg(
            unit_cost_est=("unit_cost_est", "mean"),
            perishability_tier=("perishability_tier", "first"),
            shelf_life_days=("shelf_life_days", "min"),
            moq_units=("moq_units", "first"),
            lead_time_days=("lead_time_days", "first"),
            lead_time_std_days=("lead_time_std_days", "first"),
        )
    )

    out = stats.merge(meta, on="ingredient", how="inner")
    out["initial_stock_cover_days"] = out.apply(
        lambda r: _deterministic_cover_days(r["ingredient"], int(r["shelf_life_days"])), axis=1
    )
    # Initial stock is strictly independent of any forecast model!
    out["available_stock"] = out["hist_daily_mean"] * out["initial_stock_cover_days"]
    return out


def run_constraint_aware_decisions(
    predictions: pd.DataFrame,
    bom: pd.DataFrame,
    hist_ing_stats: pd.DataFrame,
    model_name: str,
    horizon_days: int,
    policy: InventoryPolicyConfig,
    fold: int = 3,
) -> pd.DataFrame:
    """Translate menu demand forecasts into constraint-aware ingredient restock decisions.

    Handles:
    1. Lead-time & demand variability via statistical Safety Stock & Reorder Point (ROP)
    2. Perishability constraint (shelf-life cap preventing spoilage over-ordering)
    3. Supplier Minimum Order Quantity (MOQ) enforcement & conflict flagging
    """
    sub = predictions[
        (predictions["fold"] == fold)
        & (predictions["model"] == model_name)
        & (predictions["horizon_day"] <= horizon_days)
    ].copy()

    menu_forecast = sub.groupby("menu_item_name", as_index=False)["prediction"].sum()
    mat = menu_forecast.merge(bom[["menu_item_name", "ingredient", "bom_ratio"]], on="menu_item_name", how="inner")
    mat["required_qty_horizon"] = mat["prediction"] * mat["bom_ratio"]
    ing_req = mat.groupby("ingredient", as_index=False)["required_qty_horizon"].sum()

    df = hist_ing_stats.merge(ing_req, on="ingredient", how="inner").copy()
    df["pred_daily_mean"] = df["required_qty_horizon"] / max(1, horizon_days)

    # Statistical Safety Stock accounting for BOTH demand std and lead-time variability:
    # SS = z * sqrt(L * sigma_d^2 + d_bar^2 * sigma_L^2)
    z = policy.service_level_z
    lt = df["lead_time_days"]
    lt_std = df["lead_time_std_days"] * (policy.lead_time_std_days / 0.5)
    df["safety_stock"] = z * np.sqrt(
        lt * (df["hist_daily_std"] ** 2) + (df["pred_daily_mean"] ** 2) * (lt_std ** 2)
    )
    df["reorder_point"] = (df["pred_daily_mean"] * lt) + df["safety_stock"]

    # Order-up-to target covers the planning cycle bounded by shelf life when perishable
    effective_cycle_days = np.minimum(horizon_days, df["shelf_life_days"]) if policy.enforce_shelf_life_cap else horizon_days
    df["effective_cycle_days"] = effective_cycle_days
    df["target_stock_level"] = (df["pred_daily_mean"] * effective_cycle_days) + df["safety_stock"]

    # Trigger restock only when stock <= ROP OR stock cannot cover the effective cycle demand
    df["need_restock"] = (df["available_stock"] <= df["reorder_point"]) | (
        df["available_stock"] < (df["pred_daily_mean"] * np.minimum(lt + 1.0, effective_cycle_days))
    )

    raw_order = np.where(
        df["need_restock"],
        np.maximum(0.0, df["target_stock_level"] - df["available_stock"]),
        0.0,
    )
    df["raw_order_qty"] = raw_order

    # Shelf-life maximum usable intake = predicted demand during (shelf_life + lead_time) minus on-hand stock
    max_shelf_order = np.maximum(
        0.0, (df["pred_daily_mean"] * (df["shelf_life_days"] + lt)) - df["available_stock"]
    )
    df["max_perishable_order"] = max_shelf_order

    # Apply MOQ and Perishability constraints
    final_orders: list[float] = []
    statuses: list[str] = []
    constraint_notes: list[str] = []

    for idx, row in df.iterrows():
        if not bool(row["need_restock"]) or float(row["raw_order_qty"]) <= 0.0:
            final_orders.append(0.0)
            statuses.append("NO_RESTOCK")
            constraint_notes.append("Stock above ROP")
            continue

        qty = float(row["raw_order_qty"])
        moq = float(row["moq_units"])
        cap = float(row["max_perishable_order"])
        note_parts: list[str] = []
        status = "RESTOCK"

        if policy.enforce_moq and qty < moq:
            qty = moq
            note_parts.append(f"Raised to MOQ ({moq:.0f})")

        if policy.enforce_shelf_life_cap and qty > cap:
            if policy.enforce_moq and cap < moq:
                # Perishability overrides MOQ to prevent guaranteed spoilage; flag for split delivery
                qty = max(0.0, cap)
                status = "CAPPED_PERISHABLE"
                note_parts.append(f"Capped at shelf-life ({int(row['shelf_life_days'])}d); negotiate split MOQ")
            else:
                qty = max(0.0, cap)
                status = "CAPPED_PERISHABLE"
                note_parts.append(f"Capped at shelf-life ({int(row['shelf_life_days'])}d)")

        final_orders.append(round(qty, 2))
        statuses.append(status)
        constraint_notes.append("; ".join(note_parts) if note_parts else "Standard ROP order")

    df["order_qty"] = final_orders
    df["decision_status"] = statuses
    df["constraint_note"] = constraint_notes
    df["model"] = model_name
    df["horizon_days"] = horizon_days
    df["prediction_id"] = [f"PRED-F{fold}-H{horizon_days}-{i+1:03d}" for i in range(len(df))]
    df["evidence_label"] = "CONSTRAINT_AWARE_SIMULATION"

    # Canonical SHA-256 hash of each decision record
    hash_fields = [
        "prediction_id",
        "ingredient",
        "required_qty_horizon",
        "available_stock",
        "safety_stock",
        "reorder_point",
        "order_qty",
        "shelf_life_days",
        "moq_units",
        "decision_status",
        "model",
        "horizon_days",
    ]
    df["data_hash"] = df[hash_fields].apply(
        lambda r: hashlib.sha256(
            json.dumps(r.to_dict(), sort_keys=True, default=str).encode("utf-8")
        ).hexdigest(),
        axis=1,
    )

    return df.sort_values(["need_restock", "order_qty"], ascending=[False, False]).reset_index(drop=True)


def evaluate_operational_impact_across_models(
    predictions: pd.DataFrame,
    bom: pd.DataFrame,
    hist_ing_stats: pd.DataFrame,
    policy: InventoryPolicyConfig,
    horizon_days: int,
    fold: int = 3,
) -> pd.DataFrame:
    """Replay actual ingredient demand over the test window to measure stockouts, spoilage waste,
    fill rate, and estimated food waste reduction for EVERY forecasting model.

    All models start from the EXACT SAME independent initial stock so operational gains
    reflect true forecasting accuracy + perishability-aware replenishment.
    """
    fold_df = predictions[(predictions["fold"] == fold) & (predictions["horizon_day"] <= horizon_days)].copy()
    models = sorted(fold_df["model"].unique())

    # Actual daily ingredient demand over the evaluation horizon
    actual_menu = (
        fold_df[fold_df["model"] == models[0]][["date", "menu_item_name", "quantity_sold"]]
        .drop_duplicates()
    )
    actual_ing = (
        actual_menu.merge(bom[["menu_item_name", "ingredient", "bom_ratio"]], on="menu_item_name", how="inner")
    )
    actual_ing["actual_demand"] = actual_ing["quantity_sold"] * actual_ing["bom_ratio"]
    actual_daily_ing = (
        actual_ing.groupby(["date", "ingredient"], as_index=False)["actual_demand"].sum()
        .sort_values(["ingredient", "date"])
    )

    test_dates = sorted(actual_daily_ing["date"].unique())
    results: list[dict[str, Any]] = []

    for model_name in models:
        # Predicted daily ingredient demand for this model
        pred_menu = fold_df[fold_df["model"] == model_name][["date", "menu_item_name", "prediction"]]
        pred_ing = pred_menu.merge(bom[["menu_item_name", "ingredient", "bom_ratio"]], on="menu_item_name", how="inner")
        pred_ing["pred_demand"] = pred_ing["prediction"] * pred_ing["bom_ratio"]
        pred_daily_ing = pred_ing.groupby(["date", "ingredient"], as_index=False)["pred_demand"].sum()

        # Index lookups for fast daily simulation
        actual_map = {
            (r["ingredient"], r["date"]): float(r["actual_demand"])
            for _, r in actual_daily_ing.iterrows()
        }
        pred_map = {
            (r["ingredient"], r["date"]): float(r["pred_demand"])
            for _, r in pred_daily_ing.iterrows()
        }

        total_demand = 0.0
        total_fulfilled = 0.0
        total_stockout = 0.0
        total_spoilage = 0.0
        total_holding = 0.0
        total_orders_placed = 0
        total_cost = 0.0

        for _, meta in hist_ing_stats.iterrows():
            ing = meta["ingredient"]
            shelf_life = max(1, int(meta["shelf_life_days"]))
            lead_time = max(1, int(round(float(meta["lead_time_days"]))))
            moq = float(meta["moq_units"])
            unit_cost = float(meta["unit_cost_est"])
            hist_std = float(meta["hist_daily_std"])
            lt_std = float(meta["lead_time_std_days"])

            # FIFO inventory batches: list of [qty, remaining_shelf_life_days]
            batches: list[list[float]] = [[float(meta["available_stock"]), float(shelf_life)]]
            # Pending orders: list of [arrival_day_idx, qty]
            pipeline_orders: list[tuple[int, float]] = []

            for day_idx, dt in enumerate(test_dates):
                # 1. Receive arriving shipments
                arriving = [q for (arr_d, q) in pipeline_orders if arr_d == day_idx]
                pipeline_orders = [(arr_d, q) for (arr_d, q) in pipeline_orders if arr_d > day_idx]
                for q in arriving:
                    batches.append([q, float(shelf_life)])

                # 2. Fulfill actual demand using FIFO (oldest stock consumed first)
                demand = actual_map.get((ing, dt), 0.0)
                total_demand += demand
                rem = demand
                for b in batches:
                    if rem <= 0:
                        break
                    used = min(b[0], rem)
                    b[0] -= used
                    rem -= used
                fulfilled = demand - rem
                total_fulfilled += fulfilled
                total_stockout += rem

                # 3. Age inventory and record expired/spoiled food waste
                next_batches: list[list[float]] = []
                for qty_left, life_left in batches:
                    if qty_left <= 1e-6:
                        continue
                    new_life = life_left - 1.0
                    if new_life <= 0:
                        total_spoilage += qty_left
                    else:
                        next_batches.append([qty_left, new_life])
                batches = next_batches

                on_hand = sum(b[0] for b in batches)
                on_order = sum(q for _, q in pipeline_orders)
                total_holding += on_hand

                # 4. Decision engine check using this model's forward forecast
                look_end = min(len(test_dates), day_idx + max(lead_time + 2, min(7, shelf_life)))
                future_preds = [pred_map.get((ing, test_dates[k]), 0.0) for k in range(day_idx + 1, look_end)]
                pred_daily = float(np.mean(future_preds)) if future_preds else float(meta["hist_daily_mean"])

                ss = policy.service_level_z * np.sqrt(
                    lead_time * (hist_std ** 2) + (pred_daily ** 2) * (lt_std ** 2)
                )
                rop = pred_daily * lead_time + ss

                if (on_hand + on_order) <= rop:
                    # Review order covers lead_time + review window bounded by shelf life
                    cycle_days = min(shelf_life, lead_time + 3) if policy.enforce_shelf_life_cap else (lead_time + 3)
                    target = pred_daily * cycle_days + ss
                    order_qty = max(0.0, target - (on_hand + on_order))

                    if policy.enforce_moq and 0.0 < order_qty < moq:
                        order_qty = moq
                    if policy.enforce_shelf_life_cap:
                        max_usable = max(0.0, pred_daily * shelf_life - on_hand)
                        order_qty = min(order_qty, max_usable)

                    if order_qty > 1.0:
                        pipeline_orders.append((day_idx + lead_time, order_qty))
                        total_orders_placed += 1

            total_cost += (
                total_stockout * policy.stockout_cost_per_unit * max(0.5, unit_cost * 0.1)
                + total_spoilage * policy.spoilage_cost_per_unit * max(0.5, unit_cost * 0.1)
            )

        fill_rate = 100.0 * total_fulfilled / max(1.0, total_demand)
        spoilage_pct = 100.0 * total_spoilage / max(1.0, total_demand)
        stockout_pct = 100.0 * total_stockout / max(1.0, total_demand)

        # Standardized composite operational cost index
        composite_cost = (
            total_stockout * policy.stockout_cost_per_unit
            + total_spoilage * policy.spoilage_cost_per_unit
            + (total_holding / max(1, len(test_dates))) * policy.holding_cost_per_unit
        )

        results.append(
            {
                "model": model_name,
                "total_actual_demand": round(total_demand, 2),
                "fill_rate_pct": round(fill_rate, 2),
                "stockout_units": round(total_stockout, 2),
                "stockout_rate_pct": round(stockout_pct, 2),
                "spoilage_waste_units": round(total_spoilage, 2),
                "spoilage_rate_pct": round(spoilage_pct, 2),
                "avg_daily_inventory": round(total_holding / max(1, len(test_dates)), 2),
                "orders_placed": int(total_orders_placed),
                "composite_cost_index": round(composite_cost, 2),
            }
        )

    impact_df = pd.DataFrame(results).sort_values("composite_cost_index").reset_index(drop=True)

    # Compute relative food waste & total cost reduction vs MovingAverage28 baseline
    ma_row = impact_df[impact_df["model"] == "MovingAverage28"]
    if not ma_row.empty:
        base_waste = float(ma_row.iloc[0]["spoilage_waste_units"])
        base_stockout = float(ma_row.iloc[0]["stockout_units"])
        base_cost = float(ma_row.iloc[0]["composite_cost_index"])
        impact_df["waste_reduction_vs_ma_pct"] = impact_df["spoilage_waste_units"].apply(
            lambda w: round(100.0 * (base_waste - w) / base_waste, 2) if base_waste > 0 else 0.0
        )
        impact_df["stockout_reduction_vs_ma_pct"] = impact_df["stockout_units"].apply(
            lambda s: round(100.0 * (base_stockout - s) / base_stockout, 2) if base_stockout > 0 else 0.0
        )
        impact_df["cost_reduction_vs_ma_pct"] = impact_df["composite_cost_index"].apply(
            lambda c: round(100.0 * (base_cost - c) / base_cost, 2) if base_cost > 0 else 0.0
        )

    return impact_df
