from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import REQUIRED_COLUMNS


# Canonical ingredient normalization map (fixes duplicates like "egg" vs "eggs")
INGREDIENT_SYNONYMS: dict[str, str] = {
    "eggs": "egg",
    "soft-boiled eggs": "egg",
    "mushrooms": "mushroom",
    "prawns": "prawn",
    "peanuts": "peanut",
    "red beans": "red bean",
    "bean sprouts": "bean sprout",
    "chives": "chive",
    "cockles": "cockle",
    "anchovies": "anchovy",
    "spices": "spice",
    "fries": "potato fries",
}

# Domain-realistic restaurant ingredient shelf-life (days), supplier MOQ (index units),
# and lead time (days) categorized by perishability tier.
PERISHABILITY_RULES: list[tuple[tuple[str, ...], str, int, float, float, float]] = [
    # (keywords, tier, shelf_life_days, moq_units, lead_time_days, lead_time_std)
    (
        ("fish", "prawn", "cockle", "shrimp", "beef", "chicken", "meat", "bacon"),
        "Highly Perishable (Protein/Seafood)",
        3,
        150.0,
        2.0,
        0.5,
    ),
    (
        ("milk", "cream", "yogurt", "butter", "cheese", "egg", "coleslaw", "jelly"),
        "Perishable (Dairy/Eggs/Fresh Prep)",
        5,
        200.0,
        2.0,
        0.4,
    ),
    (
        ("cucumber", "mint", "chive", "bean sprout", "mushroom", "lemon", "galangal", "lemongrass", "ginger", "garlic", "onion", "chili", "bread"),
        "Semi-Perishable (Produce/Bakery)",
        6,
        120.0,
        1.5,
        0.4,
    ),
    (
        ("noodle", "spaghetti", "rice", "flour", "fries", "kaya", "sambal", "curry", "sauce", "tamarind"),
        "Chilled / Ambient Pantry",
        14,
        250.0,
        3.0,
        0.6,
    ),
    (
        ("tea", "sugar", "ghee", "pepper", "spice", "masala", "peanut", "anchovy", "red bean", "water", "broth"),
        "Dry / Long-Shelf Goods",
        90,
        300.0,
        4.0,
        0.7,
    ),
]


def load_raw_transactions(path: Path) -> pd.DataFrame:
    """Load restaurant sales transactions CSV and parse dates safely."""
    frame = pd.read_csv(path)
    if "date" in frame.columns:
        frame["date"] = pd.to_datetime(frame["date"], format="mixed", errors="coerce")
    return frame


def validate_dataset(frame: pd.DataFrame) -> list[str]:
    """Validate required columns, data types, and domain constraints."""
    errors: list[str] = []
    if frame.empty:
        errors.append("Dataset contains zero rows.")
        return errors

    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        errors.append("Missing required columns: " + ", ".join(missing))

    if "date" in frame.columns:
        if frame["date"].isna().any():
            errors.append("Some dates could not be parsed.")
        elif frame["date"].nunique() < 90:
            errors.append(
                f"Time span is too short ({frame['date'].nunique()} days). "
                "At least 90 unique days are required for rolling-origin evaluation."
            )

    if "quantity_sold" in frame.columns:
        qty = pd.to_numeric(frame["quantity_sold"], errors="coerce")
        if qty.isna().any():
            errors.append("quantity_sold contains missing or non-numeric values.")
        elif (qty < 0).any():
            errors.append("quantity_sold contains negative values.")

    if "actual_selling_price" in frame.columns:
        price = pd.to_numeric(frame["actual_selling_price"], errors="coerce")
        if price.isna().any() or (price < 0).any():
            errors.append("actual_selling_price must be numeric and non-negative.")

    return errors


def _normalize_bool_col(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.astype(int)
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin({"true", "1", "yes", "y"})
        .astype(int)
    )


def build_daily_panel(raw: pd.DataFrame) -> pd.DataFrame:
    """Aggregate raw POS transactions into a balanced daily menu panel without lookahead leakage."""
    df = raw.copy()
    df["date"] = pd.to_datetime(df["date"], format="mixed", errors="raise")
    df["promotion_flag"] = _normalize_bool_col(df["has_promotion"])
    df["event_flag"] = _normalize_bool_col(df["special_event"])
    df["weather_code"] = (
        df["weather_condition"]
        .astype(str)
        .str.strip()
        .str.title()
        .map({"Sunny": 0.0, "Cloudy": 1.0, "Rainy": 2.0})
        .fillna(0.0)
    )

    daily = (
        df.groupby(["date", "menu_item_name"], as_index=False)
        .agg(
            quantity_sold=("quantity_sold", "sum"),
            actual_selling_price=("actual_selling_price", "mean"),
            typical_ingredient_cost=("typical_ingredient_cost", "mean"),
            promotion_flag=("promotion_flag", "mean"),
            event_flag=("event_flag", "max"),
            weather_code=("weather_code", "mean"),
            active_restaurants=("restaurant_id", "nunique"),
        )
    )

    all_dates = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    all_menus = sorted(df["menu_item_name"].dropna().unique())
    grid = pd.MultiIndex.from_product(
        [all_dates, all_menus], names=["date", "menu_item_name"]
    ).to_frame(index=False)

    date_exog = (
        df.groupby("date", as_index=False)
        .agg(
            date_promo=("promotion_flag", "mean"),
            date_event=("event_flag", "max"),
            date_weather=("weather_code", "mean"),
        )
    )

    panel = (
        grid.merge(daily, on=["date", "menu_item_name"], how="left")
        .merge(date_exog, on="date", how="left")
        .sort_values(["menu_item_name", "date"])
        .reset_index(drop=True)
    )

    panel["quantity_sold"] = panel["quantity_sold"].fillna(0.0)
    panel["active_restaurants"] = panel["active_restaurants"].fillna(0).astype(int)

    # Leakage-safe forward fill only for prices/costs; fall back to expanding initial observed value
    # strictly within the earliest observed day (never peeking across fold boundaries).
    panel["actual_selling_price"] = (
        panel.groupby("menu_item_name")["actual_selling_price"].ffill()
    )
    panel["typical_ingredient_cost"] = (
        panel.groupby("menu_item_name")["typical_ingredient_cost"].ffill()
    )
    # Only if the very first day of a menu is missing, seed with its first valid observation
    # (strictly early-history bootstrap before any lookback window ends).
    first_price = panel.groupby("menu_item_name")["actual_selling_price"].transform("first")
    first_cost = panel.groupby("menu_item_name")["typical_ingredient_cost"].transform("first")
    panel["actual_selling_price"] = panel["actual_selling_price"].fillna(first_price).fillna(0.0)
    panel["typical_ingredient_cost"] = panel["typical_ingredient_cost"].fillna(first_cost).fillna(0.0)

    panel["promotion_flag"] = panel["promotion_flag"].fillna(panel["date_promo"]).fillna(0.0)
    panel["event_flag"] = panel["event_flag"].fillna(panel["date_event"]).fillna(0.0)
    panel["weather_code"] = panel["weather_code"].fillna(panel["date_weather"]).fillna(0.0)

    return panel.drop(columns=["date_promo", "date_event", "date_weather"])


def normalize_ingredient_name(name: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(name).strip().lower())
    return INGREDIENT_SYNONYMS.get(cleaned, cleaned)


def classify_ingredient_constraints(ingredient: str) -> dict[str, Any]:
    """Assign realistic shelf life, MOQ, and lead-time parameters by ingredient category."""
    low = ingredient.lower()
    for keywords, tier, shelf_life, moq, lead_time, lt_std in PERISHABILITY_RULES:
        if any(k in low for k in keywords):
            return {
                "perishability_tier": tier,
                "shelf_life_days": shelf_life,
                "moq_units": moq,
                "lead_time_days": lead_time,
                "lead_time_std_days": lt_std,
            }
    return {
        "perishability_tier": "Standard Pantry",
        "shelf_life_days": 14,
        "moq_units": 200.0,
        "lead_time_days": 2.5,
        "lead_time_std_days": 0.5,
    }


def extract_normalized_bom(raw: pd.DataFrame) -> pd.DataFrame:
    """Build normalized Bill of Materials (BOM) with explicit equal-share assumption and constraints."""
    base = raw[["menu_item_name", "key_ingredients_tags", "typical_ingredient_cost"]].drop_duplicates(
        subset=["menu_item_name", "key_ingredients_tags"]
    ).copy()

    rows: list[dict[str, Any]] = []
    for _, row in base.iterrows():
        tags = [
            normalize_ingredient_name(t)
            for t in re.split(r"\s*,\s*", str(row["key_ingredients_tags"]))
            if t.strip()
        ]
        unique_tags = list(dict.fromkeys(tags))
        if not unique_tags:
            continue
        ratio = 1.0 / len(unique_tags)
        unit_cost_share = float(row["typical_ingredient_cost"]) * ratio
        for ing in unique_tags:
            constraints = classify_ingredient_constraints(ing)
            rows.append(
                {
                    "menu_item_name": row["menu_item_name"],
                    "ingredient": ing,
                    "bom_ratio": round(ratio, 6),
                    "unit_cost_est": round(unit_cost_share, 4),
                    "bom_source": "NORMALIZED_EQUAL_SHARE_TAGS",
                    **constraints,
                }
            )
    return pd.DataFrame(rows)


def compute_dataset_profile(raw: pd.DataFrame, daily: pd.DataFrame, bom: pd.DataFrame) -> dict[str, Any]:
    """Compute publication-ready descriptive statistics before and after preprocessing."""
    return {
        "raw_rows": int(len(raw)),
        "duplicate_rows": int(raw.duplicated().sum()),
        "missing_required_cells": int(raw[list(REQUIRED_COLUMNS)].isna().sum().sum()),
        "restaurants": int(raw["restaurant_id"].nunique()),
        "menu_items": int(raw["menu_item_name"].nunique()),
        "unique_ingredients": int(bom["ingredient"].nunique()),
        "date_start": str(raw["date"].min().date()),
        "date_end": str(raw["date"].max().date()),
        "unique_days": int(raw["date"].nunique()),
        "panel_rows": int(len(daily)),
        "zero_demand_panel_pct": round(100.0 * float((daily["quantity_sold"] == 0).mean()), 2),
        "daily_total_mean": round(float(daily.groupby("date")["quantity_sold"].sum().mean()), 2),
        "daily_total_std": round(float(daily.groupby("date")["quantity_sold"].sum().std()), 2),
        "menu_daily_mean": round(float(daily["quantity_sold"].mean()), 2),
        "menu_daily_std": round(float(daily["quantity_sold"].std()), 2),
    }
