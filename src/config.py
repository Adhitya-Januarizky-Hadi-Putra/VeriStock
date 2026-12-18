from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "restaurant_sales_data.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_CONTRACT_ABI = PROJECT_ROOT / "contracts" / "abi" / "DecisionLogger.abi.json"

REQUIRED_COLUMNS: set[str] = {
    "date",
    "restaurant_id",
    "menu_item_name",
    "meal_type",
    "key_ingredients_tags",
    "typical_ingredient_cost",
    "actual_selling_price",
    "quantity_sold",
    "has_promotion",
    "special_event",
    "weather_condition",
}


@dataclass(frozen=True)
class LSTMConfig:
    """Reproducible architecture and training hyperparameters for Event-Aware LSTM."""

    lookback_days: int = 28
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.20
    embedding_dim: int = 8
    learning_rate: float = 0.002
    weight_decay: float = 1e-4
    batch_size: int = 64
    max_epochs: int = 55
    early_stopping_patience: int = 8
    validation_ratio: float = 0.20
    grad_clip_norm: float = 1.0
    random_seed: int = 42


@dataclass(frozen=True)
class HGBRConfig:
    """Hyperparameters for Event-Aware HistGradientBoostingRegressor."""

    max_iter: int = 220
    learning_rate: float = 0.05
    max_depth: int = 6
    l2_regularization: float = 0.2
    random_seed: int = 42


@dataclass(frozen=True)
class InventoryPolicyConfig:
    """Real-world restaurant inventory constraints: shelf life, MOQ, and lead-time variability."""

    service_level_z: float = 1.65  # ~95% cycle service level
    default_lead_time_days: float = 2.0
    lead_time_std_days: float = 0.5
    enforce_shelf_life_cap: bool = True
    enforce_moq: bool = True
    holding_cost_per_unit: float = 0.15
    spoilage_cost_per_unit: float = 1.00
    stockout_cost_per_unit: float = 2.20


@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level configuration for the VeriStock forecasting and decision benchmark."""

    horizon_days: int = 28
    rolling_folds: int = 3
    random_seed: int = 42
    lstm: LSTMConfig = field(default_factory=LSTMConfig)
    hgbr: HGBRConfig = field(default_factory=HGBRConfig)
    inventory: InventoryPolicyConfig = field(default_factory=InventoryPolicyConfig)
