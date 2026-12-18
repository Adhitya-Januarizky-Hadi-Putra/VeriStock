from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error

from .config import ExperimentConfig, HGBRConfig, LSTMConfig

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    HAS_TORCH = True
except Exception:
    HAS_TORCH = False


FEATURE_COLS: list[str] = [
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "roll_7",
    "roll_28",
    "actual_selling_price",
    "price_ratio",
    "promotion_flag",
    "event_flag",
    "weather_code",
    "dow",
    "month",
]


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, non-zero MAPE, sMAPE, and WAPE consistently.

    Zero actual demand handling: MAPE is computed strictly over observations with
    y_true > 0 to avoid division-by-zero distortion, while sMAPE and WAPE include
    all observations.
    """
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    err = y - p
    mae = float(mean_absolute_error(y, p))
    rmse = float(np.sqrt(mean_squared_error(y, p)))

    nonzero = y > 0
    if np.any(nonzero):
        mape = float(np.mean(np.abs(err[nonzero]) / y[nonzero]) * 100.0)
    else:
        mape = 0.0

    den = np.abs(y) + np.abs(p)
    smape_arr = np.zeros_like(den, dtype=float)
    np.divide(200.0 * np.abs(err), den, out=smape_arr, where=den != 0)
    smape = float(np.mean(smape_arr))
    wape = float(100.0 * np.sum(np.abs(err)) / max(1.0, float(np.sum(np.abs(y)))))

    return {
        "mae": mae,
        "rmse": rmse,
        "mape_pct": mape,
        "smape_pct": smape,
        "wape_pct": wape,
    }


def build_feature_frame(
    panel: pd.DataFrame, train_price_means: dict[str, float] | None = None
) -> pd.DataFrame:
    """Create leakage-free, menu-isolated lag, rolling, and calendar features."""
    d = panel.sort_values(["menu_item_name", "date"]).copy()
    grouped_qty = d.groupby("menu_item_name", group_keys=False)["quantity_sold"]

    for lag in (1, 7, 14, 28):
        d[f"lag_{lag}"] = grouped_qty.shift(lag)

    # Menu-isolated rolling means shifted by 1 to guarantee zero leakage
    for window in (7, 28):
        d[f"roll_{window}"] = grouped_qty.transform(
            lambda s, w=window: s.shift(1).rolling(w, min_periods=w).mean()
        )

    d["dow"] = d["date"].dt.weekday
    d["month"] = d["date"].dt.month

    if train_price_means is None:
        price_mean = d.groupby("menu_item_name")["actual_selling_price"].transform("mean")
    else:
        price_mean = d["menu_item_name"].map(train_price_means)
    d["price_ratio"] = d["actual_selling_price"] / price_mean.replace(0, np.nan).fillna(1.0)
    return d


def _fit_predict_sarima_series(series: np.ndarray, horizon: int, season: int = 7) -> np.ndarray:
    """Fit a compact conditional-MLE SARIMA(1,0,1)(1,0,0,7) model per menu series."""
    y = np.asarray(series, dtype=float)
    mu = float(np.mean(y))
    yc = y - mu
    n = len(yc)
    start = max(season + 1, 8)
    if n <= start + 5:
        return np.repeat(max(0.0, mu), horizon)

    def neg_sse(params: np.ndarray) -> float:
        phi, theta, phi_s = params
        eps = np.zeros(n, dtype=float)
        sse = 0.0
        for t in range(start, n):
            pred = phi * yc[t - 1] + phi_s * yc[t - season] - phi * phi_s * yc[t - season - 1] + theta * eps[t - 1]
            e = yc[t] - pred
            eps[t] = e
            sse += e * e
        return sse

    res = minimize(
        neg_sse,
        x0=np.array([0.25, -0.10, 0.25], dtype=float),
        method="L-BFGS-B",
        bounds=[(-0.92, 0.92), (-0.92, 0.92), (-0.92, 0.92)],
        options={"maxiter": 60},
    )
    phi, theta, phi_s = res.x if res.success else (0.2, 0.0, 0.2)

    eps = np.zeros(n, dtype=float)
    for t in range(start, n):
        pred = phi * yc[t - 1] + phi_s * yc[t - season] - phi * phi_s * yc[t - season - 1] + theta * eps[t - 1]
        eps[t] = yc[t] - pred

    hist = list(yc)
    eps_hist = list(eps)
    preds: list[float] = []
    for _ in range(horizon):
        t = len(hist)
        val = (
            phi * hist[t - 1]
            + phi_s * hist[t - season]
            - phi * phi_s * hist[t - season - 1]
            + theta * eps_hist[t - 1]
        )
        hist.append(val)
        eps_hist.append(0.0)
        preds.append(max(0.0, val + mu))
    return np.asarray(preds, dtype=float)


if HAS_TORCH:

    class EventAwareDemandLSTM(nn.Module):
        """Dual-branch Event-Aware LSTM with Menu Embeddings and Target-Day Covariates.

        Branch 1: 2-layer LSTM over historical lookback sequence (demand + historical context).
        Branch 2: Known target-day contextual covariates (price ratio, promo, event, weather, calendar)
                  concatenated with a learned menu embedding.
        """

        def __init__(
            self,
            seq_input_size: int,
            exog_input_size: int,
            num_menus: int,
            cfg: LSTMConfig,
        ) -> None:
            super().__init__()
            self.menu_emb = nn.Embedding(num_menus, cfg.embedding_dim)
            self.lstm = nn.LSTM(
                input_size=seq_input_size,
                hidden_size=cfg.hidden_size,
                num_layers=cfg.num_layers,
                dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
                batch_first=True,
            )
            fused_dim = cfg.hidden_size + exog_input_size + cfg.embedding_dim
            self.head = nn.Sequential(
                nn.Linear(fused_dim, 32),
                nn.ReLU(),
                nn.Dropout(cfg.dropout * 0.5),
                nn.Linear(32, 1),
            )

        def forward(self, seq_x: torch.Tensor, exog_t: torch.Tensor, menu_idx: torch.Tensor) -> torch.Tensor:
            lstm_out, _ = self.lstm(seq_x)
            last_hidden = lstm_out[:, -1, :]
            emb = self.menu_emb(menu_idx)
            fused = torch.cat([last_hidden, exog_t, emb], dim=-1)
            return self.head(fused).squeeze(-1)


def _seq_step_vector(row: dict[str, Any], mean_q: float, std_q: float, mean_p: float) -> list[float]:
    ts = pd.Timestamp(row["date"])
    dow = ts.weekday()
    month = ts.month
    return [
        (float(row["quantity_sold"]) - mean_q) / std_q,
        float(row["actual_selling_price"]) / max(mean_p, 1e-6),
        float(row["promotion_flag"]),
        float(row["event_flag"]),
        float(row["weather_code"]) / 2.0,
        float(np.sin(2.0 * np.pi * dow / 7.0)),
        float(np.cos(2.0 * np.pi * dow / 7.0)),
        float(np.sin(2.0 * np.pi * month / 12.0)),
        float(np.cos(2.0 * np.pi * month / 12.0)),
    ]


def _target_exog_vector(row: dict[str, Any], mean_p: float) -> list[float]:
    ts = pd.Timestamp(row["date"])
    dow = ts.weekday()
    month = ts.month
    return [
        float(row["actual_selling_price"]) / max(mean_p, 1e-6),
        float(row["promotion_flag"]),
        float(row["event_flag"]),
        float(row["weather_code"]) / 2.0,
        float(np.sin(2.0 * np.pi * dow / 7.0)),
        float(np.cos(2.0 * np.pi * dow / 7.0)),
        float(np.sin(2.0 * np.pi * month / 12.0)),
        float(np.cos(2.0 * np.pi * month / 12.0)),
    ]


def train_and_predict_lstm(
    daily: pd.DataFrame,
    origin: pd.Timestamp,
    test_dates: list[pd.Timestamp],
    cfg: LSTMConfig,
    fold_id: int,
) -> tuple[pd.DataFrame | None, list[dict[str, Any]]]:
    """Train fair Event-Aware LSTM with chronological 80/20 train/val split and early stopping."""
    if not HAS_TORCH:
        return None, []

    torch.manual_seed(cfg.random_seed + fold_id)
    np.random.seed(cfg.random_seed + fold_id)
    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))

    train_df = daily[daily["date"] <= origin].sort_values(["menu_item_name", "date"]).copy()
    menus = sorted(train_df["menu_item_name"].unique())
    menu_to_idx = {m: i for i, m in enumerate(menus)}

    # Strictly per-menu normalization statistics computed ONLY on training window
    stats: dict[str, tuple[float, float, float]] = {}
    for m, g in train_df.groupby("menu_item_name"):
        mq = float(g["quantity_sold"].mean())
        sq = max(float(g["quantity_sold"].std()), 1.0)
        mp = max(float(g["actual_selling_price"].mean()), 1e-6)
        stats[m] = (mq, sq, mp)

    train_dates = sorted(train_df["date"].unique())
    val_split_idx = int(len(train_dates) * (1.0 - cfg.validation_ratio))
    val_cutoff_date = pd.Timestamp(train_dates[max(cfg.lookback_days + 1, val_split_idx)])

    tr_seq, tr_exog, tr_menu, tr_y = [], [], [], []
    va_seq, va_exog, va_menu, va_y = [], [], [], []

    for m, g in train_df.groupby("menu_item_name"):
        mq, sq, mp = stats[m]
        midx = menu_to_idx[m]
        recs = g.to_dict("records")
        for i in range(cfg.lookback_days, len(recs)):
            seq_vec = [_seq_step_vector(r, mq, sq, mp) for r in recs[i - cfg.lookback_days : i]]
            exog_vec = _target_exog_vector(recs[i], mp)
            target = (float(recs[i]["quantity_sold"]) - mq) / sq
            if pd.Timestamp(recs[i]["date"]) < val_cutoff_date:
                tr_seq.append(seq_vec)
                tr_exog.append(exog_vec)
                tr_menu.append(midx)
                tr_y.append(target)
            else:
                va_seq.append(seq_vec)
                va_exog.append(exog_vec)
                va_menu.append(midx)
                va_y.append(target)

    if len(tr_y) < 16 or len(va_y) < 4:
        return None, []

    x_tr_seq = torch.tensor(np.asarray(tr_seq), dtype=torch.float32)
    x_tr_exog = torch.tensor(np.asarray(tr_exog), dtype=torch.float32)
    x_tr_menu = torch.tensor(np.asarray(tr_menu), dtype=torch.long)
    y_tr = torch.tensor(np.asarray(tr_y), dtype=torch.float32)

    x_va_seq = torch.tensor(np.asarray(va_seq), dtype=torch.float32)
    x_va_exog = torch.tensor(np.asarray(va_exog), dtype=torch.float32)
    x_va_menu = torch.tensor(np.asarray(va_menu), dtype=torch.long)
    y_va = torch.tensor(np.asarray(va_y), dtype=torch.float32)

    loader = DataLoader(
        TensorDataset(x_tr_seq, x_tr_exog, x_tr_menu, y_tr),
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(cfg.random_seed + fold_id),
    )

    model = EventAwareDemandLSTM(
        seq_input_size=x_tr_seq.shape[-1],
        exog_input_size=x_tr_exog.shape[-1],
        num_menus=len(menus),
        cfg=cfg,
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    loss_fn = nn.MSELoss()

    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    wait = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        batch_losses: list[float] = []
        for b_seq, b_exog, b_menu, b_y in loader:
            optimizer.zero_grad()
            pred = model(b_seq, b_exog, b_menu)
            loss = loss_fn(pred, b_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            optimizer.step()
            batch_losses.append(float(loss.item()))

        train_loss = float(np.mean(batch_losses))
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(x_va_seq, x_va_exog, x_va_menu), y_va).item())

        history.append(
            {
                "fold": fold_id,
                "epoch": epoch,
                "train_mse_norm": round(train_loss, 6),
                "val_mse_norm": round(val_loss, 6),
            }
        )

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= cfg.early_stopping_patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    histories = {
        m: g.sort_values("date").to_dict("records")
        for m, g in train_df.groupby("menu_item_name")
    }

    rows: list[dict[str, Any]] = []
    model.eval()
    with torch.no_grad():
        for dt in test_dates:
            future_rows = daily[daily["date"] == dt]
            for _, r in future_rows.iterrows():
                m = r["menu_item_name"]
                if m not in stats:
                    continue
                mq, sq, mp = stats[m]
                seq = histories[m][-cfg.lookback_days :]
                seq_t = torch.tensor(
                    [[_seq_step_vector(v, mq, sq, mp) for v in seq]], dtype=torch.float32
                )
                exog_t = torch.tensor([_target_exog_vector(r.to_dict(), mp)], dtype=torch.float32)
                menu_t = torch.tensor([menu_to_idx[m]], dtype=torch.long)

                pred_norm = float(model(seq_t, exog_t, menu_t).item())
                pred_val = max(0.0, pred_norm * sq + mq)
                rows.append({"menu_item_name": m, "date": dt, "prediction": pred_val})

                new_rec = r.to_dict()
                new_rec["quantity_sold"] = pred_val
                histories[m].append(new_rec)

    return pd.DataFrame(rows), history


def run_rolling_benchmark(
    daily: pd.DataFrame, cfg: ExperimentConfig
) -> dict[str, Any]:
    """Execute strict chronological 3-fold rolling-origin evaluation for all 5 models."""
    dates = sorted(daily["date"].unique())
    horizon = cfg.horizon_days
    n_folds = cfg.rolling_folds
    required_min_days = horizon * n_folds + 35
    if len(dates) < required_min_days:
        horizon = max(7, (len(dates) - 35) // n_folds)

    origins = [pd.Timestamp(dates[-horizon * i - 1]) for i in range(n_folds, 0, -1)]

    fold_rows: list[dict[str, Any]] = []
    detail_frames: list[pd.DataFrame] = []
    lstm_history_all: list[dict[str, Any]] = []
    model_timings_ms: dict[str, list[float]] = {
        "EventAwareLSTM": [],
        "EventAwareHGBR": [],
        "SARIMA": [],
        "MovingAverage28": [],
        "SeasonalNaive7": [],
    }
    feature_importance_df = pd.DataFrame()

    for fold_idx, origin in enumerate(origins, start=1):
        hist_df = daily[daily["date"] <= origin].copy()
        test_dates = [pd.Timestamp(d) for d in dates if pd.Timestamp(d) > origin][:horizon]
        actual_df = daily[daily["date"].isin(test_dates)][
            ["menu_item_name", "date", "quantity_sold"]
        ].copy()

        train_price_means = (
            hist_df.groupby("menu_item_name")["actual_selling_price"].mean().to_dict()
        )
        all_fold_preds: list[pd.DataFrame] = []

        # 1. Event-Aware HistGradientBoostingRegressor
        t0 = time.perf_counter()
        train_feat = build_feature_frame(hist_df, train_price_means).dropna(subset=FEATURE_COLS)
        hgbr = HistGradientBoostingRegressor(
            max_iter=cfg.hgbr.max_iter,
            learning_rate=cfg.hgbr.learning_rate,
            max_depth=cfg.hgbr.max_depth,
            l2_regularization=cfg.hgbr.l2_regularization,
            random_state=cfg.hgbr.random_seed + fold_idx,
        ).fit(train_feat[FEATURE_COLS], train_feat["quantity_sold"])

        work = hist_df.copy()
        hgbr_preds: list[pd.DataFrame] = []
        for dt in test_dates:
            ex = daily[daily["date"] == dt].copy()
            ex["quantity_sold"] = np.nan
            tmp = build_feature_frame(pd.concat([work, ex], ignore_index=True), train_price_means)
            cur = tmp[tmp["date"] == dt].copy()
            cur["prediction"] = np.maximum(0.0, hgbr.predict(cur[FEATURE_COLS]))
            hgbr_preds.append(cur[["menu_item_name", "date", "prediction"]])
            ex = (
                ex.drop(columns=["quantity_sold"])
                .merge(cur[["menu_item_name", "prediction"]], on="menu_item_name", how="left")
                .rename(columns={"prediction": "quantity_sold"})
            )
            work = pd.concat([work, ex], ignore_index=True)

        hgbr_ms = (time.perf_counter() - t0) * 1000.0
        model_timings_ms["EventAwareHGBR"].append(hgbr_ms)
        all_fold_preds.append(
            actual_df.merge(pd.concat(hgbr_preds, ignore_index=True), on=["menu_item_name", "date"])
            .assign(model="EventAwareHGBR")
        )

        # Permutation feature importance on the final fold for explainability
        if fold_idx == n_folds and len(train_feat) > 30:
            imp = permutation_importance(
                hgbr,
                train_feat[FEATURE_COLS],
                train_feat["quantity_sold"],
                n_repeats=6,
                random_state=cfg.random_seed,
                scoring="neg_root_mean_squared_error",
            )
            feature_importance_df = (
                pd.DataFrame(
                    {
                        "feature": FEATURE_COLS,
                        "importance_rmse_impact": imp.importances_mean,
                        "importance_std": imp.importances_std,
                    }
                )
                .sort_values("importance_rmse_impact", ascending=False)
                .reset_index(drop=True)
            )

        # 2. Fair Event-Aware PyTorch LSTM (with target-day covariates + menu embeddings)
        t0 = time.perf_counter()
        lstm_pred_df, fold_hist = train_and_predict_lstm(
            daily=daily,
            origin=origin,
            test_dates=test_dates,
            cfg=cfg.lstm,
            fold_id=fold_idx,
        )
        lstm_ms = (time.perf_counter() - t0) * 1000.0
        if lstm_pred_df is not None and not lstm_pred_df.empty:
            model_timings_ms["EventAwareLSTM"].append(lstm_ms)
            lstm_history_all.extend(fold_hist)
            all_fold_preds.append(
                actual_df.merge(lstm_pred_df, on=["menu_item_name", "date"])
                .assign(model="EventAwareLSTM")
            )

        # 3. Statistical SARIMA(1,0,1)(1,0,0,7) baseline
        t0 = time.perf_counter()
        sarima_parts: list[pd.DataFrame] = []
        for item, g in actual_df.groupby("menu_item_name"):
            h_vals = hist_df[hist_df["menu_item_name"] == item].sort_values("date")["quantity_sold"].to_numpy()
            q = g.sort_values("date").copy()
            q["prediction"] = _fit_predict_sarima_series(h_vals, len(q), season=7)
            sarima_parts.append(q)
        model_timings_ms["SARIMA"].append((time.perf_counter() - t0) * 1000.0)
        all_fold_preds.append(pd.concat(sarima_parts, ignore_index=True).assign(model="SARIMA"))

        # 4. MovingAverage28 & 5. SeasonalNaive7 baselines
        for bname in ("MovingAverage28", "SeasonalNaive7"):
            t0 = time.perf_counter()
            bparts: list[pd.DataFrame] = []
            for item, g in actual_df.groupby("menu_item_name"):
                h_vals = hist_df[hist_df["menu_item_name"] == item].sort_values("date")["quantity_sold"].to_numpy()
                q = g.sort_values("date").copy()
                if bname == "MovingAverage28":
                    pred = np.repeat(float(h_vals[-28:].mean()), len(q))
                else:
                    pred = np.resize(h_vals[-7:], len(q))
                q["prediction"] = np.maximum(0.0, pred)
                bparts.append(q)
            model_timings_ms[bname].append((time.perf_counter() - t0) * 1000.0)
            all_fold_preds.append(pd.concat(bparts, ignore_index=True).assign(model=bname))

        fold_combined = pd.concat(all_fold_preds, ignore_index=True)
        fold_combined["fold"] = fold_idx
        fold_combined["horizon_day"] = (
            fold_combined.groupby("model")["date"].rank(method="dense").astype(int)
        )
        detail_frames.append(fold_combined)

        for model_name, grp in fold_combined.groupby("model"):
            m_dict = compute_metrics(
                grp["quantity_sold"].to_numpy(), grp["prediction"].to_numpy()
            )
            fold_rows.append(
                {
                    "fold": fold_idx,
                    "origin": str(origin.date()),
                    "model": model_name,
                    **m_dict,
                    "menus": int(grp["menu_item_name"].nunique()),
                    "horizon_days": horizon,
                }
            )

    predictions_df = pd.concat(detail_frames, ignore_index=True)
    by_fold_df = pd.DataFrame(fold_rows)

    summary_df = (
        by_fold_df.groupby("model", as_index=False)
        .agg(
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            mape_mean=("mape_pct", "mean"),
            smape_mean=("smape_pct", "mean"),
            wape_mean=("wape_pct", "mean"),
            folds=("fold", "nunique"),
            menus=("menus", "max"),
        )
        .sort_values("rmse_mean")
        .reset_index(drop=True)
    )
    summary_df["avg_fold_latency_ms"] = summary_df["model"].map(
        lambda m: round(float(np.mean(model_timings_ms.get(m, [0.0]))), 2)
    )

    return {
        "predictions": predictions_df,
        "by_fold": by_fold_df,
        "summary": summary_df,
        "lstm_history": pd.DataFrame(lstm_history_all),
        "feature_importance": feature_importance_df,
        "model_timings_ms": {
            k: round(float(np.mean(v)), 2) for k, v in model_timings_ms.items() if v
        },
        "horizon_days": horizon,
    }


def compute_horizon_summary(predictions: pd.DataFrame, max_horizon: int) -> pd.DataFrame:
    """Compute fold-averaged metrics consistently for any user-selected horizon (1..max)."""
    subset = predictions[predictions["horizon_day"] <= max_horizon].copy()
    fold_metrics: list[dict[str, Any]] = []
    for (fold, model_name), grp in subset.groupby(["fold", "model"]):
        m_dict = compute_metrics(
            grp["quantity_sold"].to_numpy(), grp["prediction"].to_numpy()
        )
        fold_metrics.append({"fold": fold, "model": model_name, **m_dict})

    fm_df = pd.DataFrame(fold_metrics)
    return (
        fm_df.groupby("model", as_index=False)
        .agg(
            mae_mean=("mae", "mean"),
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            mape_mean=("mape_pct", "mean"),
            smape_mean=("smape_pct", "mean"),
            wape_mean=("wape_pct", "mean"),
            folds=("fold", "nunique"),
        )
        .sort_values("rmse_mean")
        .reset_index(drop=True)
    )
