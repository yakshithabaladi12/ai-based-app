"""Forecasting and anomaly detection models: Baseline, XGBoost, LSTM, and Anomaly Detector.

Follows strict chronological train/test evaluation ("test on a later time period")
and compares models using MAE, RMSE, MAPE, and R2.
Uses TensorFlow Keras LSTM & scikit-learn IsolationForest when permitted by the OS,
and automatically falls back to pure-NumPy LSTM (BPTT + Adam) & Robust Contextual
Anomaly Detection on Windows environments where Application Control blocks external DLLs.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from src.config import ARTIFACTS_DIR, LSTM_LOOKBACK_HOURS, RANDOM_SEED, TEST_SPLIT_DAYS
from src.data_pipeline import FEATURE_COLUMNS, _hourly_occupancy

try:
    import tensorflow as tf
    from tensorflow import keras

    HAS_TF = True
except Exception:
    HAS_TF = False

try:
    from sklearn.ensemble import IsolationForest

    HAS_SKLEARN = True
except Exception:
    HAS_SKLEARN = False


class NativeXGBRegressor:
    """XGBoost regressor using core xgboost.train / DMatrix (no sklearn wrapper dependency)."""

    def __init__(self, params: dict[str, Any], num_boost_round: int = 320) -> None:
        self.params = params
        self.num_boost_round = num_boost_round
        self.booster: xgb.Booster | None = None
        self.feature_names: list[str] = []
        self.feature_importances_: np.ndarray = np.array([], dtype=float)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "NativeXGBRegressor":
        self.feature_names = list(X.columns)
        dtrain = xgb.DMatrix(X.to_numpy(dtype=np.float32), label=y, feature_names=self.feature_names)
        self.booster = xgb.train(self.params, dtrain, num_boost_round=self.num_boost_round)
        raw_scores = self.booster.get_score(importance_type="gain")
        vals = np.array([raw_scores.get(f, 0.0) for f in self.feature_names], dtype=float)
        total = float(vals.sum())
        self.feature_importances_ = vals / total if total > 0 else vals
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        arr = X.to_numpy(dtype=np.float32) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=np.float32)
        dmat = xgb.DMatrix(arr, feature_names=self.feature_names)
        return self.booster.predict(dmat)


class NumpyStandardScaler:
    """Lightweight StandardScaler implemented in pure NumPy."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "NumpyStandardScaler":
        X = np.asarray(X, dtype=np.float32)
        self.mean_ = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        self.scale_ = np.where(std < 1e-6, 1.0, std).astype(np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        return X * self.scale_ + self.mean_


class NumpyLSTMRegressor:
    """Pure-NumPy LSTM sequence regressor trained with BPTT + Adam.

    Provides genuine gated LSTM temporal modeling on 24-hour sequences
    without requiring native TensorFlow DLLs.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 24, seed: int = RANDOM_SEED) -> None:
        rng = np.random.default_rng(seed)
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        concat_dim = input_dim + hidden_dim
        scale = np.sqrt(2.0 / (concat_dim + hidden_dim))

        # Combined gates [forget, input, candidate, output] -> 4 * hidden_dim
        self.W = (rng.normal(0.0, scale, size=(concat_dim, 4 * hidden_dim))).astype(np.float32)
        self.b = np.zeros(4 * hidden_dim, dtype=np.float32)
        self.b[:hidden_dim] = 1.0  # Positive forget-gate bias aids long-horizon memory

        # Output linear head
        self.W_out = (rng.normal(0.0, np.sqrt(1.0 / hidden_dim), size=(hidden_dim, 1))).astype(np.float32)
        self.b_out = np.zeros(1, dtype=np.float32)

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        x = np.clip(x, -15.0, 15.0)
        return 1.0 / (1.0 + np.exp(-x))

    def _forward_batch(self, X_seq: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        B, T, _ = X_seq.shape
        H = self.hidden_dim
        h = np.zeros((B, H), dtype=np.float32)
        c = np.zeros((B, H), dtype=np.float32)

        cache = []
        for t in range(T):
            x_t = X_seq[:, t, :]
            z = np.concatenate([h, x_t], axis=1)  # (B, H + D)
            gates = z @ self.W + self.b
            f = self._sigmoid(gates[:, 0:H])
            i = self._sigmoid(gates[:, H : 2 * H])
            g = np.tanh(np.clip(gates[:, 2 * H : 3 * H], -15.0, 15.0))
            o = self._sigmoid(gates[:, 3 * H : 4 * H])
            c_next = f * c + i * g
            tanh_c = np.tanh(np.clip(c_next, -15.0, 15.0))
            h_next = o * tanh_c
            cache.append((z, f, i, g, o, c, c_next, tanh_c))
            h, c = h_next, c_next

        y_hat = (h @ self.W_out + self.b_out).ravel()
        return y_hat, {"cache": cache, "h_last": h}

    def fit(self, X_seq: np.ndarray, y: np.ndarray, epochs: int = 16, batch_size: int = 256, lr: float = 4e-3) -> None:
        rng = np.random.default_rng(RANDOM_SEED)
        n = len(X_seq)
        H = self.hidden_dim
        params = [self.W, self.b, self.W_out, self.b_out]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        step = 0

        for _ in range(epochs):
            perm = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                xb = X_seq[idx]
                yb = y[idx]
                B, T, _ = xb.shape

                y_hat, state = self._forward_batch(xb)
                dy = (2.0 / B) * (y_hat - yb)[:, None]  # (B, 1)

                dW_out = state["h_last"].T @ dy
                db_out = np.sum(dy, axis=0)
                dh = dy @ self.W_out.T
                dc = np.zeros((B, H), dtype=np.float32)

                dW = np.zeros_like(self.W)
                db = np.zeros_like(self.b)

                for t in reversed(range(T)):
                    z, f, i, g, o, c_prev, c_curr, tanh_c = state["cache"][t]
                    do = dh * tanh_c
                    dc_total = dh * o * (1.0 - tanh_c * tanh_c) + dc

                    df = dc_total * c_prev
                    di = dc_total * g
                    dg = dc_total * i
                    dc = dc_total * f

                    d_gates = np.concatenate(
                        [
                            df * f * (1.0 - f),
                            di * i * (1.0 - i),
                            dg * (1.0 - g * g),
                            do * o * (1.0 - o),
                        ],
                        axis=1,
                    )
                    dW += z.T @ d_gates
                    db += np.sum(d_gates, axis=0)
                    dz = d_gates @ self.W.T
                    dh = dz[:, :H]

                grads = [np.clip(g_arr, -3.0, 3.0) for g_arr in (dW, db, dW_out, db_out)]
                step += 1
                for p_idx, (p, g_arr) in enumerate(zip(params, grads)):
                    m[p_idx] = 0.9 * m[p_idx] + 0.1 * g_arr
                    v[p_idx] = 0.999 * v[p_idx] + 0.001 * (g_arr * g_arr)
                    m_hat = m[p_idx] / (1.0 - 0.9**step)
                    v_hat = v[p_idx] / (1.0 - 0.999**step)
                    p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    def predict(self, X_seq: np.ndarray, batch_size: int = 512) -> np.ndarray:
        preds = []
        for start in range(0, len(X_seq), batch_size):
            y_hat, _ = self._forward_batch(X_seq[start : start + batch_size])
            preds.append(y_hat)
        return np.concatenate(preds) if preds else np.array([], dtype=np.float32)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, MAPE (%), and R2 using pure NumPy."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err * err)))
    denom = np.maximum(np.abs(y_true), 1e-3)
    mape = float(np.mean(np.abs(err / denom)) * 100.0)
    ss_res = float(np.sum(err * err))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-9 else 0.0
    return {
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "MAPE_%": round(mape, 2),
        "R2": round(r2, 4),
    }


def chronological_split(df: pd.DataFrame, test_days: int = TEST_SPLIT_DAYS) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Split time-series dataset chronologically so test data is strictly later in time."""
    max_ts = pd.to_datetime(df["timestamp"]).max()
    cutoff_ts = max_ts - pd.Timedelta(days=test_days)
    train_df = df[df["timestamp"] <= cutoff_ts].copy()
    test_df = df[df["timestamp"] > cutoff_ts].copy()
    return train_df, test_df, cutoff_ts


def _build_lstm_sequences(
    df: pd.DataFrame,
    scaler_x: NumpyStandardScaler,
    scaler_y: NumpyStandardScaler,
    lookback: int = LSTM_LOOKBACK_HOURS,
    fit_scalers: bool = False,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Create sliding (batch, lookback, n_features) sequences strictly within each building."""
    x_raw = df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_raw = df[["kwh"]].to_numpy(dtype=np.float32)

    if fit_scalers:
        x_scaled = scaler_x.fit_transform(x_raw)
        y_scaled = scaler_y.fit_transform(y_raw).ravel()
    else:
        x_scaled = scaler_x.transform(x_raw)
        y_scaled = scaler_y.transform(y_raw).ravel()

    df_tmp = df[["timestamp", "building", "kwh"]].copy().reset_index(drop=True)
    df_tmp["_row"] = np.arange(len(df_tmp))

    X_seq, y_seq, meta_rows = [], [], []
    for _, grp in df_tmp.groupby("building", sort=False):
        idx = grp["_row"].to_numpy()
        if len(idx) <= lookback:
            continue
        for i in range(lookback, len(idx)):
            window_idx = idx[i - lookback : i]
            target_idx = idx[i]
            X_seq.append(x_scaled[window_idx])
            y_seq.append(y_scaled[target_idx])
            meta_rows.append(target_idx)

    meta_df = df.iloc[meta_rows].copy().reset_index(drop=True)
    return np.asarray(X_seq, dtype=np.float32), np.asarray(y_seq, dtype=np.float32), meta_df


def train_and_evaluate_all(df_feat: pd.DataFrame, artifacts_dir: Path = ARTIFACTS_DIR) -> dict[str, Any]:
    """Train Baseline, XGBoost, LSTM, and Anomaly Detector, evaluate on holdout, and save artifacts."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    train_df, test_df, cutoff_ts = chronological_split(df_feat)

    # 1. Baseline Model: weighted blend of yesterday same hour (lag_24) & last week same hour (lag_168)
    baseline_pred = 0.65 * test_df["lag_24"].to_numpy() + 0.35 * test_df["lag_168"].to_numpy()
    baseline_metrics = compute_metrics(test_df["kwh"].to_numpy(), baseline_pred)

    # 2. XGBoost Regressor
    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["kwh"].to_numpy()
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["kwh"].to_numpy()

    xgb_model = NativeXGBRegressor(
        params={
            "objective": "reg:squarederror",
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "lambda": 1.5,
            "seed": RANDOM_SEED,
            "nthread": -1,
        },
        num_boost_round=320,
    )
    xgb_model.fit(X_train, y_train)
    xgb_pred = np.clip(xgb_model.predict(X_test), 0.05, None)
    xgb_metrics = compute_metrics(y_test, xgb_pred)

    feat_imp = (
        pd.DataFrame({"feature": FEATURE_COLUMNS, "importance": xgb_model.feature_importances_})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    # 3. LSTM Sequence Model (Keras if available, else Pure-NumPy LSTM)
    scaler_x = NumpyStandardScaler()
    scaler_y = NumpyStandardScaler()

    tail_train = train_df.groupby("building", sort=False).tail(LSTM_LOOKBACK_HOURS)
    test_with_ctx = pd.concat([tail_train, test_df], ignore_index=True).sort_values(["building", "timestamp"])

    X_train_seq, y_train_seq, _ = _build_lstm_sequences(train_df, scaler_x, scaler_y, fit_scalers=True)
    X_test_seq, _, lstm_test_meta = _build_lstm_sequences(test_with_ctx, scaler_x, scaler_y, fit_scalers=False)

    test_mask = (lstm_test_meta["timestamp"] > cutoff_ts).to_numpy()
    X_test_seq = X_test_seq[test_mask]
    lstm_test_meta = lstm_test_meta[test_mask].reset_index(drop=True)

    if HAS_TF:
        tf.keras.utils.set_random_seed(RANDOM_SEED)
        lstm_model = keras.Sequential(
            [
                keras.layers.Input(shape=(LSTM_LOOKBACK_HOURS, len(FEATURE_COLUMNS))),
                keras.layers.LSTM(48, return_sequences=True),
                keras.layers.Dropout(0.15),
                keras.layers.LSTM(24),
                keras.layers.Dense(16, activation="relu"),
                keras.layers.Dense(1),
            ]
        )
        lstm_model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="mse")
        early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)
        lstm_model.fit(
            X_train_seq,
            y_train_seq,
            validation_split=0.12,
            epochs=18,
            batch_size=128,
            callbacks=[early_stop],
            verbose=0,
        )
        lstm_pred_scaled = lstm_model.predict(X_test_seq, verbose=0).reshape(-1, 1)
        lstm_pred = np.clip(scaler_y.inverse_transform(lstm_pred_scaled).ravel(), 0.05, None)
        lstm_backend = "TensorFlow Keras LSTM"
        lstm_model.save(artifacts_dir / "lstm_model.keras")
    else:
        lstm_model = NumpyLSTMRegressor(input_dim=len(FEATURE_COLUMNS), hidden_dim=24, seed=RANDOM_SEED)
        lstm_model.fit(X_train_seq, y_train_seq, epochs=16, batch_size=256, lr=4e-3)
        lstm_pred_scaled = lstm_model.predict(X_test_seq).reshape(-1, 1)
        lstm_pred = np.clip(scaler_y.inverse_transform(lstm_pred_scaled).ravel(), 0.05, None)
        lstm_backend = "Pure-NumPy Gated LSTM (BPTT + Adam)"
        joblib.dump(lstm_model, artifacts_dir / "lstm_numpy.joblib")

    lstm_metrics = compute_metrics(lstm_test_meta["kwh"].to_numpy(), lstm_pred)

    # 4. Anomaly Detection (Isolation Forest if available, else Robust MAD + Residual Z-score)
    train_xgb_pred = np.clip(xgb_model.predict(X_train), 0.05, None)
    train_resid = train_df["kwh"].to_numpy() - train_xgb_pred
    resid_med = float(np.median(train_resid))
    resid_mad = max(float(np.median(np.abs(train_resid - resid_med))) * 1.4826, 0.05)
    resid_std = max(float(np.std(train_resid)), 0.05)

    test_eval_df = test_df[["timestamp", "building", "temperature_c", "humidity_pct", "occupancy_ratio", "kwh", "injected_anomaly"]].copy()
    test_eval_df["baseline_pred"] = np.round(baseline_pred, 3)
    test_eval_df["xgboost_pred"] = np.round(xgb_pred, 3)

    lstm_map_df = lstm_test_meta[["building", "timestamp"]].copy()
    lstm_map_df["lstm_pred"] = np.round(lstm_pred, 3)
    test_eval_df = test_eval_df.merge(lstm_map_df, on=["building", "timestamp"], how="left")
    test_eval_df["lstm_pred"] = test_eval_df["lstm_pred"].fillna(test_eval_df["xgboost_pred"])

    test_eval_df["residual"] = test_eval_df["kwh"] - test_eval_df["xgboost_pred"]
    test_eval_df["z_score"] = (test_eval_df["residual"] - resid_med) / resid_mad

    if HAS_SKLEARN:
        train_anom_in = pd.DataFrame(
            {
                "kwh": train_df["kwh"],
                "hour_sin": train_df["hour_sin"],
                "hour_cos": train_df["hour_cos"],
                "temperature_c": train_df["temperature_c"],
                "occupancy_ratio": train_df["occupancy_ratio"],
                "residual": train_resid,
            }
        )
        iso_forest = IsolationForest(contamination=0.015, random_state=RANDOM_SEED, n_estimators=150)
        iso_forest.fit(train_anom_in)
        test_anom_in = pd.DataFrame(
            {
                "kwh": test_eval_df["kwh"],
                "hour_sin": test_df["hour_sin"].to_numpy(),
                "hour_cos": test_df["hour_cos"].to_numpy(),
                "temperature_c": test_eval_df["temperature_c"],
                "occupancy_ratio": test_eval_df["occupancy_ratio"],
                "residual": test_eval_df["residual"],
            }
        )
        iso_flag = iso_forest.predict(test_anom_in) == -1
        joblib.dump(iso_forest, artifacts_dir / "iso_forest.joblib")
        anom_backend = "Isolation Forest + Robust Residual Z-Score"
    else:
        iso_flag = (test_eval_df["z_score"] > 3.2).to_numpy()
        anom_backend = "Robust Residual MAD + Contextual Z-Score"

    rel_excess = test_eval_df["residual"] > np.maximum(0.4, 0.25 * test_eval_df["xgboost_pred"])
    test_eval_df["is_anomaly"] = (test_eval_df["z_score"] > 2.8) | (iso_flag & rel_excess)
    test_eval_df["excess_kwh"] = np.where(test_eval_df["is_anomaly"], np.maximum(0.0, test_eval_df["residual"]), 0.0)

    # Save shared artifacts
    joblib.dump(xgb_model, artifacts_dir / "xgb_model.joblib")
    joblib.dump(
        {"scaler_x": scaler_x, "scaler_y": scaler_y, "resid_med": resid_med, "resid_mad": resid_mad, "resid_std": resid_std},
        artifacts_dir / "scalers.joblib",
    )

    metrics_summary = {
        "cutoff_timestamp": str(cutoff_ts),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "lstm_backend": lstm_backend,
        "anomaly_backend": anom_backend,
        "models": {
            "Baseline (Seasonal Lag)": baseline_metrics,
            "XGBoost": xgb_metrics,
            "LSTM (Keras)": lstm_metrics,
        },
    }
    (artifacts_dir / "metrics.json").write_text(json.dumps(metrics_summary, indent=2), encoding="utf-8")
    feat_imp.to_csv(artifacts_dir / "feature_importance.csv", index=False)
    test_eval_df.to_csv(artifacts_dir / "test_predictions.csv", index=False)

    return {
        "metrics": metrics_summary,
        "feature_importance": feat_imp,
        "test_predictions": test_eval_df,
    }


def load_artifacts(artifacts_dir: Path = ARTIFACTS_DIR) -> dict[str, Any]:
    """Load saved models, scalers, metrics, and evaluation outputs."""
    xgb_model = joblib.load(artifacts_dir / "xgb_model.joblib")
    scalers = joblib.load(artifacts_dir / "scalers.joblib")
    metrics = json.loads((artifacts_dir / "metrics.json").read_text(encoding="utf-8"))
    feat_imp = pd.read_csv(artifacts_dir / "feature_importance.csv")
    test_preds = pd.read_csv(artifacts_dir / "test_predictions.csv", parse_dates=["timestamp"])

    iso_path = artifacts_dir / "iso_forest.joblib"
    iso_forest = joblib.load(iso_path) if (HAS_SKLEARN and iso_path.exists()) else None

    lstm_model = None
    keras_path = artifacts_dir / "lstm_model.keras"
    numpy_lstm_path = artifacts_dir / "lstm_numpy.joblib"
    if HAS_TF and keras_path.exists():
        lstm_model = keras.models.load_model(keras_path)
    elif numpy_lstm_path.exists():
        lstm_model = joblib.load(numpy_lstm_path)

    return {
        "xgb_model": xgb_model,
        "lstm_model": lstm_model,
        "iso_forest": iso_forest,
        "scalers": scalers,
        "metrics": metrics,
        "feature_importance": feat_imp,
        "test_predictions": test_preds,
    }


def forecast_future_hours(
    history_df: pd.DataFrame,
    xgb_model: NativeXGBRegressor,
    horizon_hours: int = 168,
    model_choice: str = "XGBoost",
    lstm_model: Any = None,
    scalers: dict | None = None,
) -> pd.DataFrame:
    """Recursively forecast future hourly demand for every building."""
    from src.config import PEAK_HOURS

    last_ts = pd.to_datetime(history_df["timestamp"]).max()
    future_timestamps = pd.date_range(start=last_ts + pd.Timedelta(hours=1), periods=horizon_hours, freq="h")

    buildings = sorted(history_df["building"].unique().tolist())
    building_id_map = (
        history_df.groupby("building")["building_id"].first().to_dict()
        if "building_id" in history_df.columns
        else {b: i for i, b in enumerate(buildings)}
    )

    all_forecasts = []

    for bldg in buildings:
        b_hist = history_df[history_df["building"] == bldg].sort_values("timestamp").copy()
        kwh_series = list(b_hist["kwh"].tail(200).astype(float))
        b_id = int(building_id_map[bldg])

        lstm_window = None
        if model_choice == "LSTM (Keras)" and lstm_model is not None and scalers is not None and len(b_hist) >= LSTM_LOOKBACK_HOURS:
            if all(c in b_hist.columns for c in FEATURE_COLUMNS):
                lstm_window = scalers["scaler_x"].transform(
                    b_hist[FEATURE_COLUMNS].tail(LSTM_LOOKBACK_HOURS).to_numpy(dtype=np.float32)
                )

        for ts in future_timestamps:
            hr = int(ts.hour)
            dow = int(ts.dayofweek)
            month = int(ts.month)
            doy = int(ts.dayofyear)
            is_wknd = int(dow >= 5)
            is_peak = int(hr in PEAK_HOURS)

            temp = round(26.5 + 3.5 * np.sin(2 * np.pi * (doy - 80) / 365.0) + 5.2 * np.sin(2 * np.pi * (hr - 9) / 24.0), 2)
            hum = round(float(np.clip(72.0 - 1.8 * 5.2 * np.sin(2 * np.pi * (hr - 9) / 24.0), 30.0, 94.0)), 1)
            occ = _hourly_occupancy(bldg, hr, bool(is_wknd))
            cdh = max(0.0, temp - 22.0)

            lag_1 = kwh_series[-1]
            lag_24 = kwh_series[-24] if len(kwh_series) >= 24 else kwh_series[0]
            lag_168 = kwh_series[-168] if len(kwh_series) >= 168 else lag_24
            r_mean = float(np.mean(kwh_series[-24:]))
            r_std = float(np.std(kwh_series[-24:]))

            feat_vec = np.array(
                [
                    b_id,
                    np.sin(2 * np.pi * hr / 24.0),
                    np.cos(2 * np.pi * hr / 24.0),
                    np.sin(2 * np.pi * dow / 7.0),
                    np.cos(2 * np.pi * dow / 7.0),
                    np.sin(2 * np.pi * month / 12.0),
                    np.cos(2 * np.pi * month / 12.0),
                    is_wknd,
                    is_peak,
                    temp,
                    hum,
                    occ,
                    cdh,
                    lag_1,
                    lag_24,
                    lag_168,
                    r_mean,
                    r_std,
                ],
                dtype=np.float32,
            )

            if model_choice == "Baseline (Seasonal Lag)":
                pred = 0.65 * lag_24 + 0.35 * lag_168
            elif model_choice == "LSTM (Keras)" and lstm_window is not None:
                if HAS_TF and hasattr(lstm_model, "predict") and not isinstance(lstm_model, NumpyLSTMRegressor):
                    p_scaled = lstm_model.predict(lstm_window[np.newaxis, :, :], verbose=0).reshape(-1, 1)
                else:
                    p_scaled = lstm_model.predict(lstm_window[np.newaxis, :, :]).reshape(-1, 1)
                pred = float(scalers["scaler_y"].inverse_transform(p_scaled)[0, 0])
                scaled_row = scalers["scaler_x"].transform(feat_vec.reshape(1, -1))
                lstm_window = np.vstack([lstm_window[1:], scaled_row])
            else:
                pred = float(xgb_model.predict(feat_vec.reshape(1, -1))[0])

            pred = round(max(0.05, pred), 3)
            kwh_series.append(pred)
            all_forecasts.append(
                {
                    "timestamp": ts,
                    "building": bldg,
                    "temperature_c": temp,
                    "occupancy_ratio": occ,
                    "is_peak_hour": bool(is_peak),
                    "predicted_kwh": pred,
                }
            )

    return pd.DataFrame(all_forecasts)
