"""Chronological training, persistence, loading, and inference helpers for XGBoost, LightGBM, and CatBoost."""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from config.settings import Settings, get_settings
from src.forecasting.tabular.features import (
    FEATURE_NAMES,
    build_supervised_dataset,
    latest_feature_row,
)
from src.utils.logger import get_logger

logger = get_logger("forecasting.tabular.trainer")

SUPPORTED_GBDT_KEYS = ("xgboost", "lightgbm", "catboost")


@dataclass
class GBDTTrainingResult:
    model_key: str
    symbol: str
    interval_seconds: int
    prediction_length: int
    model_version: str
    device: str
    artifact_dir: str
    train_samples: int
    val_samples: int
    train_time_seconds: float
    val_rmse: float
    val_mae: float
    val_directional_acc_pct: float
    cutoff_timestamp: str
    trained_at_utc: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TrainedTabularBundle:
    model_key: str
    model_name: str
    model_version: str
    device: str
    regressor: Any
    classifier: Any
    feature_names: List[str]
    metadata: Dict[str, Any]
    load_time_seconds: float = 0.0
    trained_in_memory: bool = False


def resolve_gbdt_device(model_key: str, requested: str = "auto") -> str:
    req = (requested or "auto").strip().lower()
    if req in ("cpu",):
        return "cpu"
    cuda_ok = False
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
    except Exception:
        cuda_ok = False

    if req.startswith("cuda") or req == "gpu":
        if cuda_ok and model_key in ("xgboost", "catboost"):
            return "cuda" if model_key == "xgboost" else "GPU"
        return "cpu"
    if req == "auto" and cuda_ok and model_key in ("xgboost", "catboost"):
        return "cuda" if model_key == "xgboost" else "GPU"
    return "cpu"


def artifact_dir_for(
    settings: Settings,
    model_key: str,
    symbol: str,
    interval_seconds: int,
    prediction_length: int = 1,
) -> Path:
    safe_sym = (symbol or "DEFAULT").replace("/", "_").replace(":", "_")
    return settings.model_cache_dir(model_key) / f"{safe_sym}_{int(interval_seconds)}s_p{int(prediction_length)}"


def _split_chronological(
    X: pd.DataFrame,
    y_ret: np.ndarray,
    y_dir: np.ndarray,
    val_fraction: float,
    embargo: int,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame, np.ndarray, np.ndarray]:
    n = len(X)
    val_len = max(20, int(round(n * val_fraction)))
    train_end = max(40, n - val_len - max(1, int(embargo)))
    val_start = min(n - 10, train_end + max(1, int(embargo)))
    if val_start >= n:
        val_start = max(40, n - 15)
        train_end = max(30, val_start - 1)
    return (
        X.iloc[:train_end],
        y_ret[:train_end],
        y_dir[:train_end],
        X.iloc[val_start:],
        y_ret[val_start:],
        y_dir[val_start:],
    )


def _fit_estimators(
    model_key: str,
    X_train: pd.DataFrame,
    y_ret_train: np.ndarray,
    y_dir_train: np.ndarray,
    X_val: pd.DataFrame,
    y_ret_val: np.ndarray,
    y_dir_val: np.ndarray,
    *,
    n_estimators: int,
    learning_rate: float,
    max_depth: int,
    early_stopping_rounds: int,
    device: str,
) -> Tuple[Any, Any, str]:
    key = model_key.strip().lower()
    has_two_classes = len(np.unique(y_dir_train)) >= 2 and len(np.unique(y_dir_val)) >= 2

    if key == "xgboost":
        import xgboost as xgb

        reg = xgb.XGBRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            random_state=42,
            tree_method="hist",
            device=device,
            early_stopping_rounds=early_stopping_rounds,
            eval_metric="rmse",
            n_jobs=4,
        )
        reg.fit(X_train, y_ret_train, eval_set=[(X_val, y_ret_val)], verbose=False)

        clf = None
        if has_two_classes:
            clf = xgb.XGBClassifier(
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                max_depth=max_depth,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=1.0,
                random_state=42,
                tree_method="hist",
                device=device,
                objective="binary:logistic",
                early_stopping_rounds=early_stopping_rounds,
                eval_metric="logloss",
                n_jobs=4,
            )
            clf.fit(X_train, y_dir_train, eval_set=[(X_val, y_dir_val)], verbose=False)
        return reg, clf, f"xgboost=={xgb.__version__}"

    if key == "lightgbm":
        import lightgbm as lgb

        num_leaves = max(7, min(31, (2 ** max_depth) - 1))
        reg = lgb.LGBMRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            num_leaves=num_leaves,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            min_child_samples=15,
            random_state=42,
            n_jobs=4,
            verbosity=-1,
        )
        reg.fit(
            X_train,
            y_ret_train,
            eval_X=X_val,
            eval_y=y_ret_val,
            callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
        )

        clf = None
        if has_two_classes:
            clf = lgb.LGBMClassifier(
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                max_depth=max_depth,
                num_leaves=num_leaves,
                subsample=0.85,
                subsample_freq=1,
                colsample_bytree=0.85,
                reg_lambda=1.0,
                min_child_samples=15,
                random_state=42,
                n_jobs=4,
                objective="binary",
                verbosity=-1,
            )
            clf.fit(
                X_train,
                y_dir_train,
                eval_X=X_val,
                eval_y=y_dir_val,
                callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
            )
        return reg.booster_, (clf.booster_ if clf is not None else None), f"lightgbm=={lgb.__version__}"

    if key == "catboost":
        import catboost as cb

        task_type = "GPU" if device == "GPU" else "CPU"
        reg = cb.CatBoostRegressor(
            iterations=n_estimators,
            learning_rate=learning_rate,
            depth=min(max_depth, 8),
            l2_leaf_reg=3.0,
            loss_function="RMSE",
            eval_metric="RMSE",
            random_seed=42,
            task_type=task_type,
            thread_count=4,
            early_stopping_rounds=early_stopping_rounds,
            allow_writing_files=False,
            verbose=False,
        )
        reg.fit(X_train, y_ret_train, eval_set=(X_val, y_ret_val), use_best_model=True)

        clf = None
        if has_two_classes:
            clf = cb.CatBoostClassifier(
                iterations=n_estimators,
                learning_rate=learning_rate,
                depth=min(max_depth, 8),
                l2_leaf_reg=3.0,
                loss_function="Logloss",
                eval_metric="Logloss",
                random_seed=42,
                task_type=task_type,
                thread_count=4,
                early_stopping_rounds=early_stopping_rounds,
                allow_writing_files=False,
                verbose=False,
            )
            clf.fit(X_train, y_dir_train, eval_set=(X_val, y_dir_val), use_best_model=True)
        return reg, clf, f"catboost=={cb.__version__}"

    raise ValueError(f"Unsupported GBDT model '{model_key}'. Expected one of {SUPPORTED_GBDT_KEYS}.")


def _save_native_artifacts(
    model_key: str,
    target_dir: Path,
    regressor: Any,
    classifier: Any,
    metadata: Dict[str, Any],
) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    key = model_key.strip().lower()
    if key == "xgboost":
        reg_path = target_dir / "regressor.ubj"
        regressor.save_model(str(reg_path))
        if classifier is not None:
            classifier.save_model(str(target_dir / "classifier.ubj"))
    elif key == "lightgbm":
        reg_path = target_dir / "regressor.txt"
        regressor.save_model(str(reg_path))
        if classifier is not None:
            classifier.save_model(str(target_dir / "classifier.txt"))
    elif key == "catboost":
        reg_path = target_dir / "regressor.cbm"
        regressor.save_model(str(reg_path))
        if classifier is not None:
            classifier.save_model(str(target_dir / "classifier.cbm"))
    else:
        raise ValueError(f"Unsupported model key: {model_key}")

    (target_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def _load_native_artifacts(model_key: str, source_dir: Path, device: str) -> TrainedTabularBundle:
    t0 = time.perf_counter()
    meta_path = source_dir / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing metadata.json in {source_dir}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    key = model_key.strip().lower()

    if key == "xgboost":
        import xgboost as xgb

        reg = xgb.XGBRegressor(device=device)
        reg.load_model(str(source_dir / "regressor.ubj"))
        clf_path = source_dir / "classifier.ubj"
        clf = None
        if clf_path.exists():
            clf = xgb.XGBClassifier(device=device)
            clf.load_model(str(clf_path))
        short = "XGBoost"
    elif key == "lightgbm":
        import lightgbm as lgb

        reg = lgb.Booster(model_file=str(source_dir / "regressor.txt"))
        clf_path = source_dir / "classifier.txt"
        clf = lgb.Booster(model_file=str(clf_path)) if clf_path.exists() else None
        short = "LightGBM"
    elif key == "catboost":
        import catboost as cb

        reg = cb.CatBoostRegressor()
        reg.load_model(str(source_dir / "regressor.cbm"))
        clf_path = source_dir / "classifier.cbm"
        clf = None
        if clf_path.exists():
            clf = cb.CatBoostClassifier()
            clf.load_model(str(clf_path))
        short = "CatBoost"
    else:
        raise ValueError(f"Unsupported model key: {model_key}")

    return TrainedTabularBundle(
        model_key=key,
        model_name=short,
        model_version=str(meta.get("model_version") or short),
        device="cpu" if device == "CPU" else device,
        regressor=reg,
        classifier=clf,
        feature_names=list(meta.get("feature_names") or FEATURE_NAMES),
        metadata=meta,
        load_time_seconds=round(time.perf_counter() - t0, 4),
        trained_in_memory=False,
    )


def _predict_raw(model_key: str, regressor: Any, classifier: Any, X: pd.DataFrame) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    key = model_key.strip().lower()
    if key == "lightgbm":
        ret_pred = np.asarray(regressor.predict(X), dtype=np.float64)
        p_up = np.asarray(classifier.predict(X), dtype=np.float64) if classifier is not None else None
        return ret_pred, p_up

    ret_pred = np.asarray(regressor.predict(X), dtype=np.float64)
    p_up: Optional[np.ndarray] = None
    if classifier is not None:
        probs = np.asarray(classifier.predict_proba(X), dtype=np.float64)
        if probs.ndim == 2 and probs.shape[1] >= 2:
            p_up = probs[:, 1]
    return ret_pred, p_up


def predict_from_bundle(
    bundle: TrainedTabularBundle,
    candles_df: pd.DataFrame,
    interval_seconds: int,
    reference_price: float,
) -> Tuple[float, float, Optional[Dict[str, Any]]]:
    """Predict next close price and probability diagnostics from a loaded tabular model bundle."""
    X_row = latest_feature_row(candles_df, interval_seconds=interval_seconds)[bundle.feature_names]
    ret_arr, p_up_arr = _predict_raw(bundle.model_key, bundle.regressor, bundle.classifier, X_row)
    pred_ret = float(ret_arr[0])
    if not math.isfinite(pred_ret):
        pred_ret = 0.0
    # Bound extreme synthetic anomalies safely without mutating normal signal range
    pred_ret = float(np.clip(pred_ret, -0.25, 0.25))
    pred_close = float(reference_price) * (1.0 + pred_ret)

    uncertainty: Optional[Dict[str, Any]] = None
    if p_up_arr is not None and math.isfinite(float(p_up_arr[0])):
        p_up = float(np.clip(float(p_up_arr[0]), 0.0, 1.0))
        p_down = round(1.0 - p_up, 4)
        uncertainty = {
            "p_up": round(p_up, 4),
            "p_down": p_down,
            "margin": round(abs(p_up - 0.5) * 2.0, 4),
            "pred_return_pct": round(pred_ret * 100.0, 5),
        }
    else:
        uncertainty = {"pred_return_pct": round(pred_ret * 100.0, 5)}

    return pred_close, pred_ret, uncertainty


def train_tabular_model(
    model_key: str,
    candles_df: pd.DataFrame,
    *,
    settings: Optional[Settings] = None,
    symbol: str = "R_100",
    interval_seconds: int = 60,
    prediction_length: int = 1,
    save_artifacts: bool = True,
) -> Tuple[GBDTTrainingResult, TrainedTabularBundle]:
    """Train one GBDT model chronologically (no random shuffle/leakage) and optionally persist under models/."""
    cfg = settings or get_settings()
    gcfg = cfg.gbdt_config(model_key)
    key = gcfg.model_key
    device = resolve_gbdt_device(key, gcfg.device)

    work = candles_df.copy()
    if len(work) > gcfg.train_candles:
        work = work.iloc[-gcfg.train_candles :].reset_index(drop=True)

    X, y_ret, y_dir, ts_out = build_supervised_dataset(
        work,
        interval_seconds=int(interval_seconds),
        prediction_length=int(prediction_length),
    )
    X_tr, yr_tr, yd_tr, X_val, yr_val, yd_val = _split_chronological(
        X,
        y_ret,
        y_dir,
        val_fraction=gcfg.val_fraction,
        embargo=int(prediction_length),
    )

    t0 = time.perf_counter()
    reg, clf, version_str = _fit_estimators(
        key,
        X_tr,
        yr_tr,
        yd_tr,
        X_val,
        yr_val,
        yd_val,
        n_estimators=gcfg.n_estimators,
        learning_rate=gcfg.learning_rate,
        max_depth=gcfg.max_depth,
        early_stopping_rounds=gcfg.early_stopping_rounds,
        device=device,
    )
    train_sec = round(time.perf_counter() - t0, 4)

    val_pred_ret, _ = _predict_raw(key, reg, clf, X_val)
    err = val_pred_ret - yr_val
    val_rmse = round(float(np.sqrt(np.mean(err ** 2))), 8) if len(err) else 0.0
    val_mae = round(float(np.mean(np.abs(err))), 8) if len(err) else 0.0
    non_zero = yr_val != 0.0
    if np.any(non_zero):
        val_acc = float(np.mean((val_pred_ret[non_zero] > 0.0) == (yr_val[non_zero] > 0.0)) * 100.0)
    else:
        val_acc = 0.0

    cutoff_iso = pd.Timestamp(ts_out.iloc[-1]).to_pydatetime().isoformat() if len(ts_out) else datetime.now(timezone.utc).isoformat()
    trained_iso = datetime.now(timezone.utc).isoformat()
    out_dir = artifact_dir_for(cfg, key, symbol, interval_seconds, prediction_length)

    metadata = {
        "model_key": key,
        "model_name": gcfg.short_name,
        "model_version": version_str,
        "symbol": symbol,
        "interval_seconds": int(interval_seconds),
        "prediction_length": int(prediction_length),
        "device": "cpu" if device == "CPU" else device,
        "feature_names": list(X.columns),
        "train_samples": int(len(X_tr)),
        "val_samples": int(len(X_val)),
        "train_time_seconds": train_sec,
        "val_rmse": val_rmse,
        "val_mae": val_mae,
        "val_directional_acc_pct": round(val_acc, 2),
        "cutoff_timestamp": cutoff_iso,
        "trained_at_utc": trained_iso,
    }

    if save_artifacts:
        _save_native_artifacts(key, out_dir, reg, clf, metadata)
        logger.info(
            "Trained & saved %s (%s) for %s %ds | train=%d val=%d | val_acc=%.2f%% | %.3fs -> %s",
            gcfg.short_name,
            version_str,
            symbol,
            interval_seconds,
            len(X_tr),
            len(X_val),
            val_acc,
            train_sec,
            out_dir,
        )

    bundle = TrainedTabularBundle(
        model_key=key,
        model_name=gcfg.short_name,
        model_version=version_str,
        device="cpu" if device == "CPU" else device,
        regressor=reg,
        classifier=clf,
        feature_names=list(X.columns),
        metadata=metadata,
        load_time_seconds=train_sec,
        trained_in_memory=not save_artifacts,
    )
    result = GBDTTrainingResult(
        model_key=key,
        symbol=symbol,
        interval_seconds=int(interval_seconds),
        prediction_length=int(prediction_length),
        model_version=version_str,
        device=bundle.device,
        artifact_dir=str(out_dir) if save_artifacts else "(in-memory)",
        train_samples=int(len(X_tr)),
        val_samples=int(len(X_val)),
        train_time_seconds=train_sec,
        val_rmse=val_rmse,
        val_mae=val_mae,
        val_directional_acc_pct=round(val_acc, 2),
        cutoff_timestamp=cutoff_iso,
        trained_at_utc=trained_iso,
    )
    return result, bundle


def load_trained_bundle(
    model_key: str,
    *,
    settings: Optional[Settings] = None,
    symbol: Optional[str] = None,
    interval_seconds: Optional[int] = None,
    prediction_length: Optional[int] = None,
) -> Optional[TrainedTabularBundle]:
    """Load persisted GBDT artifact matching symbol/interval, or fallback to latest trained artifact for that model."""
    cfg = settings or get_settings()
    gcfg = cfg.gbdt_config(model_key)
    key = gcfg.model_key
    device = resolve_gbdt_device(key, gcfg.device)
    sym = symbol or cfg.deriv_symbol or "R_100"
    iv = int(interval_seconds or cfg.candle_interval_seconds)
    plen = int(prediction_length or cfg.prediction_length)

    exact_dir = artifact_dir_for(cfg, key, sym, iv, plen)
    if (exact_dir / "metadata.json").exists():
        return _load_native_artifacts(key, exact_dir, device)

    base_dir = cfg.model_cache_dir(key)
    if base_dir.exists():
        candidates = sorted(
            [p.parent for p in base_dir.rglob("metadata.json")],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            logger.warning(
                "No exact %s weights for %s %ds; reusing latest cached artifact %s.",
                key,
                sym,
                iv,
                candidates[0].name,
            )
            return _load_native_artifacts(key, candidates[0], device)
    return None


def train_all_tabular_models(
    candles_df: pd.DataFrame,
    *,
    settings: Optional[Settings] = None,
    symbol: str = "R_100",
    interval_seconds: int = 60,
    prediction_length: int = 1,
    model_keys: Iterable[str] = SUPPORTED_GBDT_KEYS,
    save_artifacts: bool = True,
) -> Dict[str, GBDTTrainingResult]:
    out: Dict[str, GBDTTrainingResult] = {}
    for mk in model_keys:
        norm = mk.strip().lower()
        if norm not in SUPPORTED_GBDT_KEYS:
            continue
        res, _ = train_tabular_model(
            norm,
            candles_df,
            settings=settings,
            symbol=symbol,
            interval_seconds=interval_seconds,
            prediction_length=prediction_length,
            save_artifacts=save_artifacts,
        )
        out[norm] = res
    return out

