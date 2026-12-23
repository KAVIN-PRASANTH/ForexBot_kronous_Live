"""Backward-compatible Kronos loader facade delegating to `src.forecasting.kronos.loader`."""

from src.forecasting.kronos.loader import (
    LoadedKronos,
    detect_compute_device,
    get_loaded_kronos,
    load_kronos_once,
    resolve_or_download_model_dir,
    unload_kronos_cache,
)

__all__ = [
    "LoadedKronos",
    "detect_compute_device",
    "get_loaded_kronos",
    "load_kronos_once",
    "resolve_or_download_model_dir",
    "unload_kronos_cache",
]
