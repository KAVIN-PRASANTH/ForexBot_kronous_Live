"""Singleton Amazon Chronos-3 loader with persistent caching under `models/chronos`."""
from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

from huggingface_hub import snapshot_download

from config.model_config import resolve_hf_repo
from config.settings import Settings, get_settings
from src.forecasting.kronos.loader import detect_compute_device
from src.utils.logger import get_logger

logger = get_logger("forecasting.chronos.loader")

_CHRONOS_LOAD_LOCK = threading.Lock()
_CHRONOS_CACHE: Dict[Tuple[str, str], "LoadedChronos"] = {}


def _ensure_chronos_on_path(chronos_repo_dir: Path) -> None:
    src_dir = chronos_repo_dir.resolve() / "src"
    if src_dir.exists() and str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))


@dataclass
class LoadedChronos:
    pipeline: object
    model_repo: str
    model_short_name: str
    device: str
    max_context: int
    load_time_seconds: float
    cuda_available: bool
    gpu_name: Optional[str] = None


def resolve_or_download_chronos_dir(repo_id: str, settings: Settings) -> Path:
    """Return local cached Chronos directory under `models/chronos`, downloading if missing."""
    settings.configure_hf_env()
    slug = repo_id.replace("/", "--")
    local_dir = settings.chronos_cache_dir / slug
    if (local_dir / "config.json").exists():
        return local_dir

    logger.info("Downloading Chronos Hugging Face repository '%s' into %s...", repo_id, local_dir)
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(local_dir),
        cache_dir=str(settings.hf_cache_dir),
    )
    return local_dir


def load_chronos_once(
    settings: Optional[Settings] = None,
    *,
    model_name: Optional[str] = None,
    device: Optional[str] = None,
) -> LoadedChronos:
    cfg = settings or get_settings()
    cfg.configure_hf_env()
    resolved_model = resolve_hf_repo(model_name or cfg.chronos_model)
    resolved_device, cuda_ok, gpu_name = detect_compute_device(device or cfg.chronos_device)
    device_map = "cuda" if resolved_device.startswith("cuda") else resolved_device
    cache_key = (resolved_model, device_map)

    with _CHRONOS_LOAD_LOCK:
        cached = _CHRONOS_CACHE.get(cache_key)
        if cached is not None:
            return cached

        _ensure_chronos_on_path(cfg.chronos_repo_dir)
        from chronos import BaseChronosPipeline, Chronos3Pipeline  # type: ignore

        t0 = time.perf_counter()
        local_dir = resolve_or_download_chronos_dir(resolved_model, cfg)
        try:
            pipeline = Chronos3Pipeline.from_pretrained(str(local_dir), device_map=device_map)
        except Exception:
            pipeline = BaseChronosPipeline.from_pretrained(str(local_dir), device_map=device_map)
        load_s = time.perf_counter() - t0
        max_ctx = int(getattr(pipeline, "model_context_length", 32768))
        short_name = resolved_model.split("/")[-1]
        loaded = LoadedChronos(
            pipeline=pipeline,
            model_repo=resolved_model,
            model_short_name=short_name,
            device=device_map,
            max_context=max_ctx,
            load_time_seconds=round(load_s, 4),
            cuda_available=cuda_ok,
            gpu_name=gpu_name,
        )
        _CHRONOS_CACHE[cache_key] = loaded
        logger.info(
            "Loaded %s on device=%s (cuda=%s) in %.3fs",
            resolved_model,
            loaded.device,
            cuda_ok,
            load_s,
        )
        return loaded


def unload_chronos_cache() -> None:
    with _CHRONOS_LOAD_LOCK:
        _CHRONOS_CACHE.clear()

