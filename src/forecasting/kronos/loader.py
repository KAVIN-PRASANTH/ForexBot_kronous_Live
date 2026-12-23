"""Singleton Kronos model & tokenizer loader using `repositories/Kronos` and `models/kronos`."""
from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
from huggingface_hub import snapshot_download

from config.model_config import resolve_hf_repo
from config.settings import Settings, get_settings
from src.utils.logger import get_logger

logger = get_logger("forecasting.kronos.loader")

_LOAD_LOCK = threading.Lock()
_LOADED_CACHE: Dict[Tuple[str, str, str], "LoadedKronos"] = {}


def _ensure_kronos_on_path(kronos_repo_dir: Path) -> None:
    repo_str = str(kronos_repo_dir.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)


def detect_compute_device(requested: str = "auto") -> Tuple[str, bool, Optional[str]]:
    """Resolve PyTorch device ('cuda:0', 'mps', or 'cpu') and report GPU availability."""
    req = (requested or "auto").strip().lower()
    cuda_available = bool(torch.cuda.is_available())
    gpu_name: Optional[str] = None
    if cuda_available:
        try:
            gpu_name = torch.cuda.get_device_name(0)
        except Exception:
            gpu_name = "NVIDIA CUDA GPU"

    if req == "auto":
        if cuda_available:
            return "cuda:0", True, gpu_name
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps", False, "Apple MPS"
        return "cpu", False, None

    if req.startswith("cuda") and not cuda_available:
        logger.warning("Requested CUDA device '%s' but CUDA is unavailable; falling back to CPU.", requested)
        return "cpu", False, None

    return req, cuda_available, gpu_name


@dataclass
class LoadedKronos:
    predictor: object
    model_repo: str
    tokenizer_repo: str
    model_short_name: str
    device: str
    max_context: int
    load_time_seconds: float
    cuda_available: bool
    gpu_name: Optional[str] = None


def resolve_or_download_model_dir(repo_id: str, settings: Settings) -> Path:
    """Return local cached directory under `models/kronos`, downloading if missing."""
    settings.configure_hf_env()
    slug = repo_id.replace("/", "--")
    local_dir = settings.kronos_cache_dir / slug
    if (local_dir / "config.json").exists():
        return local_dir

    logger.info("Downloading Kronos Hugging Face repository '%s' into %s...", repo_id, local_dir)
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(local_dir),
        cache_dir=str(settings.hf_cache_dir),
    )
    return local_dir


def load_kronos_once(
    settings: Optional[Settings] = None,
    *,
    model_name: Optional[str] = None,
    tokenizer_name: Optional[str] = None,
    device: Optional[str] = None,
) -> LoadedKronos:
    """Load Kronos tokenizer + model once and reuse across all predictions."""
    cfg = settings or get_settings()
    cfg.configure_hf_env()

    resolved_model = resolve_hf_repo(model_name or cfg.kronos_model)
    if tokenizer_name:
        resolved_tokenizer = resolve_hf_repo(tokenizer_name)
    elif resolved_model == cfg.kronos_model:
        resolved_tokenizer = cfg.resolved_kronos_tokenizer
    elif resolved_model == "NeoQuasar/Kronos-mini":
        resolved_tokenizer = "NeoQuasar/Kronos-Tokenizer-2k"
    else:
        resolved_tokenizer = "NeoQuasar/Kronos-Tokenizer-base"

    resolved_device, cuda_ok, gpu_name = detect_compute_device(device or cfg.effective_kronos_device)
    cache_key = (resolved_model, resolved_tokenizer, resolved_device)

    with _LOAD_LOCK:
        cached = _LOADED_CACHE.get(cache_key)
        if cached is not None:
            return cached

        _ensure_kronos_on_path(cfg.kronos_repo_dir)
        from model import Kronos, KronosPredictor, KronosTokenizer  # type: ignore

        t0 = time.perf_counter()
        tok_dir = resolve_or_download_model_dir(resolved_tokenizer, cfg)
        mdl_dir = resolve_or_download_model_dir(resolved_model, cfg)

        tokenizer = KronosTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
        model = Kronos.from_pretrained(str(mdl_dir), local_files_only=True)
        tokenizer.eval()
        model.eval()

        max_ctx = 2048 if resolved_model == "NeoQuasar/Kronos-mini" else 512
        predictor = KronosPredictor(
            model=model,
            tokenizer=tokenizer,
            device=resolved_device,
            max_context=max_ctx,
            clip=cfg.kronos_clip,
        )
        load_s = time.perf_counter() - t0
        short_name = resolved_model.split("/")[-1]
        loaded = LoadedKronos(
            predictor=predictor,
            model_repo=resolved_model,
            tokenizer_repo=resolved_tokenizer,
            model_short_name=short_name,
            device=str(predictor.device),
            max_context=max_ctx,
            load_time_seconds=round(load_s, 4),
            cuda_available=cuda_ok,
            gpu_name=gpu_name,
        )
        _LOADED_CACHE[cache_key] = loaded
        logger.info(
            "Loaded %s + %s on device=%s (cuda=%s) in %.3fs",
            resolved_model,
            resolved_tokenizer,
            loaded.device,
            cuda_ok,
            load_s,
        )
        return loaded


def get_loaded_kronos(settings: Optional[Settings] = None) -> LoadedKronos:
    return load_kronos_once(settings=settings)


def unload_kronos_cache() -> None:
    with _LOAD_LOCK:
        _LOADED_CACHE.clear()

