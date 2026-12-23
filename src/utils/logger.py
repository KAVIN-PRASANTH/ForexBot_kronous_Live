"""Structured logging with automatic credential redaction and JSONL error persistence."""
from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Dict, List, Optional

SENSITIVE_PATTERNS = [
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE),
    re.compile(r"(pat_[A-Za-z0-9._\-]+)", re.IGNORECASE),
    re.compile(r"(cfut_[A-Za-z0-9._\-]+)", re.IGNORECASE),
    re.compile(r"([?&](?:otp|token|secret)=)([^&\s]+)", re.IGNORECASE),
    re.compile(r"(token|password|secret|api[_-]?key|auth_token|ssid)([\"'=:\s]+)([^\s,\"'}]+)", re.IGNORECASE),
]

_RUNTIME_SECRETS: List[str] = []


def register_secret(secret: Optional[str]) -> None:
    """Register an exact secret string so it is always redacted from all logs."""
    if secret and len(secret.strip()) >= 6:
        val = secret.strip()
        if val not in _RUNTIME_SECRETS:
            _RUNTIME_SECRETS.append(val)


def redact_sensitive(text: str) -> str:
    masked = str(text)
    for secret in _RUNTIME_SECRETS:
        if secret in masked:
            masked = masked.replace(secret, "***REDACTED***")
    masked = SENSITIVE_PATTERNS[0].sub(r"\1***REDACTED***", masked)
    masked = SENSITIVE_PATTERNS[1].sub("***REDACTED_PAT***", masked)
    masked = SENSITIVE_PATTERNS[2].sub("***REDACTED_CF***", masked)
    masked = SENSITIVE_PATTERNS[3].sub(r"\1***REDACTED***", masked)
    masked = SENSITIVE_PATTERNS[4].sub(r"\1\2***REDACTED***", masked)
    return masked


class RedactingFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        msg = super().format(record)
        return redact_sensitive(msg)


class JsonlErrorHandler(logging.Handler):
    """Persist ERROR+ log records as structured JSONL for post-run audit."""

    def __init__(self, error_log_path: Path):
        super().__init__(level=logging.ERROR)
        self.error_log_path = Path(error_log_path)
        self.error_log_path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            payload: Dict[str, Any] = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "level": record.levelname,
                "logger": record.name,
                "message": redact_sensitive(record.getMessage()),
            }
            if record.exc_info:
                payload["exception"] = redact_sensitive(logging.Formatter().formatException(record.exc_info))
            with open(self.error_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception:
            self.handleError(record)


def configure_logging(
    level: str = "INFO",
    logs_dir: Optional[Path] = None,
    console: bool = True,
) -> None:
    root = logging.getLogger("kronos_research")
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    root.propagate = False
    root.handlers.clear()

    fmt = RedactingFormatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")

    if console:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(fmt)
        root.addHandler(stream_handler)

    if logs_dir is not None:
        logs_dir = Path(logs_dir)
        logs_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            logs_dir / "kronos_system.log",
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(fmt)
        root.addHandler(file_handler)
        root.addHandler(JsonlErrorHandler(logs_dir / "errors.jsonl"))


def get_logger(name: str) -> logging.Logger:
    if not name.startswith("kronos_research"):
        return logging.getLogger(f"kronos_research.{name}")
    return logging.getLogger(name)

