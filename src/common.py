"""Shared helpers: config loading, paths, logging."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"


def load_config(path: Path | str = CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_path(cfg: dict, key: str, create: bool = False) -> Path:
    """Resolve a path from cfg['paths'] relative to the repo root."""
    p = ROOT / cfg["paths"][key]
    if create:
        p.mkdir(parents=True, exist_ok=True)
    return p


def setup_logging(step: str, cfg: dict | None = None) -> logging.Logger:
    """Log to console and logs/<step>.log."""
    cfg = cfg or load_config()
    log_dir = get_path(cfg, "logs", create=True)
    logger = logging.getLogger(step)
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        fh = logging.FileHandler(log_dir / f"{step}.log", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(sh)
        logger.addHandler(fh)
    return logger
