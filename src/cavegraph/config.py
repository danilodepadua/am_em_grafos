"""Carregamento de configuração YAML com herança simples (chave ``inherit``)."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path | None = None) -> dict:
    """Lê um YAML de configuração. Se ``path`` for None usa ``configs/default.yaml``."""
    path = Path(path) if path else ROOT / "configs" / "default.yaml"
    if not path.is_absolute() and not path.exists():
        path = ROOT / path
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("inherit", None)
    if parent:
        cfg = _merge(load_config(path.parent / parent), cfg)
    return cfg


def resolve(cfg: dict, key: str) -> Path:
    """Resolve um caminho de ``cfg['paths'][key]`` relativo à raiz do projeto."""
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else ROOT / p
