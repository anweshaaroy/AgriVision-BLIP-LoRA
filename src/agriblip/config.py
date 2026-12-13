"""Tiny YAML config loader with attribute access and ``key.sub=value`` overrides."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Cfg(dict):
    """dict with attribute access (recursively)."""

    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return Cfg(v) if isinstance(v, dict) and not isinstance(v, Cfg) else v

    def __setattr__(self, k, v):
        self[k] = v

    def to_dict(self):
        return copy.deepcopy(dict(self))


def _set(d: dict, dotted: str, value):
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def load_config(path: str | Path, overrides: list[str] | None = None) -> Cfg:
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = PROJECT_ROOT / path
    with open(path) as fh:
        raw = yaml.safe_load(fh)
    for ov in overrides or []:
        k, v = ov.split("=", 1)
        _set(raw, k, yaml.safe_load(v))
    # resolve relative paths against the project root
    for k, v in raw.get("paths", {}).items():
        p = Path(v)
        raw["paths"][k] = str(p if p.is_absolute() else PROJECT_ROOT / p)
    return _deep(raw)


def _deep(x):
    if isinstance(x, dict):
        return Cfg({k: _deep(v) for k, v in x.items()})
    if isinstance(x, list):
        return [_deep(v) for v in x]
    return x
