"""Logging, seeded RNG and the Parquet cache that every data adapter writes to."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.Generator


def make_rng(seed: int) -> RNG:
    return np.random.default_rng(seed)


def get_logger(name: str = "greenhypercube") -> logging.Logger:
    """Package logger; the stderr handler is installed once."""
    root = logging.getLogger("greenhypercube")
    if not root.handlers:
        handler = logging.StreamHandler(stream=sys.stderr)
        handler.setFormatter(
            logging.Formatter(fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", datefmt="%H:%M:%S")
        )
        root.setLevel(logging.INFO)
        root.addHandler(handler)
        root.propagate = False
    return logging.getLogger(name if name.startswith("greenhypercube") else f"greenhypercube.{name}")


log = get_logger("cache")


class ParquetCache:
    """A directory of named Parquet tables plus newick text files."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)

    def path(self, name: str, suffix: str = "parquet") -> Path:
        return self.dir / f"{name}.{suffix}"

    def has(self, name: str, suffix: str = "parquet") -> bool:
        return self.path(name, suffix).exists()

    def write_table(self, name: str, df: pd.DataFrame) -> Path:
        p = self.path(name)
        df.to_parquet(p, index=False)
        log.info("cached table '%s' (%d rows) -> %s", name, len(df), p)
        return p

    def read_table(self, name: str) -> pd.DataFrame:
        p = self.path(name)
        if not p.exists():
            raise FileNotFoundError(f"cache table '{name}' not found at {p}")
        return pd.read_parquet(p)

    def write_text(self, name: str, text: str, suffix: str = "nwk") -> Path:
        p = self.path(name, suffix)
        p.write_text(text, encoding="utf-8")
        log.info("cached text '%s' -> %s", name, p)
        return p

    def read_text(self, name: str, suffix: str = "nwk") -> str:
        p = self.path(name, suffix)
        if not p.exists():
            raise FileNotFoundError(f"cache text '{name}' not found at {p}")
        return p.read_text(encoding="utf-8")
