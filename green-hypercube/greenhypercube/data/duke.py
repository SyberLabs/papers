"""Dr. Duke's phytochemistry via a CC0 Hugging Face mirror -> the ``chemicals`` table.

The USDA bulk archive blocks unattended downloads; ``duke_offline`` reads a
manually downloaded copy instead. ``requests`` is imported lazily.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..utils import get_logger
from . import schema

log = get_logger("data.duke")

# Cleaned, PubChem/ChEMBL-cross-referenced mirror of Dr. Duke's records (CC0).
DUKE_HF_PARQUET = (
    "https://huggingface.co/datasets/wirthal1990-tech/USDA-Phytochemical-Database-JSON"
    "/resolve/main/ethno_sample_400.parquet"
)


def load_mirror(cache_dir: Path) -> pd.DataFrame:
    """Load the Dr. Duke's mirror (cached locally after first download).

    Returns a frame with columns: plant_species, chemical, application,
    pubchem_cid, canonical_smiles, chembl_bioactivity_count. ``application`` is
    the documented ethnobotanical use (kept for optional analysis, NOT used for
    reward); the reward is derived independently from measured ChEMBL potency.
    """
    import requests  # lazy

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    local = cache_dir / "duke_mirror.parquet"
    if not local.exists():
        log.info("downloading Dr. Duke's mirror from Hugging Face")
        r = requests.get(DUKE_HF_PARQUET, headers={"User-Agent": "greenhypercube"}, timeout=120)
        r.raise_for_status()
        local.write_bytes(r.content)
    df = pd.read_parquet(local)
    keep = [c for c in [
        "plant_species", "chemical", "application", "pubchem_cid",
        "canonical_smiles", "chembl_bioactivity_count",
    ] if c in df.columns]
    df = df[keep].dropna(subset=["plant_species", "chemical"]).reset_index(drop=True)
    df["plant_species"] = df["plant_species"].astype(str).str.strip()
    df["chemical"] = df["chemical"].astype(str).str.strip()
    log.info("Duke mirror: %d rows, %d distinct species",
             len(df), df["plant_species"].nunique())
    return df


def chemicals_table(mirror: pd.DataFrame, name_to_id: dict[str, int]) -> pd.DataFrame:
    """Build the normalized ``chemicals`` (CUE) table from the mirror."""
    rows = []
    for _, r in mirror.iterrows():
        sid = name_to_id.get(str(r["plant_species"]).strip())
        if sid is None:
            continue
        chem = str(r["chemical"]).strip()
        rows.append(
            {
                "species_id": sid,
                "chemical": chem,
                "chem_class": _guess_class(chem),
                "amount": 1.0,
            }
        )
    return pd.DataFrame(rows, columns=schema.TABLES["chemicals"]).drop_duplicates()


_CLASS_KEYWORDS = {
    "alkaloid": "alkaloid",
    "terpen": "terpene",
    "oil": "essential_oil",
    "tannin": "tannin",
    "flavon": "flavonoid",
    "glycerid": "glycoside",
    "glycos": "glycoside",
    "saponin": "saponin",
    "phenol": "phenol",
}


def _guess_class(chemical: str) -> str:
    low = chemical.lower()
    for kw, cls in _CLASS_KEYWORDS.items():
        if kw in low:
            return cls
    return "phenol"  # default coarse bucket
