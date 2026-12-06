"""Shared loader for the rated-passage reanalysis scripts (run from the repo root)."""

from __future__ import annotations

import glob
import json
import os
from typing import Any

from vitality.study.build_study import passage_uid

Record = dict[str, Any]


def load_rated(study_dir: str = "study") -> tuple[dict[str, Record], dict[str, Record], dict[str, Record]]:
    """(key, ratings, passage uid -> longrun record) over outputs/longrun_*/longrun.jsonl."""
    with open(os.path.join(study_dir, "key.json"), encoding="utf-8") as fh:
        key = json.load(fh)
    with open(os.path.join(study_dir, "ratings_claude.json"), encoding="utf-8") as fh:
        ratings = json.load(fh)["ratings"]
    records: dict[str, Record] = {}
    for path in glob.glob("outputs/longrun_*/longrun.jsonl"):
        run = os.path.basename(os.path.dirname(path))
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                records[passage_uid(rec, run)] = rec
    return key, ratings, records
