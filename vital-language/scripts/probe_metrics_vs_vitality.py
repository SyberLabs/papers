"""Probe: which generation statistics track (my) felt vitality?

Tests GPT's "multifractality != entropy" claim by putting surprisal WIDTH
(noisy per-passage MFDFA), surprisal MEAN (entropy proxy), surprisal STD
(burstiness), and perplexity side by side against vitality ratings.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vitality.study.rated import load_rated

key, rt, records = load_rated()
# uid -> (mean_surprisal, std_surprisal)
sm = {u: (r["surface"]["surprisal_mean"], r["surface"]["surprisal_std"]) for u, r in records.items()}

rows = []
for u, rr in rt.items():
    if u not in key or u not in sm:
        continue
    w = key[u]["surprisal_width"]
    if not np.isfinite(w):
        continue
    mean_s, std_s = sm[u]
    rows.append((w, mean_s, std_s, key[u]["self_perplexity"], rr["scores"]["vitality"]))

W, MS, SS, P, V = map(np.array, zip(*rows))


def c(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return round(float(np.corrcoef(a[m], b[m])[0, 1]), 3)


print(f"n={len(W)}")
print("vitality vs surprisal WIDTH (multifractal-ish):", c(W, V))
print("vitality vs surprisal MEAN  (entropy proxy)   :", c(MS, V))
print("vitality vs surprisal STD   (burstiness)      :", c(SS, V))
print("vitality vs perplexity                        :", c(P, V))
print("--- are width and entropy the same axis? ---")
print("width vs mean-surprisal:", c(W, MS))
print("width vs std-surprisal :", c(W, SS))
