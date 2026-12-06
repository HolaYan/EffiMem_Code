"""Bootstrap standard deviation of every complete run's mean score.

Items (tasks/questions) are resampled with replacement 10,000 times (seed 0);
the reported sd is the standard deviation of the resampled means, in
percentage points. AndroTMem runs get first-FINISH (F, ATM-F) and the official
replay-to-end rule (R, ATM-R) next to the primary score (S). Paper tables use
the latest complete run of each name."""
import glob
import json
import os
import re
import sys

import numpy as np

ROOT = os.environ.get("RUNS", "runs")
OUT = os.environ.get("OUT", "runs/boot_sd.json")
N_BOOT = 10000


def boot(x):
    x = np.asarray(x, float)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(x), (N_BOOT, len(x)))
    return 100 * x.mean(), 100 * x[idx].mean(1).std(ddof=1)


rows = []
for r in sorted(glob.glob(ROOT + "/v*_2026*")):
    name = os.path.basename(r)
    m = re.match(r"(.*)_(2026\d{4}-\d{6})_[0-9a-f]+$", name)
    if not m or not os.path.exists(r + "/summary.json"):
        continue
    if not re.match(r"v(9|9r2|10|11|12)_", name) or "_labels_" in name:
        continue
    files = glob.glob(r + "/episodes/*.json")
    if not files:
        continue
    ff, sc, off = [], [], []
    for f in files:
        e = json.load(open(f))
        if "score_first_finish" in e and e["score_first_finish"] is not None:
            ff.append(e["score_first_finish"])
        sc.append(e.get("score") or 0.0)
        if e.get("score_official") is not None:
            off.append(e["score_official"])
    row = {"run": m.group(1), "ts": m.group(2), "n": len(files)}
    row["score"], row["score_sd"] = boot(sc)
    if len(ff) == len(files):
        row["ff"], row["ff_sd"] = boot(ff)
    if len(off) == len(files):
        row["official"], row["official_sd"] = boot(off)
    rows.append(row)
    f = f"  F={row['ff']:5.1f}±{row['ff_sd']:.1f}" if "ff" in row else ""
    f += f"  R={row['official']:5.1f}±{row['official_sd']:.1f}" if "official" in row else ""
    print(f"{row['run']:52s} {row['ts']} n={row['n']:3d} S={row['score']:5.1f}±{row['score_sd']:.1f}{f}", flush=True)
json.dump(rows, open(OUT, "w"), indent=1)
print("wrote", OUT, len(rows), file=sys.stderr)
