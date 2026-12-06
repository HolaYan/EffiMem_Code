"""Pack legacy requests/<call_id>.json files into the per-episode gzip packs the recorder now writes
(2026-11-01; one file per call exhausted the scratch inode quota). Lossless: every record is read back from its pack
and compared before the originals are removed. Usage: pack_requests.py RUN_DIR [RUN_DIR ...]"""
from __future__ import annotations

import collections
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vagent.profiling.recorder import request_pack  # noqa: E402


def pack_run(run_dir: Path) -> tuple[int, int]:
    files = sorted((run_dir / "requests").glob("*.json"))
    if not files:
        return 0, 0
    ep_of = {}
    if (run_dir / "calls.jsonl").exists():
        for line in open(run_dir / "calls.jsonl"):
            if line.strip():
                r = json.loads(line)
                ep_of[r["call_id"]] = r.get("episode_id")
    groups = collections.defaultdict(list)
    for f in files:
        groups[ep_of.get(f.stem)].append(f)
    n = 0
    for ep, fs in groups.items():
        path = request_pack(run_dir, ep)
        have = set()
        if path.exists():
            with gzip.open(path, "rt") as g:
                have = {json.loads(l)["call_id"] for l in g if l.strip()}
        recs = {}
        for f in fs:
            if f.stem not in have:
                recs[f.stem] = {"call_id": f.stem, **json.load(open(f))}
        with open(path, "ab") as out:
            out.write(gzip.compress("".join(json.dumps(r, default=str, separators=(",", ":")) + "\n"
                                            for r in recs.values()).encode(), compresslevel=6))
        with gzip.open(path, "rt") as g:
            back = {(r := json.loads(l))["call_id"]: r for l in g if l.strip()}
        for f in fs:
            if f.stem not in back or back[f.stem] != {"call_id": f.stem, **json.load(open(f))}:
                raise RuntimeError(f"pack mismatch for {f}")
        for f in fs:
            f.unlink()
        n += len(fs)
    return n, len(groups)


if __name__ == "__main__":
    tot = 0
    for d in sys.argv[1:]:
        try:
            n, g = pack_run(Path(d))
        except Exception as e:  # keep going; the run keeps its legacy files
            print(f"FAIL {d}: {e}", flush=True)
            continue
        tot += n
        if n:
            print(f"{d}: {n} files -> {g} packs", flush=True)
    print(f"total files removed: {tot}")
