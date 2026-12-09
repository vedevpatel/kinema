"""Reproduce the control matrix in docs/methodology.md.

For every defect the synthetic generator can plant, build the dataset with
several seeds, run the full check suite, and record which checks react. A
check "reacts" when it reports WARN or FAIL on the defective dataset but not
on the clean control built with the same seed. The clean controls also give
the false-alarm rate: how often any check raises WARN or FAIL on clean data.

Usage: python scripts/validation_matrix.py [--seeds 5] [--episodes 24] > docs/methodology-matrix.md
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from kinema.fixtures.synth import KNOWN_DEFECTS, make_dataset

BAD = ("WARN", "FAIL")
# what each defect needs in order to be plantable or visible
BUILD = {
    "stale-file-pointer": {"shards": 2},
    "missing-video-file": {"cameras": ["observation.images.top"]},
}
CLI = {"deployment": ["--policy", "pi0"]}
# provenance findings are informational by design: INFO counts as a reaction there
LEVELS = {"f32-naive-episode-stats": ("INFO", "WARN", "FAIL")}


def run(defects: list[str], seed: int, episodes: int, tmp: Path):
    root = tmp / f"d-{'-'.join(defects) or 'clean'}-{seed}"
    make_dataset(root, episodes=episodes, defects=defects, seed=seed, **BUILD.get(defects[0], {}) if defects else {})
    out = tmp / f"{root.name}.json"
    subprocess.run([sys.executable, "-m", "kinema.cli", "check", str(root), "--json", str(out),
                    *(CLI.get(defects[0], []) if defects else [])],
                   capture_output=True, text=True, check=False)
    report = json.loads(out.read_text())
    return {c["id"]: c["verdict"] for c in report["checks"]}, report["score"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=24)
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        clean = {s: run([], s, a.episodes, tmp) for s in range(a.seeds)}
        alarms = sorted({c for v, _ in clean.values() for c, x in v.items() if x in BAD})
        clean_alarm_runs = sum(any(x in BAD for x in v.values()) for v, _ in clean.values())
        print("| planted defect | runs where a check reacted | checks that reacted | score, clean mean to defect mean |")
        print("|---|---|---|---|")
        for d in KNOWN_DEFECTS:
            hits: dict[str, int] = {}
            reacted = 0
            scores = []
            for s in range(a.seeds):
                try:
                    v, sc = run([d], s, a.episodes, tmp)
                except Exception as e:  # noqa: BLE001 - report, never hide
                    print(f"| {d} | error: {e} | | |")
                    break
                scores.append(sc)
                lv = LEVELS.get(d, BAD)
                new = [c for c, x in v.items() if x in lv and clean[s][0].get(c) not in lv]
                reacted += bool(new)
                for c in new:
                    hits[c] = hits.get(c, 0) + 1
            else:
                cm = sum(sc for _, sc in clean.values()) / a.seeds
                names = ", ".join(f"`{c}` ({n}/{a.seeds})" for c, n in sorted(hits.items(), key=lambda kv: -kv[1])) or "none"
                print(f"| {d} | {reacted}/{a.seeds} | {names} | {cm:.0f} to {sum(scores) / len(scores):.0f} |")
        print()
        print(f"Clean controls: {a.seeds} seeds, {clean_alarm_runs} with at least one WARN or FAIL"
              + (f" (checks: {', '.join(f'`{c}`' for c in alarms)})." if alarms else "."))


if __name__ == "__main__":
    main()
