#!/usr/bin/env python3
"""CSG wall-time benchmark: multi-hole plates, sequential cuts, milling-style edits.

Runs every `bench/csg/*.sculta` workload through `sculta eval --strict` several times and
reports the median in-process eval time (the `OK [x ms]` the CLI prints, so process start-up
is excluded), plus the invariants of the last part (WT/NM/B/genus/volume).

Compare two builds (e.g. `main` vs a branch):

    python3 bench/csg_bench.py --bin target/release/sculta --baseline /path/to/main/sculta

Every run must report `WT=ok NM=0 B=0`; with `--baseline`, volumes and genus must also match
the baseline build (volume to 1e-6 relative), so a speed-up can never hide a wrong result.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKLOADS = ROOT / "csg"
OK_RE = re.compile(r"^OK \[([0-9.]+)ms\]")
PART_RE = re.compile(
    r"^- (\S+): V=(\d+) F=(\d+) WT=(\S+) NM=(\d+) B=(\d+) g=(-?\d+) vol=([-0-9.e+]+)"
)


def run_once(binary: str, script: Path) -> dict:
    proc = subprocess.run(
        [binary, "eval", "--strict", str(script)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    out = proc.stdout + proc.stderr
    lines = out.splitlines()
    m = OK_RE.match(lines[0]) if lines else None
    if proc.returncode != 0 or not m:
        raise RuntimeError(f"{script.name}: eval failed\n{out}")
    parts = [PART_RE.match(l) for l in lines]
    parts = [p for p in parts if p]
    main_part = max(parts, key=lambda p: int(p.group(3)))
    return {
        "ms": float(m.group(1)),
        "part": main_part.group(1),
        "V": int(main_part.group(2)),
        "F": int(main_part.group(3)),
        "ok": all(p.group(4) == "ok" and p.group(5) == "0" and p.group(6) == "0" for p in parts),
        "genus": int(main_part.group(7)),
        "vol": float(main_part.group(8)),
        # Every part's (name, genus, volume), compared against the baseline build.
        "parts": [(p.group(1), int(p.group(7)), float(p.group(8))) for p in parts],
    }


def bench(binary: str, script: Path, reps: int) -> dict:
    runs = [run_once(binary, script) for _ in range(reps)]
    res = dict(runs[-1])
    res["ms"] = statistics.median(r["ms"] for r in runs)
    res["ok"] = all(r["ok"] for r in runs)
    res["deterministic"] = len({(r["V"], r["F"], r["vol"]) for r in runs}) == 1
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", default=str(ROOT.parent / "target/release/sculta"))
    ap.add_argument("--baseline", help="second sculta binary to compare against")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--only", help="substring filter on workload names")
    ap.add_argument("--json", help="write raw results to this file")
    args = ap.parse_args()

    scripts = sorted(WORKLOADS.glob("*.sculta"))
    if args.only:
        scripts = [s for s in scripts if args.only in s.stem]
    results = {}
    failures = 0
    hdr = "| workload | F | vol | new ms |" + (" base ms | speed-up |" if args.baseline else "")
    print(hdr)
    print("|" + "---|" * (hdr.count("|") - 1))
    for s in scripts:
        new = bench(args.bin, s, args.reps)
        row = f"| {s.stem} | {new['F']} | {new['vol']:.6g} | {new['ms']:.1f} |"
        entry = {"new": new}
        problems = []
        if not new["ok"]:
            problems.append("not watertight/manifold")
        if not new["deterministic"]:
            problems.append("non-deterministic")
        if args.baseline:
            base = bench(args.baseline, s, args.reps)
            entry["base"] = base
            row += f" {base['ms']:.1f} | {base['ms'] / max(new['ms'], 1e-9):.1f}x |"
            for (n_name, n_g, n_vol), (b_name, b_g, b_vol) in zip(new["parts"], base["parts"]):
                if n_name != b_name or n_g != b_g:
                    problems.append(f"{n_name}: genus {n_g} != baseline {b_name} {b_g}")
                elif abs(n_vol - b_vol) > 1e-6 * max(abs(b_vol), 1e-12):
                    problems.append(f"{n_name}: volume {n_vol} != baseline {b_vol}")
            if len(new["parts"]) != len(base["parts"]):
                problems.append("part count differs from baseline")
        if problems:
            failures += 1
            row += " **" + "; ".join(problems) + "**"
        print(row, flush=True)
        results[s.stem] = entry
    if args.baseline:
        tot_new = sum(r["new"]["ms"] for r in results.values())
        tot_base = sum(r["base"]["ms"] for r in results.values())
        print(f"\nTotal: {tot_base:.1f} ms -> {tot_new:.1f} ms ({tot_base / max(tot_new, 1e-9):.1f}x)")
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2) + "\n")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
