#!/usr/bin/env python3
"""Result parity of two `sculta` binaries over every script corpus in the repository.

Runs each script with `sculta eval --strict` on a baseline binary and a candidate binary,
then compares every reported part: watertight / non-manifold / boundary flags, Euler genus,
volume, and bounding box. The candidate is also run twice with a `.glb` export so that its
exports can be checked for byte-for-byte determinism.

Corpora: `bench/csg/*.sculta`, `tests/e2e/fixtures/*.sculta`, `examples/**/*.sculta`, and the
scripts embedded in `bench/stress_matrix_100.py` / `bench/stress_matrix_scenes.py` (plus
their incremental-edit follow-ups). The stress-matrix modules import `numpy`, `tiktoken` and
`trimesh` at the top; these are stubbed when missing because only the script text is needed.

    python3 bench/csg_parity.py --baseline /path/to/main/sculta [--candidate target/release/sculta]
"""
from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PART_RE = re.compile(
    r"^- (?P<name>[^:]+): V=\d+ F=\d+ WT=(?P<wt>\w+) NM=(?P<nm>\d+) B=(?P<b>\d+) g=(?P<g>-?\d+)"
    r" vol=(?P<vol>-?[\d.]+) bbox=(?P<bbox>\[[^\]]*\]\.\.\[[^\]]*\])"
)


def stress_scripts() -> list[tuple[str, str]]:
    for mod in ("numpy", "tiktoken", "trimesh"):
        try:
            __import__(mod)
        except ImportError:
            stub = types.ModuleType(mod)
            stub.__getattr__ = lambda _name: (lambda *a, **k: None)  # type: ignore[attr-defined]
            sys.modules[mod] = stub
    sys.path.insert(0, str(ROOT / "bench"))
    out: list[tuple[str, str]] = []
    for mod_name in ("stress_matrix_scenes", "stress_matrix_100"):
        try:
            mod = __import__(mod_name)
        except Exception as exc:  # noqa: BLE001 - report and keep going with other corpora
            print(f"warning: cannot import {mod_name}: {exc}", file=sys.stderr)
            continue
        for fn_name in sorted(n for n in dir(mod) if n.startswith("build_")):
            fn = getattr(mod, fn_name)
            if fn.__module__ != mod_name:
                continue
            try:
                cases = fn()
            except TypeError:
                continue
            for c in cases:
                code = getattr(c, "code", None)
                if not isinstance(code, str):
                    continue
                out.append((f"{mod_name}:{c.id}", code))
                if getattr(c, "inc_edit", None):
                    out.append((f"{mod_name}:{c.id}+edit", code + "\n" + c.inc_edit))
    seen: set[str] = set()
    uniq = []
    for name, code in out:
        if name not in seen:
            seen.add(name)
            uniq.append((name, code))
    return uniq


def file_scripts() -> list[tuple[str, str]]:
    paths = sorted((ROOT / "bench" / "csg").glob("*.sculta"))
    paths += sorted((ROOT / "tests" / "e2e" / "fixtures").glob("*.sculta"))
    paths += sorted((ROOT / "examples").rglob("*.sculta"))
    return [(str(p.relative_to(ROOT)), p.read_text()) for p in paths]


def run(binary: str, code: str, glb: Path | None = None) -> tuple[bool, dict, str]:
    args = [binary, "eval", "--strict", "--scene"]
    if glb is not None:
        args += ["--out", str(glb)]
    try:
        p = subprocess.run(args, input=code, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return False, {}, "timeout"
    text = p.stdout + p.stderr
    ok = text.lstrip().startswith("OK")
    parts = {}
    for line in text.splitlines():
        m = PART_RE.match(line.strip())
        if m:
            parts[m["name"]] = m.groupdict()
    return ok, parts, text.strip().splitlines()[0] if text.strip() else ""


def vol_close(a: str, b: str) -> bool:
    x, y = float(a), float(b)
    return abs(x - y) <= max(2e-3, 1e-5 * max(abs(x), abs(y)))


def bbox_close(a: str, b: str) -> bool:
    xs = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", a)]
    ys = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", b)]
    return len(xs) == len(ys) and all(abs(x - y) <= max(2e-2, 1e-4 * max(abs(x), abs(y))) for x, y in zip(xs, ys))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--candidate", default=str(ROOT / "target" / "release" / "sculta"))
    ap.add_argument("--only", help="substring filter on script names")
    args = ap.parse_args()

    scripts = file_scripts() + stress_scripts()
    if args.only:
        scripts = [s for s in scripts if args.only in s[0]]
    fails: list[str] = []
    tmp = Path(tempfile.mkdtemp(prefix="sculta_parity_"))
    for i, (name, code) in enumerate(scripts):
        b_ok, b_parts, b_head = run(args.baseline, code)
        g1, g2 = tmp / "a.glb", tmp / "b.glb"
        c_ok, c_parts, c_head = run(args.candidate, code, g1)
        problems = []
        if b_ok != c_ok:
            problems.append(f"status base={b_head!r} new={c_head!r}")
        elif c_ok:
            for part, bp in b_parts.items():
                cp = c_parts.get(part)
                if cp is None:
                    problems.append(f"{part}: missing")
                    continue
                for k in ("wt", "nm", "b", "g"):
                    if bp[k] != cp[k]:
                        problems.append(f"{part}: {k} {bp[k]} -> {cp[k]}")
                if not vol_close(bp["vol"], cp["vol"]):
                    problems.append(f"{part}: vol {bp['vol']} -> {cp['vol']}")
                if not bbox_close(bp["bbox"], cp["bbox"]):
                    problems.append(f"{part}: bbox {bp['bbox']} -> {cp['bbox']}")
            for part in c_parts:
                if part not in b_parts:
                    problems.append(f"{part}: extra")
            for part, cp in c_parts.items():
                if cp["wt"] != "ok" or cp["nm"] != "0" or cp["b"] != "0":
                    if part in b_parts and b_parts[part]["wt"] == cp["wt"]:
                        continue  # same (open) topology on both sides, e.g. a deliberate surface
                    problems.append(f"{part}: not a closed manifold ({cp['wt']} NM={cp['nm']} B={cp['b']})")
            if g1.exists():
                run(args.candidate, code, g2)
                h1 = hashlib.sha256(g1.read_bytes()).hexdigest()
                h2 = hashlib.sha256(g2.read_bytes()).hexdigest() if g2.exists() else ""
                if h1 != h2:
                    problems.append("glb export not deterministic")
        for g in (g1, g2):
            g.unlink(missing_ok=True)
        status = "ok" if not problems else "FAIL"
        print(f"[{i + 1:3}/{len(scripts)}] {status:4} {name}" + ("" if not problems else "\n      " + "\n      ".join(problems)))
        if problems:
            fails.append(name)
    print(f"\n{len(scripts) - len(fails)}/{len(scripts)} scripts match the baseline")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
