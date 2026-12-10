#!/usr/bin/env python3
"""Differential CSG fuzz: thousands of generated models, a candidate `sculta` against a baseline.

Every model is a seeded `Sculta-Pipe` script from one of four tiers:

* `analytic`: plates and discs with non-overlapping through holes, slots, blind pockets and
  bosses (flush, i.e. coplanar, or sunk), cut one by one or batched. Their exact volume is
  known in closed form, so both builds are also checked against it, not only against each other.
* `random`: random primitives (boxes, cylinders, cones, spheres, tori, pipes, extruded
  polygons) cut, added and intersected at random positions and orientations.
* `adversarial`: coplanar caps and faces, tangent and touching holes, repeated cuts, tools
  overlapping earlier holes by 1e-6..1e-2, faces and edges shared by both operands,
  near-parallel tools, grazing cylinders, tiny and huge tools, 128-facet curves, mm and km scales.
* `chain`: 30..100 sequential milling edits (overlapping holes, slots, counterbores, side
  holes, bosses, pockets) on one part.

Both builds run `sculta eval --strict --json`; per part the harness compares the strict status,
watertightness, non-manifold and boundary edges, genus, component count, volume, surface area and
bounding box. Every `--det-every`-th model is also exported twice to `.glb` by the candidate to
check byte-for-byte determinism.

    python3 bench/csg_fuzz.py --baseline /path/to/main/sculta --n 10000 --jobs 4 --out /tmp/fuzz
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def q(x: float, sig: int = 7) -> float:
    """Round to `sig` significant digits; the script and the oracle use the same value."""
    if x == 0:
        return 0.0
    return float(f"{x:.{sig}g}")


def f(x: float) -> str:
    return repr(float(x))


def poly_area(r: float, segs: int) -> float:
    s = max(3, min(128, segs))
    return 0.5 * s * r * r * math.sin(2 * math.pi / s)


def poly_perim(r: float, segs: int) -> float:
    s = max(3, min(128, segs))
    return 2 * s * r * math.sin(math.pi / s)


# ---------------------------------------------------------------------------------------------
# Tier: analytic (exact expected volume)
# ---------------------------------------------------------------------------------------------


def gen_analytic(rng: random.Random) -> tuple[str, dict | None, str]:
    scale = q(10 ** rng.uniform(-1.5, 2.5), 3)
    disc = rng.random() < 0.25
    t = q(scale * rng.uniform(0.05, 0.6))
    lines = []
    if disc:
        rad = q(scale * rng.uniform(1.0, 3.0))
        segs = rng.choice([24, 32, 48, 64, 96, 128])
        lines.append(f"p = cyl({f(rad)}, {f(t)}, segs={segs})")
        vol = poly_area(rad, segs) * t
        area = 2 * poly_area(rad, segs) + poly_perim(rad, segs) * t
        inr = rad * math.cos(math.pi / segs)

        def inside(x, y, rb, margin):
            return math.hypot(x, y) + rb <= inr - margin

        half = (inr, inr)
    else:
        w, d = q(scale * rng.uniform(1.0, 4.0)), q(scale * rng.uniform(1.0, 4.0))
        lines.append(f"p = box({f(w)}, {f(d)}, {f(t)})")
        vol = w * d * t
        area = 2 * w * d + 2 * (w + d) * t

        def inside(x, y, rb, margin):
            return abs(x) + rb <= w / 2 - margin and abs(y) + rb <= d / 2 - margin

        half = (w / 2, d / 2)

    feats: list[tuple[float, float, float]] = []
    n_target = rng.choice([1, 2, 4, 8, 16, 24, 40, 60, 100])
    small = rng.random() < 0.5
    rmax = scale * (0.08 if small else 0.35)
    rmin = scale * 0.005
    tight = rng.random() < 0.3  # tight gaps and edge margins
    ops: list[tuple[str, str, tuple]] = []  # (kind, tool, center)
    tries = 0
    while len(feats) < n_target and tries < n_target * 30:
        tries += 1
        kind = rng.choices(["hole", "slot", "pocket", "rpocket", "boss", "bboss"], [5, 2, 2, 2, 2, 1])[0]
        x = q(rng.uniform(-half[0], half[0]))
        y = q(rng.uniform(-half[1], half[1]))
        gap = scale * (10 ** rng.uniform(-4, -2) if tight else rng.uniform(0.01, 0.1))
        margin = scale * (10 ** rng.uniform(-4, -2) if tight else rng.uniform(0.01, 0.1))
        ext = q(t * rng.choice([0.05, 0.25, 0.5, 1.0]))
        if kind in ("hole", "rpocket", "boss", "bboss"):
            r = q(rng.uniform(rmin, rmax))
            segs = rng.choice([3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64, 128])
            rb = r
        else:
            a, b = q(rng.uniform(rmin, rmax) * 2), q(rng.uniform(rmin, rmax) * 2)
            ang = q(rng.choice([0, 0, 15, 30, 45, 90, rng.uniform(0, 180)]), 5)
            rb = 0.5 * math.hypot(a, b)
        if not inside(x, y, rb, margin):
            continue
        if any(math.hypot(x - fx, y - fy) < rb + fr + gap for fx, fy, fr in feats):
            continue
        feats.append((x, y, rb))
        if kind == "hole":
            h = q(t + 2 * ext)
            ops.append(("cut", f"cyl({f(r)}, {f(h)}, segs={segs})", (x, y, 0.0)))
            vol -= poly_area(r, segs) * t
            area += poly_perim(r, segs) * t - 2 * poly_area(r, segs)
        elif kind == "slot":
            h = q(t + 2 * ext)
            ops.append(("cut", f"box({f(a)}, {f(b)}, {f(h)}, rot=(0, 0, {f(ang)}))", (x, y, 0.0)))
            vol -= a * b * t
            area += 2 * (a + b) * t - 2 * a * b
        elif kind == "pocket":
            dep = q(t * rng.uniform(0.1, 0.9))
            h = q(dep + ext)
            zc = t / 2 - dep + h / 2
            ops.append(("cut", f"box({f(a)}, {f(b)}, {f(h)}, rot=(0, 0, {f(ang)}))", (x, y, zc)))
            vol -= a * b * dep
            area += 2 * (a + b) * dep
        elif kind == "rpocket":
            dep = q(t * rng.uniform(0.1, 0.9))
            h = q(dep + ext)
            zc = t / 2 - dep + h / 2
            ops.append(("cut", f"cyl({f(r)}, {f(h)}, segs={segs})", (x, y, zc)))
            vol -= poly_area(r, segs) * dep
            area += poly_perim(r, segs) * dep
        else:
            h = q(t * rng.uniform(0.2, 2.0))
            # 0: the boss's end cap is coplanar with the plate face it stands on.
            sink = 0.0 if rng.random() < 0.4 else q(min(t * rng.uniform(0.05, 0.5), h * 0.8))
            top = kind == "boss"
            zc = (t / 2 - sink + h / 2) if top else (-t / 2 + sink - h / 2)
            ops.append(("add", f"cyl({f(r)}, {f(h)}, segs={segs})", (x, y, zc)))
            vol += poly_area(r, segs) * (h - sink)
            area += poly_perim(r, segs) * (h - sink)
    oracle = {"volume": vol, "area": area}
    if not ops:
        return "\n".join(lines), oracle, "analytic"
    mode = rng.choice(["seq", "batch", "mixed"])
    rng.shuffle(ops)

    def place(c):
        return f"({f(c[0])}, {f(c[1])}, {f(q(c[2], 12))})"

    if mode == "seq" or (mode == "mixed" and rng.random() < 0.5):
        for kind, tool, c in ops:
            lines.append(f"p = p | {kind}({tool}, at={place(c)})")
    else:
        groups: dict[tuple[str, str], list] = {}
        for kind, tool, c in ops:
            groups.setdefault((kind, tool), []).append(c)
        # Cuts first, then bosses (batches of disjoint tools are order independent).
        for (kind, tool), cs in sorted(groups.items(), key=lambda kv: kv[0][0] != "cut"):
            lines.append(f"p = p | {kind}({tool}, at=[{', '.join(place(c) for c in cs)}])")
    return "\n".join(lines), oracle, f"analytic-{mode}"


# ---------------------------------------------------------------------------------------------
# Tier: random
# ---------------------------------------------------------------------------------------------


def rand_prim(rng: random.Random, s: float) -> str:
    k = rng.choices(["box", "cyl", "cone", "sphere", "torus", "pipe", "extrude"], [5, 5, 2, 3, 1, 1, 2])[0]
    segs = rng.choice([6, 8, 12, 16, 24, 32, 48, 64])
    if k == "box":
        return f"box({f(q(s * rng.uniform(0.1, 1.5)))}, {f(q(s * rng.uniform(0.1, 1.5)))}, {f(q(s * rng.uniform(0.1, 1.5)))})"
    if k == "cyl":
        return f"cyl({f(q(s * rng.uniform(0.05, 0.6)))}, {f(q(s * rng.uniform(0.1, 2.0)))}, segs={segs})"
    if k == "cone":
        return f"cone({f(q(s * rng.uniform(0.05, 0.6)))}, {f(q(s * rng.uniform(0.0, 0.6)))}, {f(q(s * rng.uniform(0.1, 1.5)))}, segs={segs})"
    if k == "sphere":
        return f"sphere({f(q(s * rng.uniform(0.1, 0.8)))}, segs={segs}, rings={max(4, segs // 2)})"
    if k == "torus":
        rr = s * rng.uniform(0.2, 0.7)
        return f"torus({f(q(rr))}, {f(q(rr * rng.uniform(0.1, 0.5)))}, segs={segs}, rings={rng.choice([8, 12, 16])})"
    if k == "pipe":
        ro = s * rng.uniform(0.1, 0.7)
        return f"pipe({f(q(ro))}, {f(q(ro * rng.uniform(0.3, 0.9)))}, {f(q(s * rng.uniform(0.2, 1.5)))})"
    n = rng.randint(3, 9)
    angs = sorted(rng.uniform(0, 2 * math.pi) for _ in range(n))
    pts = [(q(s * rng.uniform(0.2, 0.7) * math.cos(a)), q(s * rng.uniform(0.2, 0.7) * math.sin(a))) for a in angs]
    z1 = q(s * rng.uniform(0.1, 1.0))
    return f"extrude2d([{', '.join(f'({f(x)}, {f(y)})' for x, y in pts)}], {f(-z1 / 2)}, {f(z1 / 2)})"


def rand_rot(rng: random.Random) -> str:
    m = rng.random()
    if m < 0.4:
        return ""
    if m < 0.6:
        r = [rng.choice([0, 90, 180, 270]) for _ in range(3)]
    elif m < 0.75:
        r = [q(rng.uniform(-0.05, 0.05), 3) for _ in range(3)]
    else:
        r = [q(rng.uniform(-180, 180), 5) for _ in range(3)]
    return f", rot=({f(r[0])}, {f(r[1])}, {f(r[2])})"


def with_place(prim: str, at: str, rot: str) -> str:
    return prim[:-1] + f", at={at}{rot})"


def gen_random(rng: random.Random) -> tuple[str, dict | None, str]:
    s = q(10 ** rng.uniform(-1, 2), 3)
    lines = [f"p = {rand_prim(rng, s * 2)}"]
    n = rng.choice([1, 2, 3, 5, 8, 12, 20])
    for _ in range(n):
        op = rng.choices(["cut", "add", "intersect", "xform"], [10, 7, 2, 1])[0]
        if op == "xform":
            lines.append(f"p = p | rot({f(q(rng.uniform(-90, 90), 4))}, {f(q(rng.uniform(-90, 90), 4))}, 0)")
            continue
        sz = s * (2.5 if op == "intersect" else rng.uniform(0.3, 1.2))
        at = f"({f(q(s * rng.uniform(-0.8, 0.8)))}, {f(q(s * rng.uniform(-0.8, 0.8)))}, {f(q(s * rng.uniform(-0.8, 0.8)))})"
        if op == "intersect":
            at = f"({f(q(s * rng.uniform(-0.2, 0.2)))}, {f(q(s * rng.uniform(-0.2, 0.2)))}, {f(q(s * rng.uniform(-0.2, 0.2)))})"
        lines.append(f"p = p | {op}({with_place(rand_prim(rng, sz), at, rand_rot(rng))})")
    return "\n".join(lines), None, "random"


# ---------------------------------------------------------------------------------------------
# Tier: adversarial
# ---------------------------------------------------------------------------------------------


def gen_adversarial(rng: random.Random) -> tuple[str, dict | None, str]:
    s = q(10 ** rng.choice([-3, -1, 0, 0, 0, 1, 2, 4]) * rng.uniform(1, 9), 3)
    w, d, t = q(s * rng.uniform(2, 4)), q(s * rng.uniform(2, 4)), q(s * rng.uniform(0.2, 1))
    base = f"p = box({f(w)}, {f(d)}, {f(t)})"
    V = w * d * t
    kind = rng.choice([
        "flush_pocket", "tangent_holes", "repeat_cut", "near_overlap", "edge_notch", "self_union",
        "stack_face", "stack_edge", "stack_vertex", "tiny_tool", "near_parallel", "grazing_cyl",
        "cross_holes", "steinmetz", "hi_facet", "coincident_side", "box_in_box_flush", "counterbore",
    ])
    segs = rng.choice([3, 4, 6, 8, 16, 32, 64, 128])
    r = q(s * rng.uniform(0.05, 0.4))
    lines = [base]
    vol: float | None = None
    if kind == "flush_pocket":
        # Tool top exactly on the plate top: coplanar caps.
        a, b, dep = q(w * rng.uniform(0.1, 0.6)), q(d * rng.uniform(0.1, 0.6)), q(t * rng.uniform(0.1, 0.9))
        lines.append(f"p = p | cut(box({f(a)}, {f(b)}, {f(dep)}, at=(0.0, 0.0, {f(q(t / 2 - dep / 2, 15))})))")
        vol = V - a * b * dep
    elif kind == "tangent_holes":
        n = rng.randint(2, 6)
        cs = [(q(-r * (n - 1) + 2 * r * i), 0.0) for i in range(n)]
        if r * (2 * n) < w * 0.9:
            lines.append(f"p = p | cut(cyl({f(r)}, {f(q(t * 2))}, segs={segs}), at=[{', '.join(f'({f(x)}, {f(y)}, 0.0)' for x, y in cs)}])")
    elif kind == "repeat_cut":
        k = rng.randint(2, 5)
        for _ in range(k):
            lines.append(f"p = p | cut(cyl({f(r)}, {f(q(t * 2))}, segs={segs}))")
        vol = V - poly_area(r, segs) * t
    elif kind == "near_overlap":
        off = q(s * 10 ** rng.uniform(-6, -2))
        lines.append(f"p = p | cut(cyl({f(r)}, {f(q(t * 2))}, segs={segs}))")
        lines.append(f"p = p | cut(cyl({f(r)}, {f(q(t * 2))}, segs={segs}, at=({f(off)}, {f(q(off * 0.5))}, 0.0)))")
    elif kind == "edge_notch":
        # Notch whose faces lie on the plate's side and top faces.
        a, b = q(w * rng.uniform(0.1, 0.4)), q(d * rng.uniform(0.1, 0.4))
        lines.append(f"p = p | cut(box({f(a)}, {f(b)}, {f(t)}, at=({f(q(w / 2 - a / 2, 15))}, 0.0, 0.0)))")
        vol = V - a * b * t
    elif kind == "self_union":
        op = rng.choice(["add", "intersect"])
        lines.append(f"p = p | {op}(box({f(w)}, {f(d)}, {f(t)}))")
        vol = V
    elif kind == "stack_face":
        h = q(t * rng.uniform(0.2, 2))
        lines.append(f"p = p | add(box({f(w)}, {f(d)}, {f(h)}, at=(0.0, 0.0, {f(q(t / 2 + h / 2, 15))})))")
        vol = V + w * d * h
    elif kind == "stack_edge":
        h = q(t * rng.uniform(0.2, 2))
        lines.append(f"p = p | add(box({f(w)}, {f(d)}, {f(h)}, at=({f(w)}, 0.0, {f(q(t / 2 + h / 2, 15))})))")
    elif kind == "stack_vertex":
        lines.append(f"p = p | add(box({f(w)}, {f(d)}, {f(t)}, at=({f(w)}, {f(d)}, {f(t)})))")
    elif kind == "tiny_tool":
        rr = q(s * 10 ** rng.uniform(-4, -2))
        lines.append(f"p = p | cut(cyl({f(rr)}, {f(q(t * 2))}, segs={segs}, at=({f(q(w * 0.1))}, 0.0, 0.0)))")
        vol = V - poly_area(rr, segs) * t
    elif kind == "near_parallel":
        e = q(10 ** rng.uniform(-6, -1), 3)
        lines.append(f"p = p | cut(box({f(q(w * 0.5))}, {f(q(d * 0.5))}, {f(t)}, at=(0.0, 0.0, {f(q(t / 2, 15))}), rot=({f(e)}, {f(q(e * 0.7, 3))}, 0)))")
    elif kind == "grazing_cyl":
        # Side cylinder tangent to (or barely into) the plate's top face.
        sink = rng.choice([0.0, q(t * 1e-6), q(t * 1e-3), q(t * 0.1)])
        lines.append(f"p = p | cut(cyl({f(r)}, {f(q(d * 2))}, segs={segs}, axis=y, at=(0.0, 0.0, {f(q(t / 2 + r - sink, 15))})))")
    elif kind == "cross_holes":
        lines.append(f"p = p | cut(cyl({f(q(min(r, t * 0.3)))}, {f(q(w * 2))}, segs={segs}, axis=x))")
        lines.append(f"p = p | cut(cyl({f(r)}, {f(q(t * 2))}, segs={segs}))")
    elif kind == "steinmetz":
        lines = [f"p = cyl({f(r)}, {f(q(r * 4))}, segs={segs})", f"p = p | intersect(cyl({f(r)}, {f(q(r * 4))}, segs={segs}, axis=x))"]
    elif kind == "hi_facet":
        n = rng.randint(2, 12)
        rr = q(min(w, d) / (4 * n))
        cs = [(q(-w / 2 + (i + 0.5) * w / n), q(rng.uniform(-d / 4, d / 4))) for i in range(n)]
        lines.append(f"p = p | cut(cyl({f(rr)}, {f(q(t * 2))}, segs=128), at=[{', '.join(f'({f(x)}, {f(y)}, 0.0)' for x, y in cs)}])")
        vol = V - n * poly_area(rr, 128) * t
    elif kind == "coincident_side":
        # Hole wall tangent to the plate's side face (hole polygon touches the boundary).
        lines.append(f"p = p | cut(cyl({f(r)}, {f(q(t * 2))}, segs=4, at=({f(q(w / 2 - r, 15))}, 0.0, 0.0)))")
    elif kind == "box_in_box_flush":
        a = q(w * rng.uniform(0.2, 0.6))
        lines.append(f"p = p | cut(box({f(a)}, {f(d)}, {f(t)}))")
        vol = V - a * d * t
    elif kind == "counterbore":
        r2 = q(r * rng.uniform(1.2, 2.0))
        dep = q(t * rng.uniform(0.1, 0.6))
        if r2 * 2 < min(w, d):
            lines.append(f"p = p | cut(cyl({f(r)}, {f(q(t * 2))}, segs={segs}))")
            lines.append(f"p = p | cut(cyl({f(r2)}, {f(q(dep * 2))}, segs={segs}, at=(0.0, 0.0, {f(q(t / 2, 15))})))")
            vol = V - poly_area(r, segs) * (t - dep) - poly_area(r2, segs) * dep
    return "\n".join(lines), None if vol is None else {"volume": vol}, f"adv-{kind}"


# ---------------------------------------------------------------------------------------------
# Tier: long chains
# ---------------------------------------------------------------------------------------------


def gen_chain(rng: random.Random) -> tuple[str, dict | None, str]:
    s = q(10 ** rng.uniform(-1, 2), 3)
    w, d, t = q(s * rng.uniform(4, 10)), q(s * rng.uniform(3, 6)), q(s * rng.uniform(0.3, 1.5))
    lines = [f"p = box({f(w)}, {f(d)}, {f(t)})"]
    n = rng.randint(30, 100)
    for _ in range(n):
        k = rng.choices(["hole", "slot", "cbore", "side", "boss", "pocket"], [8, 2, 1, 1, 2, 2])[0]
        x, y = q(rng.uniform(-w / 2, w / 2)), q(rng.uniform(-d / 2, d / 2))
        r = q(s * rng.uniform(0.05, 0.4))
        segs = rng.choice([8, 12, 16, 24, 32, 48])
        if k == "hole":
            lines.append(f"p = p | cut(cyl({f(r)}, {f(q(t * 3))}, segs={segs}, at=({f(x)}, {f(y)}, 0.0)))")
        elif k == "slot":
            lines.append(f"p = p | cut(box({f(q(r * 4))}, {f(q(r))}, {f(q(t * 3))}, at=({f(x)}, {f(y)}, 0.0), rot=(0, 0, {f(q(rng.uniform(0, 180), 4))})))")
        elif k == "cbore":
            lines.append(f"p = p | cut(cyl({f(q(r * 1.6))}, {f(q(t * 0.6))}, segs={segs}, at=({f(x)}, {f(y)}, {f(q(t / 2))})))")
            lines.append(f"p = p | cut(cyl({f(r)}, {f(q(t * 3))}, segs={segs}, at=({f(x)}, {f(y)}, 0.0)))")
        elif k == "side":
            lines.append(f"p = p | cut(cyl({f(q(t * 0.2))}, {f(q(w * 3))}, segs={segs}, axis=x, at=(0.0, {f(y)}, {f(q(t * rng.uniform(-0.2, 0.2)))})))")
        elif k == "boss":
            h = q(t * rng.uniform(0.3, 1.5))
            lines.append(f"p = p | add(cyl({f(r)}, {f(h)}, segs={segs}, at=({f(x)}, {f(y)}, {f(q(t / 2 + h / 2 - t * 0.1))})))")
        else:
            dep = q(t * rng.uniform(0.2, 0.6))
            lines.append(f"p = p | cut(box({f(q(r * 3))}, {f(q(r * 2))}, {f(q(dep * 2))}, at=({f(x)}, {f(y)}, {f(q(t / 2))})))")
    return "\n".join(lines), None, "chain"


TIERS = [("analytic", gen_analytic, 0.35), ("random", gen_random, 0.30), ("adversarial", gen_adversarial, 0.20), ("chain", gen_chain, 0.15)]


def generate(seed: int, i: int) -> tuple[str, str, dict | None, str]:
    rng = random.Random(seed * 1_000_003 + i)
    u = rng.random()
    acc = 0.0
    for name, fn, w in TIERS:
        acc += w
        if u < acc or name == TIERS[-1][0]:
            code, oracle, sub = fn(rng)
            return name, code, oracle, sub
    raise AssertionError


# ---------------------------------------------------------------------------------------------
# Running and comparing
# ---------------------------------------------------------------------------------------------

ENV = dict(os.environ, RAYON_NUM_THREADS="1", TRACE_PATH="1")


def run(binary: str, code: str, glb: Path | None = None, timeout: float = 600) -> dict:
    args = [binary, "eval", "--strict", "--json"]
    if glb is not None:
        args = [binary, "eval", "--strict", "--scene", "--out", str(glb)]
    t0 = time.perf_counter()
    try:
        p = subprocess.run(args, input=code, capture_output=True, text=True, timeout=timeout, env=ENV)
    except subprocess.TimeoutExpired:
        return {"ok": False, "kind": "timeout", "wall": timeout}
    wall = time.perf_counter() - t0
    if glb is not None:
        return {"ok": p.returncode == 0, "wall": wall}
    if p.returncode not in (0, 1, 3):
        return {"ok": False, "kind": f"crash rc={p.returncode}", "err": (p.stderr or p.stdout)[-400:], "wall": wall}
    try:
        d = json.loads(p.stdout)
    except json.JSONDecodeError:
        return {"ok": False, "kind": "bad-json", "err": (p.stdout + p.stderr)[-400:], "wall": wall}
    d["wall"] = wall
    # Binaries built with an attempt trace print one `PATH <attempt>` line per boolean.
    d["perturbed"] = p.stderr.count("PATH perturbed")
    if not d.get("ok"):
        d["kind"] = "error"
    return d


def close(a: float, b: float, rel: float, absol: float) -> bool:
    return abs(a - b) <= max(absol, rel * max(abs(a), abs(b)))


def compare(b: dict, c: dict) -> list[str]:
    out = []
    for name, bp in b.get("parts", {}).items():
        cp = c.get("parts", {}).get(name)
        if cp is None:
            out.append(f"{name}: missing")
            continue
        diag = math.dist(bp["bbox_min"], bp["bbox_max"]) or 1.0
        for k in ("watertight", "non_manifold_edges", "non_manifold_verts", "boundary_edges", "genus", "components"):
            if bp[k] != cp[k]:
                out.append(f"{name}: {k} {bp[k]} -> {cp[k]}")
        if not close(bp["volume"], cp["volume"], 1e-6, 1e-9 * diag**3):
            out.append(f"{name}: volume {bp['volume']!r} -> {cp['volume']!r}")
        if not close(bp["surface_area"], cp["surface_area"], 1e-6, 1e-9 * diag**2):
            out.append(f"{name}: area {bp['surface_area']!r} -> {cp['surface_area']!r}")
        for k in ("bbox_min", "bbox_max"):
            if any(abs(x - y) > 1e-7 * diag for x, y in zip(bp[k], cp[k])):
                out.append(f"{name}: {k} {bp[k]} -> {cp[k]}")
    for name in c.get("parts", {}):
        if name not in b.get("parts", {}):
            out.append(f"{name}: extra")
    return out


def oracle_ok(res: dict, oracle: dict | None, key: str) -> bool | None:
    if oracle is None or key not in oracle or not res.get("ok"):
        return None
    p = res.get("parts", {}).get("p")
    if p is None:
        return False
    return close(p["volume" if key == "volume" else "surface_area"], oracle[key], 1e-6, 0.0)


def one(args, i: int) -> dict:
    tier, code, oracle, sub = generate(args.seed, i)
    b = run(args.baseline, code)
    c = run(args.candidate, code)
    rec = {"i": i, "tier": tier, "sub": sub, "base_ok": bool(b.get("ok")), "new_ok": bool(c.get("ok")),
           "base_pert": b.get("perturbed", 0), "new_pert": c.get("perturbed", 0),
           "base_ms": b.get("elapsed_ms"), "new_ms": c.get("elapsed_ms"), "base_wall": b.get("wall"), "new_wall": c.get("wall")}
    faces = c.get("parts", {}).get("p", {}).get("faces")
    rec["faces"] = faces
    if b.get("kind") in ("timeout", "bad-json") or b.get("kind", "").startswith("crash"):
        rec["base_kind"] = b["kind"]
    if c.get("kind") in ("timeout", "bad-json") or c.get("kind", "").startswith("crash"):
        rec["new_kind"] = c["kind"]
    if rec["base_ok"] and rec["new_ok"]:
        diffs = compare(b, c)
        rec["cls"] = "match" if not diffs else "mismatch"
        if diffs:
            rec["diffs"] = diffs
    elif rec["base_ok"]:
        rec["cls"] = "regression"
        rec["new_err"] = c.get("error") or c.get("kind")
    elif rec["new_ok"]:
        rec["cls"] = "improvement"
        rec["base_err"] = b.get("error") or b.get("kind")
    else:
        rec["cls"] = "both_fail"
        rec["base_err"] = (b.get("error") or b.get("kind") or "")[:200]
        rec["new_err"] = (c.get("error") or c.get("kind") or "")[:200]
    if rec["new_ok"]:
        for name, p in c.get("parts", {}).items():
            if not (p["watertight"] and p["non_manifold_edges"] == 0 and p["boundary_edges"] == 0):
                rec.setdefault("invalid", []).append(name)
    if oracle is not None:
        rec["oracle"] = oracle["volume"]
        rec["oracle_base"] = oracle_ok(b, oracle, "volume")
        rec["oracle_new"] = oracle_ok(c, oracle, "volume")
        if "area" in oracle:
            rec["oracle_area"] = oracle["area"]
            rec["area_oracle_base"] = oracle_ok(b, oracle, "area")
            rec["area_oracle_new"] = oracle_ok(c, oracle, "area")
        if rec["new_ok"]:
            rec["vol_new"] = c["parts"]["p"]["volume"]
            rec["area_new"] = c["parts"]["p"]["surface_area"]
        if rec["base_ok"]:
            rec["vol_base"] = b["parts"]["p"]["volume"]
            rec["area_base"] = b["parts"]["p"]["surface_area"]
    if args.det_every and rec["new_ok"] and i % args.det_every == 0:
        with tempfile.TemporaryDirectory() as td:
            g1, g2 = Path(td) / "a.glb", Path(td) / "b.glb"
            run(args.candidate, code, g1)
            run(args.candidate, code, g2)
            h1 = hashlib.sha256(g1.read_bytes()).hexdigest() if g1.exists() else "missing1"
            h2 = hashlib.sha256(g2.read_bytes()).hexdigest() if g2.exists() else "missing2"
            rec["det"] = h1 == h2
    if rec["cls"] != "match" or rec.get("oracle_new") is False or rec.get("invalid") or rec.get("det") is False:
        (args.out / "cases").mkdir(parents=True, exist_ok=True)
        (args.out / "cases" / f"{i:05}_{sub}.sculta").write_text(code + "\n")
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--candidate", default=str(ROOT / "target" / "release" / "sculta"))
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--det-every", type=int, default=20)
    ap.add_argument("--out", type=Path, default=Path(tempfile.gettempdir()) / "sculta_csg_fuzz")
    ap.add_argument("--dump", type=int, help="print the script of model N and exit")
    args = ap.parse_args()
    if args.dump is not None:
        tier, code, oracle, sub = generate(args.seed, args.dump)
        print(f"# {tier} {sub} oracle={oracle}\n{code}")
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    res_path = args.out / "results.jsonl"
    done = 0
    t0 = time.time()
    with open(res_path, "w") as fh, ThreadPoolExecutor(args.jobs) as ex:
        futs = [ex.submit(one, args, i) for i in range(args.start, args.start + args.n)]
        for fut in as_completed(futs):
            rec = fut.result()
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            done += 1
            if done % 250 == 0:
                print(f"{done}/{args.n} in {time.time() - t0:.0f}s", flush=True)
    summarize(res_path)
    return 0


def summarize(path: Path) -> None:
    recs = [json.loads(line) for line in open(path)]
    from collections import Counter, defaultdict

    print(f"\n{len(recs)} models")
    by_tier = defaultdict(Counter)
    for r in recs:
        by_tier[r["tier"]][r["cls"]] += 1
        by_tier["ALL"][r["cls"]] += 1
    for t, c in by_tier.items():
        print(f"  {t:12} " + " ".join(f"{k}={v}" for k, v in sorted(c.items())))
    orc = [r for r in recs if "oracle" in r]
    for side in ("base", "new"):
        ok = sum(1 for r in orc if r.get(f"oracle_{side}") is True)
        bad = sum(1 for r in orc if r.get(f"oracle_{side}") is False)
        print(f"  oracle volume ({side}): {ok} exact, {bad} wrong, {len(orc) - ok - bad} not built")
    orc = [r for r in recs if "oracle_area" in r]
    for side in ("base", "new"):
        ok = sum(1 for r in orc if r.get(f"area_oracle_{side}") is True)
        bad = sum(1 for r in orc if r.get(f"area_oracle_{side}") is False)
        print(f"  oracle area ({side}): {ok} exact, {bad} wrong, {len(orc) - ok - bad} not built")
    for side in ("base", "new"):
        n = sum(1 for r in recs if r.get(f"{side}_pert"))
        print(f"  models where {side} needed a tool-nudge retry: {n}")
    mm = [r for r in recs if r["cls"] == "mismatch"]
    if mm:
        expl = sum(1 for r in mm if r.get("base_pert") or r.get("new_pert"))
        print(f"  mismatches with a tool-nudge retry on either side: {expl}/{len(mm)}")
    inv = sum(1 for r in recs if r.get("invalid"))
    det = [r for r in recs if "det" in r]
    print(f"  candidate OK but not a closed manifold: {inv}")
    print(f"  glb determinism: {sum(r['det'] for r in det)}/{len(det)}")
    crashes = [r for r in recs if r.get("new_kind") or r.get("base_kind")]
    print(f"  crashes/timeouts: new={sum(1 for r in crashes if r.get('new_kind'))} base={sum(1 for r in crashes if r.get('base_kind'))}")
    both = [r for r in recs if r["base_ok"] and r["new_ok"] and r.get("base_ms") and r.get("new_ms")]
    if both:
        tb = sum(r["base_ms"] for r in both)
        tn = sum(r["new_ms"] for r in both)
        print(f"  eval time over {len(both)} models both built: base {tb / 1000:.1f}s new {tn / 1000:.1f}s ({tb / max(tn, 1e-9):.2f}x)")
        for t in ("analytic", "random", "adversarial", "chain"):
            sub = [r for r in both if r["tier"] == t]
            if sub:
                tb = sum(r["base_ms"] for r in sub)
                tn = sum(r["new_ms"] for r in sub)
                print(f"    {t:12} base {tb / 1000:.1f}s new {tn / 1000:.1f}s ({tb / max(tn, 1e-9):.2f}x)")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--summarize":
        summarize(Path(sys.argv[2]))
        sys.exit(0)
    sys.exit(main())
