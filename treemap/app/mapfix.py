"""Post-processing of a coords table (solve_3d.read_coords_csv / effects.load_coords).

The LEDs sit on one wire with a fixed pitch, so consecutive LEDs are about one pitch
apart no matter how the string snakes (up, over the top, down, then a loop at the end).
strand_cleanup() exploits that: it flags points that break the chain (isolated jumps,
reversal spikes, swapped pairs, runs displaced from their neighbours), re-estimates
them, and enforces spacing <= MAX_STRETCH * pitch with an iterative projection
(PBD/FABRIK style) anchored at the confident points.

    new, report = strand_cleanup(coords)
    todo = suspects(new, report)            # row indices worth rescanning
    todo_leds = suspect_leds(new, report)   # same as (node, index) pairs
    apply_to_csv(path, new); undo_csv(path) # uses tree_coords_precleanup.csv backup
"""
import csv
import os
from pathlib import Path

import numpy as np

ISOLATED_K = 2.5      # both neighbour links longer than this x pitch -> isolated
REVERSAL_LINK_K = 1.6  # reversal spike needs a link longer than this x pitch
OFFCHAIN_K = 2.5      # distance from local median of the chain window, x pitch
MAX_STRETCH = 1.3     # constraint: link <= this x pitch
ANCHOR_TOL_K = 0.15   # confident points may move at most this x pitch
LOW_CONF = 0.6
FALSE_POS_K = 0.8     # flagged point this close to its repaired estimate is kept as measured


def _coords3(coords):
    return np.column_stack([np.asarray(coords[k], float) for k in ("x", "y", "z")])


def _chains(coords):
    """{node: row indices sorted by LED index}."""
    node = np.asarray(coords["node"]).astype(str)
    idx = np.asarray(coords["index"])
    out = {}
    for nm in dict.fromkeys(node.tolist()):
        rows = np.where(node == nm)[0]
        out[nm] = rows[np.argsort(idx[rows], kind="stable")]
    return out


def _estimate_pitch(P):
    d = np.linalg.norm(np.diff(P, axis=0), axis=1)
    d = d[np.isfinite(d) & (d > 1e-9)]
    return float(np.median(d)) if len(d) else 0.0


def _detect(P, pitch):
    """Return dict row -> reason for points that break the chain."""
    n = len(P)
    flags = {}
    if n < 3 or pitch <= 0:
        return flags
    d = np.linalg.norm(np.diff(P, axis=0), axis=1)
    for i in range(1, n - 1):
        if d[i - 1] > ISOLATED_K * pitch and d[i] > ISOLATED_K * pitch:
            flags[i] = "isolated"
    for i in range(1, n - 1):
        if i in flags:
            continue
        a, b = P[i] - P[i - 1], P[i + 1] - P[i]
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < 1e-9 or nb < 1e-9:
            continue
        if max(na, nb) > REVERSAL_LINK_K * pitch and a @ b / (na * nb) < -0.5:
            flags[i] = "spike"
    # runs displaced as a group: far from the median of the chain window
    for i in range(n):
        if i in flags:
            continue
        lo, hi = max(0, i - 3), min(n, i + 4)
        w = [j for j in range(lo, hi) if j != i]
        if len(w) < 4:
            continue
        if np.linalg.norm(P[i] - np.median(P[w], axis=0)) > OFFCHAIN_K * pitch:
            flags[i] = "offchain"
    return flags


def _initial(P, movable):
    """Linear-interpolate (by index) movable runs between confident anchors."""
    Q = P.copy()
    anchors = np.where(~movable)[0]
    if len(anchors) == 0:
        return Q
    for i in np.where(movable)[0]:
        lo = anchors[anchors < i]
        hi = anchors[anchors > i]
        if len(lo) and len(hi):
            a, b = lo[-1], hi[0]
            t = (i - a) / (b - a)
            Q[i] = P[a] * (1 - t) + P[b] * t
        else:
            Q[i] = P[lo[-1] if len(lo) else hi[0]]
    return Q


def _project(Q, P0, anchored, pitch, iters=300):
    """Enforce link <= MAX_STRETCH*pitch; anchored points are heavy and clamped."""
    L = MAX_STRETCH * pitch
    tol = ANCHOR_TOL_K * pitch
    inv = np.where(anchored, 1.0 / 25.0, 1.0)
    n = len(Q)
    for _ in range(iters):
        worst = 0.0
        for seq in (range(n - 1), range(n - 2, -1, -1)):
            for i in seq:
                v = Q[i + 1] - Q[i]
                d = np.linalg.norm(v)
                if d > L:
                    c = v * ((d - L) / d)
                    wi, wj = inv[i], inv[i + 1]
                    Q[i] += c * wi / (wi + wj)
                    Q[i + 1] -= c * wj / (wi + wj)
                    worst = max(worst, d - L)
        off = Q - P0
        dist = np.linalg.norm(off, axis=1)
        over = anchored & (dist > tol)
        if over.any():
            Q[over] = P0[over] + off[over] * (tol / dist[over])[:, None]
        if worst < 1e-4 * pitch:
            break
    return Q


def strand_cleanup(coords, spacing=None):
    """Return (new_coords, report). report = {fixed, suspect, pitch}.

    new_coords is a copy of coords with x/y/z (and r/theta if present) updated, plus
    "confidence" (0..1 per row) and "flags" (list of reason strings per row; reasons:
    isolated, spike, offchain, interp, stretched, moved). Rows are processed per node
    in LED-index order; array order is unchanged.
    """
    out = {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for k, v in coords.items()}
    N = len(out["x"])
    conf = np.ones(N)
    reasons = [[] for _ in range(N)]
    fixed, pitches = [], {}
    nviews = np.asarray(coords["nviews"]) if "nviews" in coords else None
    interp = np.asarray(coords["interp"], bool) if "interp" in coords else np.zeros(N, bool)
    if nviews is not None:
        conf = np.where(nviews >= 2, 1.0, np.where(nviews == 1, 0.8, 0.4))
    conf = np.where(interp, np.minimum(conf, 0.5), conf)
    new = _coords3(coords)
    for nm, rows in _chains(coords).items():
        P = new[rows]
        pitch = float(spacing) if spacing else _estimate_pitch(P)
        pitches[nm] = pitch
        if len(rows) < 3 or pitch <= 0:
            continue
        flags = _detect(P, pitch)
        movable = np.zeros(len(rows), bool)
        for i, why in flags.items():
            movable[i] = True
            reasons[rows[i]].append(why)
            conf[rows[i]] = 0.3
        for i, r in enumerate(rows):
            if interp[r]:
                movable[i] = True
                reasons[r].append("interp")
        Q = _initial(P, movable)
        Q = _project(Q, P, ~movable, pitch)
        # undo false positives: a flagged point whose original already sits on the
        # repaired chain (close to its estimate, links within limit) keeps its position
        for _ in range(2):
            for i in sorted(flags):
                if not movable[i] or interp[rows[i]] or i in (0, len(rows) - 1):
                    continue
                if (np.linalg.norm(P[i] - Q[i]) < FALSE_POS_K * pitch
                        and np.linalg.norm(P[i] - Q[i - 1]) <= MAX_STRETCH * pitch
                        and np.linalg.norm(P[i] - Q[i + 1]) <= MAX_STRETCH * pitch):
                    Q[i] = P[i]
                    movable[i] = False
                    del flags[i]
                    reasons[rows[i]] = []
                    conf[rows[i]] = min(1.0, 0.7)
        for i, r in enumerate(rows):
            moved = float(np.linalg.norm(Q[i] - P[i]))
            if movable[i] and i in flags:
                fixed.append({"row": int(r), "node": nm, "index": int(out["index"][r]),
                              "reason": flags[i], "moved": moved})
                conf[r] = 0.35
            elif moved > 0.02 * pitch:
                reasons[r].append("moved")
        new[rows] = Q
    out["x"], out["y"], out["z"] = new[:, 0], new[:, 1], new[:, 2]
    if "r" in out:
        out["r"] = np.hypot(out["x"], out["y"])
    if "theta" in out:
        out["theta"] = np.arctan2(out["y"], out["x"])
    if "theta_deg" in out:
        out["theta_deg"] = np.degrees(np.arctan2(out["y"], out["x"]))
    # residual stretched links
    suspect = []
    for nm, rows in _chains(out).items():
        pitch = pitches.get(nm, 0)
        if pitch <= 0 or len(rows) < 2:
            continue
        d = np.linalg.norm(np.diff(new[rows], axis=0), axis=1)
        for i in np.where(d > MAX_STRETCH * pitch * 1.05)[0]:
            for r in (rows[i], rows[i + 1]):
                if "stretched" not in reasons[r]:
                    reasons[r].append("stretched")
                conf[r] = min(conf[r], 0.45)
    fixed_rows = {f["row"] for f in fixed}
    for r in range(N):
        if conf[r] < LOW_CONF and r not in fixed_rows:
            suspect.append({"row": r, "node": str(out["node"][r]), "index": int(out["index"][r]),
                            "confidence": float(conf[r]), "flags": list(reasons[r])})
    out["confidence"] = conf
    out["flags"] = [list(x) for x in reasons]
    pitch = next(iter(pitches.values())) if len(pitches) == 1 else pitches
    return out, {"fixed": fixed, "suspect": suspect, "pitch": pitch}


def suspects(coords, report=None, max_n=60):
    """Row indices worth rescanning, worst first (low confidence, fixed/interpolated).
    `coords` should be the cleaned coords (carries confidence/flags)."""
    conf = np.asarray(coords.get("confidence", np.ones(len(coords["x"]))), float)
    flags = coords.get("flags") or [[] for _ in conf]
    fixed = {f["row"] for f in (report or {}).get("fixed", [])}
    score = np.zeros(len(conf))
    for r in range(len(conf)):
        s = 1.0 - conf[r]
        if r in fixed:
            s += 0.5
        if "interp" in flags[r]:
            s += 0.2
        score[r] = s
    order = [int(r) for r in np.argsort(-score, kind="stable") if score[r] > 1.0 - LOW_CONF - 1e-9]
    return order[:max_n]


def suspect_leds(coords, report=None, max_n=60):
    """Same as suspects() but as [(node_name, led_index)] for phone_map only=."""
    return [(str(coords["node"][r]), int(coords["index"][r])) for r in suspects(coords, report, max_n)]


# ---- CSV helpers (backup shared with refine.apply_to_coords) -----------------
def apply_to_csv(path, new, backup=True):
    """Write new x/y/z into tree_coords.csv in place; make tree_coords_precleanup.csv
    first if missing. Returns rows changed."""
    path = Path(path)
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        fields, rows = rd.fieldnames, list(rd)
    if backup:
        bak = path.with_name("tree_coords_precleanup.csv")
        if not bak.exists():
            bak.write_bytes(path.read_bytes())
    pos = {(str(n), int(i)): (x, y, z) for n, i, x, y, z in
           zip(new["node"], new["index"], new["x"], new["y"], new["z"])}
    changed = 0
    for r in rows:
        k = (r["node"], int(r["index"]))
        if k in pos:
            x, y, z = pos[k]
            if (abs(float(r["x"]) - x) + abs(float(r["y"]) - y) + abs(float(r["z"]) - z)) > 1e-6:
                changed += 1
            r["x"], r["y"], r["z"] = f"{x:.5f}", f"{y:.5f}", f"{z:.5f}"
            if "r" in r:
                r["r"] = f"{np.hypot(x, y):.5f}"
            if "theta_deg" in r:
                r["theta_deg"] = f"{np.degrees(np.arctan2(y, x)):.3f}"
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)
    return changed


def undo_csv(path):
    """Restore tree_coords.csv from tree_coords_precleanup.csv. True if restored."""
    path = Path(path)
    bak = path.with_name("tree_coords_precleanup.csv")
    if not bak.exists():
        return False
    path.write_bytes(bak.read_bytes())
    return True
