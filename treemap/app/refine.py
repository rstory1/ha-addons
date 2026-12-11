#!/usr/bin/env python3
"""Refine LED heights from one extra pass with the camera at any position.

Each LED is lit alone (white) and its pixel row is measured. Because most solved z
values are right, a robust line  z_solved ~ a * y_px + b  maps image rows to height;
LEDs whose solved z disagrees strongly with the measured z (and whose measurement is
consistent with their string neighbours) get the measured z.

measure()             -> {(node, index): (x_px, y_px, peak)}
compute_corrections() -> ([(node, index, old_z, new_z), ...], summary)
save/load_measurements, apply_to_coords: persistence helpers.
"""

import csv
import json
import os
import time
from pathlib import Path

import numpy as np

import map_tree

DARK_REFRESH = 50          # LEDs between dark-reference refreshes
MIN_FIT_POINTS = 30
BRIDGE_GAP = 3             # max unmeasured/untrusted LEDs filled between corrected ones
MEASURE_RGB = (255, 255, 255)


# --------------------------------------------------------------------------
# Measurement
# --------------------------------------------------------------------------
def measure(cap, lighter, nodes, settle, threshold, stop=None, progress=None, mask=True):
    """Light each LED once (sequentially) and find its pixel. Returns
    {(node, index): (x_px, y_px, peak)}; stops early (partial dict) if `stop` is set.

    progress(info) gets the same dict shape as map_tree.capture_view: phase ("dark"|"led"),
    done, total, detected, node, index, count, x, y, peak, ok, frame, started."""
    total = sum(n["count"] for n in nodes)
    t_start = time.perf_counter()

    def report(**kw):
        if progress:
            progress(dict(total=total, started=t_start, **kw))

    def stopped():
        return stop is not None and stop.is_set()

    dark_bgr, dark_gray = map_tree.capture_dark(cap, lighter, settle)
    tmask = map_tree.tree_mask(cap, lighter, dark_gray, settle) if mask else None
    report(phase="dark", done=0, detected=0, node="", index=0, count=0, x=0, y=0,
           peak=0.0, ok=False, frame=map_tree.draw_mask(dark_bgr.copy(), tmask))
    out = {}
    done = detected = 0
    for ni, node in enumerate(nodes):
        for idx in range(node["count"]):
            if stopped():
                lighter.all_off()
                return out
            if done and done % DARK_REFRESH == 0:
                dark_bgr, dark_gray = map_tree.capture_dark(cap, lighter, settle)
            lighter.light(ni, idx, MEASURE_RGB)
            time.sleep(settle)
            frame = map_tree.grab(cap, flush=5)
            x, y, peak = map_tree.detect_peak(frame, dark_gray, tmask)
            out[(node["name"], idx)] = (int(x), int(y), float(peak))
            done += 1
            ok = peak >= threshold
            detected += ok
            disp = map_tree.annotate(
                map_tree.draw_mask(frame, tmask), x, y, ok,
                f"refine {node['name']} {idx + 1}/{node['count']}  "
                f"total {done}/{total}  peak {peak:.0f}")
            report(phase="led", done=done, detected=detected, node=node["name"], index=idx,
                   count=node["count"], x=x, y=y, peak=peak, ok=ok, frame=disp)
    lighter.all_off()
    return out


# --------------------------------------------------------------------------
# Corrections
# --------------------------------------------------------------------------
def _theil_sen(y, z, cap=400):
    """Median-of-pairwise-slopes line (breakdown ~29%): a robust starting point."""
    if len(y) > cap:                                  # deterministic subsample
        sel = np.linspace(0, len(y) - 1, cap).astype(int)
        y, z = y[sel], z[sel]
    i, j = np.triu_indices(len(y), 1)
    dy = y[j] - y[i]
    ok = np.abs(dy) > 1e-9
    a = float(np.median((z[j] - z[i])[ok] / dy[ok]))
    return a, float(np.median(z - a * y))


def _robust_line(y, z, iters=10, k=2.5):
    """Fit z = a*y + b: Theil-Sen start, then iterative k*sigma (sigma = 1.4826*MAD) rejection."""
    a0, b0 = _theil_sen(y, z)
    r0 = z - (a0 * y + b0)
    sigma0 = max(1.4826 * np.median(np.abs(r0 - np.median(r0))), 0.003)
    inl = np.abs(r0 - np.median(r0)) <= k * sigma0
    if inl.sum() < 3:
        inl = np.ones(len(y), bool)
    a = b = 0.0
    for _ in range(iters):
        if inl.sum() < 3:
            break
        a, b = np.polyfit(y[inl], z[inl], 1)
        r = z - (a * y + b)
        med = np.median(r[inl])
        sigma = max(1.4826 * np.median(np.abs(r[inl] - med)), 0.003)
        new = np.abs(r - med) <= k * sigma
        if new.sum() < 3 or (new == inl).all():
            inl = new if new.sum() >= 3 else inl
            break
        inl = new
    a, b = np.polyfit(y[inl], z[inl], 1)
    return float(a), float(b), inl


def compute_corrections(coords_rows, meas, threshold=40, tol=0.08):
    """coords_rows: iterable of dict-like rows with node, index, z (e.g. csv.DictReader).
    meas: {(node, index): (x, y, peak)}. Returns (corrections, summary) where corrections
    is [(node, index, old_z, new_z), ...]. Raises ValueError if the fit is unusable."""
    rows = [(str(r["node"]), int(r["index"]), float(r["z"])) for r in coords_rows]
    zs = {(n, i): z for n, i, z in rows}
    good = [(n, i) for n, i, _ in rows
            if (n, i) in meas and meas[(n, i)][2] >= threshold]
    if len(good) < MIN_FIT_POINTS:
        raise ValueError(f"only {len(good)} LEDs were measured (need {MIN_FIT_POINTS}); "
                         "check threshold, exposure and that the whole tree is in view")
    y = np.array([meas[k][1] for k in good], float)
    z = np.array([zs[k] for k in good], float)
    a, b, inl = _robust_line(y, z)
    if not a < 0:
        raise ValueError("image row does not decrease with height (fit slope >= 0); "
                         "is the camera rotated or the tree out of view?")
    resid = {k: zs[k] - (a * meas[k][1] + b) for k in good}

    # ---- trust: measured pixel agrees with string neighbours in this measurement ----
    steps = []
    for (n, i) in good:
        if (n, i + 1) in meas and meas[(n, i + 1)][2] >= threshold:
            p, q = meas[(n, i)], meas[(n, i + 1)]
            steps.append(np.hypot(p[0] - q[0], p[1] - q[1]))
    step = float(np.median(steps)) if steps else 0.0
    limit = max(4.0 * step, 8.0)

    def trusted(n, i):
        nb = [meas[(n, j)] for j in (i - 3, i - 2, i - 1, i + 1, i + 2, i + 3)
              if (n, j) in meas and meas[(n, j)][2] >= threshold]
        if len(nb) < 2:
            return False
        mx = np.median([p[0] for p in nb])
        my = np.median([p[1] for p in nb])
        return float(np.hypot(meas[(n, i)][0] - mx, meas[(n, i)][1] - my)) <= limit

    corrected = {}     # (node, idx) -> new z
    n_untrusted = 0
    for k in good:
        if abs(resid[k]) <= tol:
            continue
        if not trusted(*k):
            n_untrusted += 1
            continue
        corrected[k] = float(a * meas[k][1] + b)

    # ---- fill short gaps between corrected LEDs of the same string ----
    bridged = set()
    by_node = {}
    for (n, i) in corrected:
        by_node.setdefault(n, []).append(i)
    for n, idxs in by_node.items():
        idxs.sort()
        for lo, hi in zip(idxs, idxs[1:]):
            gap = hi - lo - 1
            if 0 < gap <= BRIDGE_GAP and all(
                    (n, j) in zs and ((n, j) not in resid or not trusted(n, j)
                                      or abs(resid[(n, j)]) > tol)
                    for j in range(lo + 1, hi)):
                for j in range(lo + 1, hi):
                    t = (j - lo) / (hi - lo)
                    corrected[(n, j)] = (1 - t) * corrected[(n, lo)] + t * corrected[(n, hi)]
                    bridged.add((n, j))

    # ---- soften run ends (when the evidence is borderline) and smooth the interior ----
    new = dict(corrected)
    runs = []
    for n, idxs in ((n, sorted(i for (m, i) in corrected if m == n)) for n in by_node):
        run = []
        for i in idxs:
            if run and i != run[-1] + 1:
                runs.append((n, run))
                run = []
            run.append(i)
        if run:
            runs.append((n, run))
    for n, run in runs:
        for i in {run[0], run[-1]}:
            r = resid.get((n, i))
            if r is None or abs(r) < 2 * tol:   # borderline or unmeasured: 50/50 with old z
                new[(n, i)] = 0.5 * corrected[(n, i)] + 0.5 * zs[(n, i)]
        for i in run[1:-1]:
            new[(n, i)] = (corrected[(n, i - 1)] + 2 * corrected[(n, i)]
                           + corrected[(n, i + 1)]) / 4.0

    out = []
    for n, i, oz in rows:
        if (n, i) in new:
            nz = float(min(1.0, max(0.0, new[(n, i)])))
            if abs(nz - oz) > 1e-6:
                out.append((n, i, oz, nz))
    changed = {(n, i) for n, i, _, _ in out}
    calm = [abs(resid[k]) for k in good if k not in changed]
    summary = {
        "corrected": len(out), "bridged": len(bridged & changed), "runs": len(runs),
        "measured": len(good), "fit_inliers": int(inl.sum()), "untrusted": n_untrusted,
        "slope": a, "intercept": b,
        "fit_mad": float(np.median(calm)) if calm else 0.0,   # median |residual|, kept LEDs
    }
    return out, summary


# --------------------------------------------------------------------------
# Persistence
# --------------------------------------------------------------------------
def save_measurements(path, meas, rotate=0, threshold=40):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "time": time.time(),
            "rotate": rotate, "threshold": threshold,
            "meas": [[n, i, x, y, p] for (n, i), (x, y, p) in meas.items()]}
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, path)


def load_measurements(path):
    """Return (meta, meas) from refine.json; meta has timestamp/rotate/threshold."""
    with open(path) as f:
        data = json.load(f)
    meas = {(str(n), int(i)): (float(x), float(y), float(p)) for n, i, x, y, p in data["meas"]}
    meta = {k: data.get(k) for k in ("timestamp", "time", "rotate", "threshold")}
    return meta, meas


def apply_to_coords(path, corrections, backup=True):
    """Write corrected z into tree_coords.csv in place (columns/order kept). Makes
    tree_coords_unrefined.csv first if no backup exists yet. Returns rows changed."""
    path = Path(path)
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        fields = rd.fieldnames
        rows = list(rd)
    if backup:
        bak = path.with_name("tree_coords_unrefined.csv")
        if not bak.exists():
            bak.write_bytes(path.read_bytes())
    fix = {(n, int(i)): nz for n, i, _, nz in corrections}
    changed = 0
    for r in rows:
        k = (r["node"], int(r["index"]))
        if k in fix:
            r["z"] = f"{fix[k]:.5f}"
            changed += 1
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)
    return changed
