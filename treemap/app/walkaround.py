"""Walk-around scan: turn many short decoded windows + compass headings into 3D LEDs.

Each sample: {heading_deg, rows:[{node,index,x,y[,peak]}], frame_w, frame_h}.
heading_deg is the phone's compass heading (iOS webkitCompassHeading, clockwise,
camera pointing at the tree).  Absolute offset and +-10 deg noise are fine: only
relative headings matter and solve_views() refines them.
"""
import numpy as np

import solve_3d


def aggregate_walk(samples, bin_deg=20.0, min_leds=30, heading_sign=-1):
    """Bin samples by heading, median-combine duplicate LEDs per bin -> views.

    heading_sign: the solver's ring angle is counter-clockwise from above while a
    compass is clockwise, so angle = -heading (use +1 for a mirrored convention).
    Returns a list of views {angle_deg, rows, frame_w, frame_h, n_samples}, sorted
    by bin, ready for solve_3d.solve_views().  Keep bin_deg about equal to the
    heading spacing of the windows: merging windows that are further apart than
    that smears the LEDs (each merged LED still sits at its own heading).
    """
    bins = {}
    for sm in samples:
        h = float(sm["heading_deg"]) % 360.0
        bins.setdefault(int(h // bin_deg), []).append((h, sm))
    views = []
    for b in sorted(bins):
        grp = bins[b]
        hs = np.radians([h for h, _ in grp])
        mean_h = np.degrees(np.arctan2(np.mean(np.sin(hs)), np.mean(np.cos(hs)))) % 360.0
        acc = {}
        for _, sm in grp:
            for r in sm["rows"]:
                acc.setdefault((r["node"], int(r["index"])), []).append(
                    (float(r["x"]), float(r["y"]), float(r.get("peak", 255.0))))
        rows = []
        for (node, idx), v in acc.items():
            a = np.array(v)
            rows.append({"node": node, "index": idx, "x": float(np.median(a[:, 0])),
                         "y": float(np.median(a[:, 1])), "peak": float(np.median(a[:, 2]))})
        if len(rows) < min_leds:
            continue
        fw = grp[0][1].get("frame_w"); fh = grp[0][1].get("frame_h")
        views.append({"angle_deg": heading_sign * mean_h, "rows": rows,
                      "frame_w": fw, "frame_h": fh, "n_samples": len(grp)})
    return views


def solve_walk(samples, bin_deg=20.0, min_leds=30, **kw):
    views = aggregate_walk(samples, bin_deg, min_leds)
    if len(views) < 3:
        raise ValueError(f"only {len(views)} usable heading bins - walk further around the tree")
    return solve_3d.solve_views(views, **kw)
