#!/usr/bin/env python3
"""Combine the per-view captures into 3D LED coordinates.

Usage:  python solve_3d.py [--threshold 40] [--captures captures] [--out .] [--mirror]

VIEW / AXIS CONVENTION  (world: z up, tree axis = z, viewed from above)
----------------------------------------------------------------------
The camera walks counter-clockwise around the tree (seen from above), always
looking at the trunk, same distance and height:

    view    theta   camera stands at   image-right direction in world
    front     0     -y  (0, -R)        +x
    right    90     +x  (+R, 0)        +y
    back    180     +y  (0, +R)        -x
    left    270     -x  (-R, 0)        -y

Image-right unit vector = (cos theta, sin theta).  So for an LED at (x, y, z)
the horizontal image coordinate is  h = x*cos(theta) + y*sin(theta):
    front:  h =  x      back:  h = -x
    right:  h =  y      left:  h = -y
Inverting: x = mean(h_front, -h_back),  y = mean(h_right, -h_left).
(The camera is treated as orthographic; fine when the camera is far from the tree.)

If your camera image is mirrored (DroidCam has a "mirror" option) use --mirror.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

VIEW_ANGLES = {"front": 0, "right": 90, "back": 180, "left": 270}
OUTLIER_DIST = 0.15      # drop detection if this far from neighbor midpoint...
NEIGHBOR_AGREE = 0.10    # ...and the two neighbors agree within this
NODE_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def read_capture(path):
    """Read one captures/<view>.csv -> list of (node, index, x, y, peak)."""
    with open(path, newline="") as f:
        return [(r["node"], int(r["index"]), float(r["x"]), float(r["y"]), float(r["peak"]))
                for r in csv.DictReader(f)]


def read_frame_size(path):
    """(width, height) of the camera frame a capture CSV was made from, or None."""
    with open(path, newline="") as f:
        r = next(csv.DictReader(f), None)
    try:
        return int(r["width"]), int(r["height"])
    except (TypeError, KeyError, ValueError):
        return None


# Direction from the tree toward each camera position (world x, y).
TOWARD_CAMERA = {"front": (0, -1), "right": (1, 0), "back": (0, 1), "left": (-1, 0)}


def solve(capture_dir, threshold=40.0, mirror=False, verbose=True, smooth=True,
          camera_distance=1.0):
    """Return a dict of arrays (one entry per LED, ordered by node then index):
    node, index, x, y, z, r, theta_deg, nviews, interp, fully_interp.

    Steps: per-view normalisation -> drop detections that break string continuity ->
    align every view's scale/offset to the consensus (views shot from different
    distances) -> combine with cross-view outlier rejection -> fill gaps along the
    string -> light robust smoothing along the string (LEDs are evenly spaced on a wire).
    """
    capture_dir = Path(capture_dir)
    views, sizes = {}, {}
    for name in VIEW_ANGLES:
        p = capture_dir / f"{name}.csv"
        if p.exists():
            views[name] = read_capture(p)
            sizes[name] = read_frame_size(p)
    if not views:
        raise FileNotFoundError(f"No view CSVs found in {capture_dir}")

    # Global LED table: nodes in order of first appearance, count = max index + 1.
    node_names, node_count = [], {}
    for rows in views.values():
        for node, idx, *_ in rows:
            if node not in node_count:
                node_names.append(node)
                node_count[node] = 0
            node_count[node] = max(node_count[node], idx + 1)
    offset, n_total = {}, 0
    for nm in node_names:
        offset[nm] = n_total
        n_total += node_count[nm]
    node_arr = np.concatenate([[nm] * node_count[nm] for nm in node_names]).astype(object)
    index_arr = np.concatenate([np.arange(node_count[nm]) for nm in node_names])
    segs = [slice(offset[nm], offset[nm] + node_count[nm]) for nm in node_names]

    # ---- A. per-view normalisation + continuity filter -------------------------
    H, Zv, W, axis_of, sign_of, ZC = {}, {}, {}, {}, {}, {}
    for name, rows in views.items():
        theta = np.radians(VIEW_ANGLES[name])
        px, py, peak = (np.full(n_total, np.nan) for _ in range(3))
        for node, idx, x, y, pk in rows:
            g = offset[node] + idx
            px[g], py[g], peak[g] = x, y, pk
        det = np.nan_to_num(peak, nan=0.0) >= threshold
        if det.sum() < 10:
            if verbose:
                print(f"  view {name}: only {det.sum()} detections - skipped")
            continue
        cx = np.median(px[det])
        y_top, y_bot = np.percentile(py[det], [2, 98])
        scale = max(y_bot - y_top, 1.0)
        h = (px - cx) / scale
        if mirror:
            h = -h
        z = (y_bot - py) / scale
        fs = sizes.get(name)
        ZC[name] = (y_bot - fs[1] / 2) / scale if fs else 0.5  # camera height (image centre row)
        n0 = det.sum()
        for _ in range(2):
            det &= ~continuity_mask(det, h, z, segs)
        h[~det] = np.nan
        z[~det] = np.nan
        H[name], Zv[name], W[name] = h, z, np.where(det, peak, 0.0)
        axis_of[name] = 0 if np.isclose(np.sin(theta), 0) else 1
        sign_of[name] = round(np.cos(theta) if axis_of[name] == 0 else np.sin(theta))
        if verbose:
            print(f"  view {name}: {det.sum()}/{n_total} detections used "
                  f"({n0 - det.sum()} dropped as string-continuity outliers)")
    if not H:
        raise ValueError("No usable views")

    # ---- B. align views to each other (scale/offset in z, centre in h) ---------
    names = list(H)
    for _ in range(3):
        zc = _robust_combine([Zv[n] for n in names], [W[n] for n in names], 0.08)
        for n in names:
            m = ~np.isnan(Zv[n]) & ~np.isnan(zc)
            if m.sum() < 15:
                continue
            a, b = _robust_line(Zv[n][m], zc[m])
            if 0.5 < a < 2.0:
                Zv[n] = a * Zv[n] + b
                H[n] = a * H[n]
                ZC[n] = a * ZC[n] + b
        for pair in (("front", "back"), ("right", "left")):
            if all(p in H for p in pair):
                hs = sign_of[pair[0]] * H[pair[0]] + sign_of[pair[1]] * H[pair[1]]
                hd = sign_of[pair[0]] * H[pair[0]] - sign_of[pair[1]] * H[pair[1]]
                m = ~np.isnan(hs)
                if m.sum() >= 10:
                    # world coord from both = signed h; disagreement = 2*delta -> split it
                    delta = np.median(sign_of[pair[0]] * H[pair[0]][m] - sign_of[pair[1]] * H[pair[1]][m]) / 2
                    H[pair[0]] = H[pair[0]] - sign_of[pair[0]] * delta
                    H[pair[1]] = H[pair[1]] + sign_of[pair[1]] * delta

    # ---- C. combine with cross-view outlier rejection --------------------------
    def combine(Hs, Zs):
        Z = _robust_combine([Zs[n] for n in names], [W[n] for n in names], 0.08)
        X = _robust_combine([sign_of[n] * Hs[n] for n in names if axis_of[n] == 0],
                            [W[n] for n in names if axis_of[n] == 0], 0.12)
        Y = _robust_combine([sign_of[n] * Hs[n] for n in names if axis_of[n] == 1],
                            [W[n] for n in names if axis_of[n] == 1], 0.12)
        X = np.full(n_total, np.nan) if X is None else X
        Y = np.full(n_total, np.nan) if Y is None else Y
        return X, Y, Z

    X, Y, Z = combine(H, Zv)

    # ---- C2. perspective correction ---------------------------------------------
    # The camera is close (about one tree-height away), so bulbs on the near side
    # of the tree look further from the image centre than bulbs near the trunk.
    # Using the depth that the perpendicular views give us, undo that magnification.
    if camera_distance and camera_distance > 0:
        D = float(camera_distance)
        for _ in range(3):
            Xf = np.where(np.isnan(X), 0.0, X - np.nanmedian(X))
            Yf = np.where(np.isnan(Y), 0.0, Y - np.nanmedian(Y))
            Hc, Zc = {}, {}
            for n in names:
                ux, uy = TOWARD_CAMERA[n]
                toward = np.clip(Xf * ux + Yf * uy, -0.6 * D, 0.6 * D)
                k = (D - toward) / D            # >1 behind the trunk, <1 in front
                Hc[n] = H[n] * k
                Zc[n] = ZC[n] + (Zv[n] - ZC[n]) * k
            X, Y, Z = combine(Hc, Zc)
    nviews = np.sum([~np.isnan(Zv[n]) for n in names], axis=0)

    # ---- D. fill gaps along each string ----------------------------------------
    interp = np.zeros(n_total, bool)
    for sl, nm in zip(segs, node_names):
        for arr in (X, Y, Z):
            seg = arr[sl]
            bad = np.isnan(seg)
            interp[sl] |= bad
            if bad.all():
                seg[:] = 0.0
                if verbose:
                    print(f"  WARNING: node {nm} has no data for one coordinate")
            elif bad.any():
                ii = np.arange(len(seg))
                seg[bad] = np.interp(ii[bad], ii[~bad], seg[~bad])

    # ---- E. robust smoothing along the wire ------------------------------------
    if smooth:
        for sl in segs:
            for arr in (X, Y, Z):
                arr[sl] = _smooth_string(arr[sl])

    # Normalize: z -> [0,1]; x,y centered; same scale factor for all three.
    s = Z.max() - Z.min()
    s = s if s > 0 else 1.0
    Z = (Z - Z.min()) / s
    X = (X - np.median(X)) / s
    Y = (Y - np.median(Y)) / s

    return {
        "node": node_arr, "index": index_arr, "x": X, "y": Y, "z": Z,
        "r": np.hypot(X, Y), "theta_deg": np.degrees(np.arctan2(Y, X)),
        "nviews": nviews, "interp": interp, "fully_interp": nviews == 0,
    }


def continuity_mask(det, h, z, segs, window=4):
    """True where a detection sits far from the median of its string neighbours
    (index +/- window) in this view. LEDs are evenly spaced on the wire, so a point
    that jumps away from all its neighbours is a misdetection (room light, wrong decode)."""
    bad = np.zeros(len(det), bool)
    for sl in segs:
        d, hh, zz = det[sl], h[sl], z[sl]
        n = len(d)
        ok = np.where(d)[0]
        if len(ok) < 5:
            continue
        steps = [np.hypot(hh[i + 1] - hh[i], zz[i + 1] - zz[i]) for i in ok if i + 1 < n and d[i + 1]]
        step = np.median(steps) if steps else 0.05
        lim = max(0.10, 4.0 * step)
        for i in ok:
            nb = [j for j in range(max(0, i - window), min(n, i + window + 1)) if j != i and d[j]]
            if len(nb) < 2:
                continue
            mh, mz = np.median(hh[nb]), np.median(zz[nb])
            # allow more room for neighbours further along the wire
            span = np.median(np.abs(np.array(nb) - i))
            if np.hypot(hh[i] - mh, zz[i] - mz) > lim + step * span:
                bad[sl.start + i] = True
    return bad


def _robust_combine(vals, weights, tol):
    """Per-LED weighted mean over views after dropping estimates more than `tol`
    from the per-LED median (when >= 3 views) or, for 2 disagreeing views, keeping
    the brighter detection. NaN where no view saw the LED."""
    if not vals:
        return None
    import warnings
    warnings.filterwarnings("ignore", message="All-NaN slice")
    V = np.vstack(vals)
    Wt = np.vstack(weights).astype(float)
    Wt[np.isnan(V)] = 0.0
    with np.errstate(all="ignore"):
        med = np.nanmedian(V, axis=0)
    cnt = (~np.isnan(V)).sum(0)
    far = np.abs(V - med) > tol
    far &= (cnt >= 3)[None, :]
    two = cnt == 2
    if two.any():
        spread = np.nanmax(V, 0) - np.nanmin(V, 0)
        dis = two & (spread > 2 * tol)
        if dis.any():
            Wm = np.where(np.isnan(V), -1, Wt)
            best = np.argmax(Wm, 0)
            for k in np.where(dis)[0]:
                far[:, k] = True
                far[best[k], k] = False
    Wt[far] = 0.0
    with np.errstate(all="ignore"):
        out = np.where(Wt.sum(0) > 0, np.nansum(np.nan_to_num(V) * Wt, 0) / Wt.sum(0), np.nan)
    return out


def _robust_line(x, y, iters=3):
    """Fit y ~ a*x + b, re-fitting after dropping points beyond 2.5 MAD."""
    m = np.ones(len(x), bool)
    a, b = 1.0, 0.0
    for _ in range(iters):
        if m.sum() < 5:
            break
        A = np.vstack([x[m], np.ones(m.sum())]).T
        (a, b), *_ = np.linalg.lstsq(A, y[m], rcond=None)
        r = y - (a * x + b)
        mad = np.median(np.abs(r[m])) + 1e-6
        m = np.abs(r) < 2.5 * 1.4826 * mad
    return a, b


def _smooth_string(v):
    """Replace spikes (vs rolling median of 5) and apply a gentle [1,2,1] blend."""
    n = len(v)
    if n < 5:
        return v
    pad = np.pad(v, 2, mode="edge")
    med = np.median(np.lib.stride_tricks.sliding_window_view(pad, 5), axis=1)
    r = v - med
    mad = np.median(np.abs(r)) * 1.4826 + 1e-6
    v = np.where(np.abs(r) > max(3 * mad, 0.04), med, v)
    p1 = np.pad(v, 1, mode="edge")
    return 0.25 * p1[:-2] + 0.5 * p1[1:-1] + 0.25 * p1[2:]


def outlier_mask(det, h, z, node_names, offset, node_count):
    """True where a detection is a gross outlier vs. its two string neighbors.

    A point is dropped if both neighbors (index-1, index+1) were detected in this
    view, they agree with each other (< NEIGHBOR_AGREE apart), and the point is
    > OUTLIER_DIST from their midpoint.
    """
    bad = np.zeros(len(det), bool)
    for nm in node_names:
        o, c = offset[nm], node_count[nm]
        if c < 3:
            continue
        d, hh, zz = det[o:o + c], h[o:o + c], z[o:o + c]
        ok = d[1:-1] & d[:-2] & d[2:]
        nb_gap = np.hypot(hh[2:] - hh[:-2], zz[2:] - zz[:-2])
        mid_h, mid_z = (hh[2:] + hh[:-2]) / 2, (zz[2:] + zz[:-2]) / 2
        dist = np.hypot(hh[1:-1] - mid_h, zz[1:-1] - mid_z)
        with np.errstate(invalid="ignore"):
            bad[o + 1:o + c - 1] = ok & (nb_gap < NEIGHBOR_AGREE) & (dist > OUTLIER_DIST)
    return bad


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------
def write_csv(res, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["node", "index", "x", "y", "z", "detected_views", "interpolated",
                    "r", "theta_deg"])
        for i in range(len(res["x"])):
            w.writerow([res["node"][i], int(res["index"][i]),
                        f"{res['x'][i]:.5f}", f"{res['y'][i]:.5f}", f"{res['z'][i]:.5f}",
                        int(res["nviews"][i]), int(res["interp"][i]),
                        f"{res['r'][i]:.5f}", f"{res['theta_deg'][i]:.2f}"])


HTML = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Tree LED map</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>html,body,#plot{height:100%;margin:0}</style></head>
<body><div id="plot"></div>
<script>
const data = __DATA__;
const layout = {
  margin: {l:0, r:0, t:30, b:0},
  title: "Tree LEDs (hollow gray = interpolated)",
  scene: {aspectmode: "data",
          xaxis: {title: "x"}, yaxis: {title: "y"}, zaxis: {title: "z (up)"}}
};
Plotly.newPlot("plot", data, layout, {responsive: true});
</script></body></html>
"""


def write_preview(res, path):
    traces = []
    nodes = list(dict.fromkeys(res["node"]))
    for k, nm in enumerate(nodes):
        color = NODE_COLORS[k % len(NODE_COLORS)]
        for interp in (False, True):
            m = (res["node"] == nm) & (res["interp"] == interp)
            if not m.any():
                continue
            traces.append({
                "type": "scatter3d", "mode": "markers",
                "name": f"{nm}" + (" (interpolated)" if interp else ""),
                "x": res["x"][m].round(4).tolist(),
                "y": res["y"][m].round(4).tolist(),
                "z": res["z"][m].round(4).tolist(),
                "text": [f"node {nm} idx {i}" for i in res["index"][m]],
                "hoverinfo": "text",
                "marker": ({"size": 4, "symbol": "circle-open", "color": "gray",
                            "line": {"color": "gray", "width": 2}} if interp
                           else {"size": 3, "color": color}),
            })
    Path(path).write_text(HTML.replace("__DATA__", json.dumps(traces)), encoding="utf-8")


def node_stats(res):
    """Per-node summary dicts (shared by the CLI printout and the GUI)."""
    out = []
    for nm in dict.fromkeys(res["node"]):
        m = res["node"] == nm
        nv = res["nviews"][m]
        out.append({"node": str(nm), "leds": int(m.sum()),
                    "seen_1plus": int((nv >= 1).sum()), "seen_2plus": int((nv >= 2).sum()),
                    "interpolated": int(res["interp"][m].sum()),
                    "never_seen": int((nv == 0).sum())})
    return out


def print_stats(res):
    print("\nPer-node stats:")
    for s in node_stats(res):
        print(f"  node {s['node']}: {s['leds']} LEDs | >=1 view: {s['seen_1plus']} | "
              f">=2 views: {s['seen_2plus']} | interpolated (any coord): "
              f"{s['interpolated']} | never seen: {s['never_seen']}")


def read_coords_csv(path):
    """Load a tree_coords.csv written by write_csv into the same dict layout as solve()."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    f64 = lambda k: np.array([float(r[k]) for r in rows])
    return {"node": np.array([r["node"] for r in rows], dtype=object),
            "index": np.array([int(r["index"]) for r in rows]),
            "x": f64("x"), "y": f64("y"), "z": f64("z"),
            "nviews": np.array([int(r["detected_views"]) for r in rows]),
            "interp": np.array([bool(int(r["interpolated"])) for r in rows])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--threshold", type=float, default=40)
    ap.add_argument("--captures", default="captures")
    ap.add_argument("--out", default=".")
    ap.add_argument("--mirror", action="store_true", help="camera image is mirrored")
    args = ap.parse_args()

    res = solve(args.captures, args.threshold, args.mirror)
    out = Path(args.out)
    write_csv(res, out / "tree_coords.csv")
    write_preview(res, out / "preview.html")
    print_stats(res)
    print(f"\nWrote {out / 'tree_coords.csv'} and {out / 'preview.html'}")


if __name__ == "__main__":
    main()
