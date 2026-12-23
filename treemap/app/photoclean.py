"""AI cleanup: Claude outlines the tree in each scan photo; spots outside it are not lights of the tree.

A reflection in a window or a glow on the wall blinks the same code as the real light, so the decoder cannot
tell; one look at the photo can.  Claude only draws the outline.  Which spots are dropped, and whether that makes
the map better, is decided here by measurement.  The scans themselves are never changed: the dropped spots are
listed in captures/ai_cleanup.json, tied to the exact scan they were judged on.
"""
import base64
import json
import os
from pathlib import Path

import cv2
import numpy as np

import solve_3d

FILE = "ai_cleanup.json"
MARGIN = 0.015              # of the picture height: a spot this close outside the outline is still kept
MAX_DROP = 0.20             # more than this share of a side outside = the outline is wrong, not the lights
PHOTO_SIZE = 1280
TOLERANCE = 1.05            # the hidden-sightings error may be this much larger: it is noisy when little is dropped
SLACK = 0.001               # ... or larger by this share of the tree height, which is noise on a very exact map

SYSTEM = """You help map the lights on a Christmas tree. You get one photo per side of the same tree. A program has already found blinking lights in each photo, but some of what it found is not on the tree: reflections in windows, mirrors, picture glass, a TV or a shiny floor, and glow on walls. Your job is to outline the tree, so that everything outside can be ignored.

Every photo has a grid: x runs from 0 (left) to 1000 (right), y from 0 (top) to 1000 (bottom). Read positions off the grid lines, which are labelled every 100.

For each photo trace the outer edge of the tree clockwise from the top with 16 to 30 points:
- Follow the tips of the branches closely, including branches that stick out, and the ornaments hanging from them.
- Lights sit on branches out to the tips, so when unsure put the line just outside the branches, never inside them.
- Leave out windows, walls, furniture, floor and the tree skirt or stand, even when they show through or right next to the branches.
- A bare leader or topper at the top belongs to the tree.

Also list what could reflect or catch light next to the tree. Reply with ONLY one JSON object, no prose:
{"photos": [{"view": "front|right|back|left", "outline": [[x, y], ...], "nearby": ["dark window right of the tree", ...]}]}"""


def photo(path):
    """Scan photo with the coordinate grid, as JPEG bytes (None when unreadable)."""
    img = cv2.imread(str(path))
    if img is None:
        return None
    k = PHOTO_SIZE / max(img.shape[:2])
    if k < 1:
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    mean = float(img.mean())
    if mean < 90:                                                  # taken in the dark: lift the shadows
        g = max(0.35, np.log(90 / 255) / np.log(max(mean, 2.0) / 255))
        img = cv2.LUT(img, (255 * (np.arange(256) / 255.0) ** g).astype(np.uint8))
    h, w = img.shape[:2]
    lines = img.copy()
    for t in range(100, 1000, 100):
        cv2.line(lines, (t * w // 1000, 0), (t * w // 1000, h), (255, 255, 0), 1)
        cv2.line(lines, (0, t * h // 1000), (w, t * h // 1000), (255, 255, 0), 1)
    img = cv2.addWeighted(lines, 0.45, img, 0.55, 0)
    for t in range(100, 1000, 100):
        for p in ((t * w // 1000 - 14, 14), (2, t * h // 1000 + 5), (w - 36, t * h // 1000 + 5)):
            cv2.putText(img, str(t), p, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, str(t), p, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return buf.tobytes() if ok else None


def parse(obj, views):
    """Claude's reply -> {view: {"outline": Nx2 array in 0..1, "nearby": [...]}}; bad entries are left out."""
    out = {}
    items = obj.get("photos") if isinstance(obj, dict) else None
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict) or it.get("view") not in views or it["view"] in out:
            continue
        try:
            poly = np.array(it.get("outline"), float)
        except (TypeError, ValueError):
            continue
        if poly.ndim != 2 or poly.shape[1] != 2 or not 6 <= len(poly) <= 200 or not np.isfinite(poly).all():
            continue
        poly = np.clip(poly / 1000.0, 0, 1)
        if cv2.contourArea(poly.astype(np.float32)) < 0.03:
            continue
        near = it.get("nearby")
        out[it["view"]] = {"outline": poly, "nearby": [" ".join(str(n).split())[:120] for n in near
                                                       if isinstance(n, str)][:6] if isinstance(near, list) else []}
    return out


def ask(photos, api_key, model):
    """photos: [(view, jpeg)] -> parse() result.  Raises llm.LLMError."""
    import llm
    content = []
    for v, jpg in photos:
        content += [{"type": "text", "text": f"Photo of the {v} side:"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                 "data": base64.standard_b64encode(jpg).decode()}}]
    content.append({"type": "text", "text": "Outline the tree in each photo. Answer with the JSON object."})
    text = llm.call_claude(api_key, model, SYSTEM, [{"role": "user", "content": content}], effort="medium")
    try:
        res = parse(llm.extract_json(text), [v for v, _ in photos])
    except ValueError:
        res = {}
    if not res:
        raise llm.LLMError("Claude's outlines could not be read. Try again.")
    return res


def outside(view, outline):
    """Rows of a solver view that lie clearly outside the outline (0..1 of the picture)."""
    w, h = view["frame_w"], view["frame_h"]
    poly = (outline * [w, h]).astype(np.float32)
    return [r for r in view["rows"]
            if cv2.pointPolygonTest(poly, (float(r["x"]), float(r["y"])), True) < -MARGIN * h]


def _key(r):
    return str(r["node"]), int(r["index"])


def without(views, drop):
    """views minus {view name: {(node, index), ...}}."""
    return [dict(v, rows=[r for r in v["rows"] if _key(r) not in drop.get(v["name"], ())]) for v in views]


def _predict_error(train, test, res):
    """Distance (share of the tree height) between test sightings and where the map says they should be."""
    from scipy.optimize import least_squares
    pos = {(str(n), int(i)): p for n, i, p in zip(res["node"], res["index"], np.c_[res["x"], res["y"], res["z"]])}
    err = {}
    for vi, a in zip(res["used_views"], res["angles_deg"]):
        v, want = train[vi], test.get(train[vi]["name"], [])
        if not want:
            continue
        ph, H = np.radians(a), v["frame_h"] / 2
        Q = np.array([pos[_key(r)] for r in v["rows"]]); O = np.array([(r["x"], r["y"]) for r in v["rows"]], float)
        sc = max(float(np.ptp(np.percentile(O[:, 1], [2, 98]))), 1.0)

        def proj(p, Q):
            k = 1 - (Q[:, 0] * np.sin(ph) - Q[:, 1] * np.cos(ph)) / p[4]
            u = p[0] * (Q[:, 0] * np.cos(ph) + Q[:, 1] * np.sin(ph) + p[1]) / k
            w = p[0] * (Q[:, 2] + p[2]) / k
            return np.c_[u * np.cos(p[3]) - w * np.sin(p[3]), -u * np.sin(p[3]) - w * np.cos(p[3])]
        O = (O - [v["frame_w"] / 2, H]) / sc
        fit = least_squares(lambda p: (proj(p, Q) - O).ravel(), [1, 0, -.5, 0, 1.5], loss="soft_l1", f_scale=.02,
                            bounds=([.3, -2, -3, -.3, .7], [3, 2, 3, .3, 12]))
        T = (np.array([(r["x"], r["y"]) for r in want], float) - [v["frame_w"] / 2, H]) / sc
        e = np.hypot(*(proj(fit.x, np.array([pos[_key(r)] for r in want])) - T).T)
        err.update({(v["name"], *_key(r)): float(x) for r, x in zip(want, e)})
    return err


def no_worse(before, after):
    return after <= max(TOLERANCE * before, before + SLACK)


def compare(views, drop, folds=4, **kw):
    """Hide some undisputed sightings, build the map with and without the dropped spots, and see which one
    predicts the hidden ones better.  -> (error before, error after), medians as a share of the tree height."""
    clean = without(views, drop)
    seen = {}
    for v in clean:
        for r in v["rows"]:
            seen.setdefault(_key(r), []).append(v["name"])
    rng = np.random.default_rng(0)
    multi = sorted(k for k, s in seen.items() if len(s) >= 3)
    rng.shuffle(multi)
    if len(multi) < 40:
        return None
    before, after = {}, {}
    for f in range(folds):
        hide = {}
        for k in multi[f::folds]:
            k = (str(k[0]), int(k[1]))
            hide.setdefault(seen[k][rng.integers(len(seen[k]))], set()).add(k)
        test = {v["name"]: [r for r in v["rows"] if _key(r) in hide.get(v["name"], ())] for v in clean}
        for src, out in ((views, before), (clean, after)):
            tr = without(src, hide)
            out.update(_predict_error(tr, test, solve_3d.solve_captures(tr, **kw)))
    both = [k for k in before if k in after]
    return float(np.median([before[k] for k in both])), float(np.median([after[k] for k in both]))


# ---- the list of dropped spots ------------------------------------------------------
def _stamp(captures_dir, view):
    return (Path(captures_dir) / f"{view}.csv").stat().st_mtime_ns


def save(captures_dir, drop):
    p = Path(captures_dir) / FILE
    data = {v: {"scan": _stamp(captures_dir, v), "drop": sorted([n, i] for n, i in ks)} for v, ks in drop.items() if ks}
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, p)


def load(captures_dir):
    """{view: {(node, index), ...}} for the scans the list was made from (a new scan of a side voids its part)."""
    out = {}
    try:
        data = json.loads((Path(captures_dir) / FILE).read_text())
        for v, d in data.items():
            if (Path(captures_dir) / f"{v}.csv").exists() and d["scan"] == _stamp(captures_dir, v):
                out[v] = {(str(n), int(i)) for n, i in d["drop"]}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}
    return out


def clear(captures_dir):
    (Path(captures_dir) / FILE).unlink(missing_ok=True)


def picture(captures_dir, view, outline, dropped):
    """Write <view>_cleanup.jpg: the outline and a red ring round every dropped spot."""
    img = cv2.imread(str(Path(captures_dir) / f"{view['name']}_frame.jpg"))
    if img is None:
        return
    k = 900 / max(img.shape[:2])
    img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    cv2.polylines(img, [(outline * [w, h]).astype(np.int32)], True, (120, 230, 120), 2, cv2.LINE_AA)
    for r in dropped:
        c = int(r["x"] * w / view["frame_w"]), int(r["y"] * h / view["frame_h"])
        cv2.circle(img, c, 9, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.circle(img, c, 9, (60, 60, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(Path(captures_dir) / f"{view['name']}_cleanup.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])


def plan(views, outlines):
    """-> (drop {view: keys}, dropped rows {view: rows}, ignored [views whose outline cannot be right])."""
    drop, rows, ignored = {}, {}, []
    for v in views:
        o = outlines.get(v["name"])
        if o is None or not v["frame_w"] or not v["frame_h"]:
            ignored.append(v["name"])
            continue
        out = outside(v, o["outline"])
        if len(out) > MAX_DROP * len(v["rows"]):
            ignored.append(v["name"])
            continue
        rows[v["name"]] = out
        drop[v["name"]] = {_key(r) for r in out}
    return drop, rows, ignored
