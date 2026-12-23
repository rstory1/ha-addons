"""Where the ornaments hang: Claude names them in the scan photos, the scans say which lights are around them.

Claude gives a name, a spot in the photo and a colour.  The lights of an ornament are the ones that side's scan found
closest to that spot, so this needs no 3D accuracy.  An ornament visible from two sides is merged when both spots
are at the same place on the 3D tree.  The result is kept in ornaments.json next to the map.
"""
import base64
import colorsys
import json
import os
import re
from pathlib import Path

import cv2
import numpy as np

MAX_LIGHTS = 30             # kept per ornament, nearest first
MAX_DIST = 0.13             # of the tree height in the photo: lights farther away do not light this ornament
SAME_PLACE = 0.22           # of the tree height: the same name from two sides this close is one ornament
MAX_ORNAMENTS = 80

SYSTEM = """You find the ornaments on a Christmas tree, so that the lights around each one can be controlled. You get one photo per side of the same tree.

Every photo has a grid: x runs from 0 (left) to 1000 (right), y from 0 (top) to 1000 (bottom). Read positions off the grid lines, which are labelled every 100.

For each photo list the ornaments that hang on the tree and can be told apart, up to 25, the most recognisable first:
- "name": two or three plain words a family member would use, such as "football", "red hat", "white snowflake", "blue stocking". Use the same name for the same ornament in different photos. When two different ornaments look alike, add what sets them apart ("small red ball", "red ball").
- "x", "y": the middle of the ornament itself, not of its ribbon or hook.
- "color": its most striking colour as "#rrggbb", as it would look in daylight.
Skip light bulbs, plain branches, the tree skirt, the stand and everything that is not on the tree. Skip what you cannot recognise; a missing ornament is better than a wrong one. If an ornament shows a person, call it "photo ornament" and do not describe or name the person. Do not use names of people written on ornaments.

Reply with ONLY one JSON object, no prose:
{"photos": [{"view": "front|right|back|left", "ornaments": [{"name": "football", "x": 412, "y": 655, "color": "#7a3b1e"}, ...]}]}"""


def glow_color(rgb):
    """The ornament's colour as a light can show it: full brightness, stronger; gray and white become warm white."""
    h, s, v = colorsys.rgb_to_hsv(*(max(0, min(255, int(c))) / 255.0 for c in rgb))
    if s < 0.22 or v < 0.12:
        return [255, 190, 110]
    return [int(round(255 * c)) for c in colorsys.hsv_to_rgb(h, min(1.0, 0.35 + s * 0.9), 1.0)]


def parse(obj, views):
    """Claude's reply -> [{name, view, x, y (0..1), color}]; unusable entries are left out."""
    out = []
    items = obj.get("photos") if isinstance(obj, dict) else None
    for ph in items if isinstance(items, list) else []:
        if not isinstance(ph, dict) or ph.get("view") not in views or not isinstance(ph.get("ornaments"), list):
            continue
        for o in ph["ornaments"][:40]:
            if not isinstance(o, dict) or not isinstance(o.get("name"), str):
                continue
            name = " ".join(re.sub(r"[^\w '&-]", " ", o["name"].lower()).split())[:40]
            try:
                x, y = float(o["x"]) / 1000.0, float(o["y"]) / 1000.0
            except (KeyError, TypeError, ValueError):
                continue
            if not name or name == "all" or not (0 <= x <= 1 and 0 <= y <= 1):
                continue
            m = re.fullmatch(r"#?([0-9a-fA-F]{6})", str(o.get("color", "")).strip())
            rgb = [int(m[1][i:i + 2], 16) for i in (0, 2, 4)] if m else [255, 255, 255]
            out.append({"name": name, "view": ph["view"], "x": x, "y": y, "color": glow_color(rgb)})
    return out


def ask(photos, api_key, model):
    """photos: [(view, jpeg with grid)] -> parse() result.  Raises llm.LLMError."""
    import llm
    content = []
    for v, jpg in photos:
        content += [{"type": "text", "text": f"Photo of the {v} side:"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                 "data": base64.standard_b64encode(jpg).decode()}}]
    content.append({"type": "text", "text": "List the ornaments in each photo. Answer with the JSON object."})
    text = llm.call_claude(api_key, model, SYSTEM, [{"role": "user", "content": content}], effort="medium")
    try:
        obj = llm.extract_json(text)
    except ValueError:
        obj = None
    if not isinstance(obj, dict) or not isinstance(obj.get("photos"), list):
        raise llm.LLMError("Claude's list of ornaments could not be read. Try again.")
    return parse(obj, [v for v, _ in photos])


def locate(found, views, coords):
    """Spots -> ornaments [{name, color, height, angle, views, at, lights: [[strand, number], ...] nearest first}].

    views: solver views (name, rows, frame_w, frame_h); coords: effects.load_coords()."""
    pos = {(str(n), int(i)): p for n, i, p in
           zip(coords["node"], coords["index"], np.c_[coords["x"], coords["y"], coords["z"]])}
    side = {v["name"]: v for v in views}
    spots = []
    for f in found:
        v = side.get(f["view"])
        if v is None:
            continue
        rows = [r for r in v["rows"] if (str(r["node"]), int(r["index"])) in pos]
        if len(rows) < 10:
            continue
        xy = np.array([(r["x"], r["y"]) for r in rows], float)
        tall = max(float(np.ptp(np.percentile(xy[:, 1], [2, 98]))), 1.0)
        d = np.hypot(*(xy - [f["x"] * v["frame_w"], f["y"] * v["frame_h"]]).T) / tall
        near = [(float(d[j]), (str(rows[j]["node"]), int(rows[j]["index"]))) for j in np.argsort(d)[:MAX_LIGHTS]
                if d[j] <= MAX_DIST]
        if not near:
            continue                                                 # nothing to light it with, or not on the tree
        at = np.median([pos[k] for _, k in near[:5]], axis=0)
        spots.append(dict(f, near=near, at=at))
    groups = []
    for s in spots:
        g = next((g for g in groups if g[0]["name"] == s["name"] and all(q["view"] != s["view"] for q in g)
                  and np.linalg.norm(g[0]["at"] - s["at"]) < SAME_PLACE), None)
        if g:
            g.append(s)
        else:
            groups.append([s])
    out = []
    for g in groups[:MAX_ORNAMENTS]:
        best = {}
        for d, k in (n for s in g for n in s["near"]):
            best[k] = min(d, best.get(k, 9.0))
        at = np.mean([s["at"] for s in g], axis=0)
        out.append({"name": g[0]["name"], "color": g[0]["color"], "views": [s["view"] for s in g],
                    "height": round(float(at[2]), 3), "angle": round(float(np.degrees(np.arctan2(at[1], at[0]))) % 360, 1),
                    "at": [round(float(c), 4) for c in at],
                    "lights": [list(k) for k in sorted(best, key=lambda k: (best[k], k))[:MAX_LIGHTS]]})
    count = {}
    for o in out:                                                    # one name each: "red ball", "red ball 2"
        base = o["name"]
        count[base] = count.get(base, 0) + 1
        if count[base] > 1:
            o["name"] = f"{base} {count[base]}"
    out.sort(key=lambda o: ((o["angle"] - 270) % 360, -o["height"]))  # round the tree, starting at the front
    return out


def save(path, items):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"ornaments": items}, indent=1))
    os.replace(tmp, path)


def load(path):
    try:
        items = json.loads(Path(path).read_text())["ornaments"]
        return [o for o in items if o["name"] and o["lights"] and len(o["color"]) == 3]
    except (OSError, ValueError, KeyError, TypeError):
        return []


def picture(captures_dir, view, found):
    """<view>_ornaments.jpg: the photo with every named ornament marked."""
    img = cv2.imread(str(Path(captures_dir) / f"{view}_frame.jpg"))
    if img is None:
        return False
    k = 1100 / max(img.shape[:2])
    img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    for f in (f for f in found if f["view"] == view):
        c = int(f["x"] * w), int(f["y"] * h)
        cv2.circle(img, c, 12, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.circle(img, c, 12, tuple(f["color"][::-1]), 2, cv2.LINE_AA)
        tw = cv2.getTextSize(f["name"], cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[0][0]
        p = (max(2, min(w - tw - 2, c[0] - tw // 2)), c[1] + 25)
        cv2.putText(img, f["name"], p, cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, f["name"], p, cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return cv2.imwrite(str(Path(captures_dir) / f"{view}_ornaments.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
