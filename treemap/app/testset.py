"""Labeled test sets: one side of the tree scanned twice from the same propped phone.

  (1) a Blink scan, recorded           -> role "blink"
  (2) a Classic one-LED-at-a-time scan -> role "classic" (its per-LED pixel positions are the ground truth)

A test set lives next to the recordings:   <recordings root>/testsets/<id>/testset.json
                                                                          /ground_truth.json   (after finalize)
                                                                          /classic/<view>.csv  (phonemap output redirected here)
and points at two recording folders (<recordings root>/<rec_id>/meta.json, video, result_live.json, ...).

This module also owns the scoring math (score_rows) shared with tools/eval_recordings.py.
No import of app.py (the router is built by make_router(ctl) and only needs ctl.captures_dir / get_config()).
"""
import csv
import json
import math
import os
import re
import threading
import time
import uuid
from pathlib import Path

import numpy as np

try:
    from fastapi import APIRouter, Body, HTTPException
except Exception:  # pragma: no cover - the scoring/store parts work without fastapi
    APIRouter = Body = HTTPException = None

VIEWS = ("front", "right", "back", "left")
ROLES = ("blink", "classic")
NORM_LONG = 1920.0               # "1080p-equivalent": the long side of the frame is scaled to 1920 px
TOL_PX = 6.0                     # a decoded ID further than this from that ID's ground truth is WRONG
MIN_GT_CONF = 0.0                # default confidence floor for ground-truth LEDs in scoring (eval tool uses 0.15)
GT_SOURCES = ("classic_csv", "result_live", "meta.live_result")
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")
_lock = threading.RLock()


class TestSetError(Exception):
    __test__ = False                                    # not a pytest class

    def __init__(self, status, msg):
        super().__init__(msg)
        self.status, self.message = status, msg


# --------------------------------------------------------------------------- paths / json helpers
def recordings_root(ctl=None):
    """Where recordings live.  Order: ctl.recordings_root (attr or method), $TREEMAP_RECORDINGS, recordings.media_root()
    ($TREEMAP_MEDIA, /media/treemap/recordings, DATA_DIR/recordings), <captures_dir>/../recordings."""
    r = getattr(ctl, "recordings_root", None) if ctl is not None else None
    if callable(r):
        r = r()
    if r:
        return Path(r)
    if os.environ.get("TREEMAP_RECORDINGS"):
        return Path(os.environ["TREEMAP_RECORDINGS"])
    try:
        import recordings
        return Path(recordings.media_root())
    except Exception:
        pass
    cap = getattr(ctl, "captures_dir", None)
    if cap:
        return Path(cap).parent / "recordings"
    import datadir
    return datadir.path("recordings")


def testsets_dir(root):
    return Path(root) / "testsets"


def check_id(v, what="id"):
    if not isinstance(v, str) or not _ID_RE.match(v) or v in (".", ".."):
        raise TestSetError(400, f"bad {what}")
    return v


def classic_dir(root, testset_id):
    """Folder the classic (phonemap) scan of this test set must write its captures into instead of captures/.
    Creates it.  Raises TestSetError(404) when the test set does not exist, 409 when it is already final."""
    d = testsets_dir(root) / check_id(testset_id, "testset_id")
    if not (d / "testset.json").is_file():
        raise TestSetError(404, "No such test set.")
    if _read_json(d / "testset.json", {}).get("status") == "final":
        raise TestSetError(409, "This test set is already finalized.")
    (d / "classic").mkdir(exist_ok=True)
    return d / "classic"


def _read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def _write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    tmp.replace(path)


# --------------------------------------------------------------------------- row extraction
def _is_row(d):
    return (isinstance(d, dict) and "x" in d and "y" in d
            and any(k in d for k in ("index", "global", "id", "led", "gi")))


def extract_rows(obj, depth=0):
    """Find the list of decoded-LED dicts inside a result blob (live result, offline result, finish response, ...).
    A row needs x, y and one of index / global / id / led.  Returns [] when none."""
    if depth > 4 or obj is None:
        return []
    if isinstance(obj, list):
        if obj and all(_is_row(r) for r in obj):
            return obj
        for v in obj:
            if isinstance(v, (dict, list)):
                r = extract_rows(v, depth + 1)
                if r:
                    return r
        return []
    if isinstance(obj, dict):
        for k in ("rows", "decoded", "leds", "result", "positions", "items"):
            if k in obj:
                r = extract_rows(obj[k], depth + 1)
                if r:
                    return r
        for k, v in obj.items():
            if k in ("rows", "decoded", "leds", "result", "positions", "items"):
                continue
            if isinstance(v, (dict, list)):
                r = extract_rows(v, depth + 1)
                if r:
                    return r
    return []


def find_frame(*objs):
    """(frame_w, frame_h) from the first blob that has them (frame_w/frame_h, width/height, or a row's width/height)."""
    for o in objs:
        if not isinstance(o, dict):
            continue
        for a, b in (("frame_w", "frame_h"), ("width", "height"), ("fw", "fh")):
            if o.get(a) and o.get(b):
                return int(o[a]), int(o[b])
        rows = extract_rows(o)
        if rows and rows[0].get("width") and rows[0].get("height"):
            return int(rows[0]["width"]), int(rows[0]["height"])
    return None


def node_offsets(nodes):
    """{node name: first global index} from a schedule's / config's node list [{name, count}]."""
    off, c = {}, 0
    for i, n in enumerate(nodes or []):
        off[str(n.get("name", i))] = c
        c += int(n.get("count", 0))
    return off


def norm_rows(rows, frame=None):
    """Rows -> [{node, index, x, y, conf, fw, fh, gl}] (x, y in the row's own frame)."""
    out = []
    for r in rows or []:
        try:
            fw = int(r.get("width") or (frame[0] if frame else 0))
            fh = int(r.get("height") or (frame[1] if frame else 0))
            node = r.get("node")
            idx = r.get("index", r.get("id", r.get("led", r.get("gi"))))
            if idx is None:
                idx = r.get("global")
            conf = r.get("confidence", r.get("conf"))
            out.append({"node": "" if node is None else str(node), "index": int(idx), "x": float(r["x"]),
                        "y": float(r["y"]), "conf": None if conf is None else float(conf),
                        "fw": fw, "fh": fh, "gl": r.get("global")})
        except (KeyError, TypeError, ValueError):
            continue
    if not frame and any(not r["fw"] for r in out):
        raise TestSetError(400, "rows carry no frame size")
    return out


def _norm_scale(fw, fh):
    return NORM_LONG / float(max(fw, fh))


# --------------------------------------------------------------------------- ground truth
def read_classic_csv(path):
    """-> (rows[{node,index,x,y,peak}], (w, h)) from a map_tree-format captures csv."""
    rows, fw, fh = [], 0, 0
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            try:
                rows.append({"node": r["node"], "index": int(r["index"]), "x": float(r["x"]), "y": float(r["y"]),
                             "peak": float(r.get("peak") or 0.0)})
                fw, fh = int(r.get("width") or fw), int(r.get("height") or fh)
            except (KeyError, TypeError, ValueError):
                continue
    return rows, ((fw, fh) if fw and fh else None)


def build_ground_truth(view, ts_dir, classic_rec_dir=None):
    """ground_truth.json content from the classic scan.  Sources in order: the redirected captures csv
    (testsets/<id>/classic/<view>.csv), any csv in the classic recording folder, result_live.json, meta.live_result.
    Per-LED confidence: the row's own confidence if it has one, else its peak relative to the 90th percentile of peaks
    (capped at 1); LEDs whose position coincides (< 1.5 px at 1080p) with another LED's are capped at 0.3 (a reflection /
    a neighbour seen twice)."""
    rows, frame, source = [], None, None
    cdir = Path(ts_dir) / "classic"
    cands = [cdir / f"{view}.csv"] + sorted(cdir.glob("*.csv"))
    if classic_rec_dir:
        cands += sorted(Path(classic_rec_dir).glob("*.csv"))
    for p in cands:
        if p.is_file():
            rows, frame = read_classic_csv(p)
            if rows:
                source = "classic_csv:" + (str(p.relative_to(Path(ts_dir))) if str(p).startswith(str(ts_dir)) else p.name)
                break
    meta = _read_json(Path(classic_rec_dir) / "meta.json", {}) if classic_rec_dir else {}
    if not rows and classic_rec_dir:
        res = _read_json(Path(classic_rec_dir) / "result_live.json", None)
        for src, blob in (("result_live", res), ("meta.live_result", meta.get("live_result"))):
            r = extract_rows(blob)
            if r:
                frame = find_frame(blob, meta) or frame
                rows = [{"node": x.get("node", ""), "index": x.get("index", x.get("global", x.get("id"))),
                         "x": x["x"], "y": x["y"], "peak": x.get("peak"), "confidence": x.get("confidence")}
                        for x in r]
                source = src
                break
    if not rows:
        raise TestSetError(409, "The classic scan has no LED positions (no captures csv, no live result).")
    if frame is None:
        frame = find_frame(meta)
    if frame is None:
        raise TestSetError(409, "Cannot tell the frame size of the classic scan.")
    peaks = [float(r["peak"]) for r in rows if r.get("peak") not in (None, "") and float(r["peak"]) > 0]
    ref = float(np.percentile(peaks, 90)) if peaks else 0.0
    k = _norm_scale(*frame)
    pts = np.array([[r["x"] * k, r["y"] * k] for r in rows])
    leds = []
    for i, r in enumerate(rows):
        if r.get("confidence") is not None:
            conf = float(r["confidence"])
        elif r.get("peak") not in (None, "") and ref > 0:
            conf = min(1.0, max(0.0, float(r["peak"]) / ref))
        else:
            conf = 1.0
        d = np.hypot(*(pts - pts[i]).T)
        d[i] = 1e9
        dup = bool(len(pts) > 1 and d.min() < 1.5)
        if dup:
            conf = min(conf, 0.3)
        leds.append({"node": str(r["node"]), "index": int(r["index"]), "x": round(float(r["x"]), 2),
                     "y": round(float(r["y"]), 2), "conf": round(conf, 3),
                     "peak": None if r.get("peak") in (None, "") else round(float(r["peak"]), 2), "dup_pos": dup})
    leds.sort(key=lambda e: (e["node"], e["index"]))
    return {"version": 1, "view": view, "frame_w": int(frame[0]), "frame_h": int(frame[1]), "source": source,
            "n": len(leds), "leds": leds, "created": time.time()}


# --------------------------------------------------------------------------- alignment of the two reference frames
def _first_gray(video_path, width=480):
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    try:
        ok, fr = cap.read()
    finally:
        cap.release()
    if not ok or fr is None:
        return None
    g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if fr.ndim == 3 else fr
    h, w = g.shape[:2]
    return cv2.resize(g, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA), (w, h)


def phase_shift(video_a, video_b):
    """Residual shift of video_a's first frame relative to video_b's (static room features; LEDs are off in both
    lead-in frames), in 1080p-equivalent px, as (dx, dy, response) or None.  Response < ~0.05 means 'no usable detail'."""
    try:
        import cv2
        a, b = _first_gray(video_a), _first_gray(video_b)
        if a is None or b is None:
            return None
        (ga, (wa, ha)), (gb, _) = a, b
        if ga.shape != gb.shape:
            return None

        def prep(g):
            g = g.astype(np.float32)
            return g - cv2.GaussianBlur(g, (0, 0), 6)           # high-pass: kill the exposure / vignette difference
        win = cv2.createHanningWindow(ga.shape[::-1], cv2.CV_32F)
        (dx, dy), resp = cv2.phaseCorrelate(prep(gb), prep(ga), win)       # shift taking b onto a
        k = _norm_scale(wa, ha) * wa / ga.shape[1]
        return float(dx * k), float(dy * k), float(resp)
    except Exception:
        return None


def estimate_alignment(gt, blink_rows, blink_frame, blink_video=None, classic_video=None):
    """How much the blink scan's reference frame is shifted against the classic one (blink - classic), 1080p px.
    Primary: median offset of the LEDs both scans located (needs >= 12).  Cross-check: phase correlation of the two
    videos' dark lead-in frames (static features).  Returns {dx, dy, method, n_matched, mad_px, phase, warn}."""
    out = {"dx": 0.0, "dy": 0.0, "method": "none", "n_matched": 0, "mad_px": None, "phase": None, "warn": []}
    gk = _norm_scale(gt["frame_w"], gt["frame_h"])
    g = {(e["node"], e["index"]): (e["x"] * gk, e["y"] * gk) for e in gt["leds"] if e["conf"] >= 0.3}
    d = []
    if blink_rows and blink_frame:
        for r in norm_rows(blink_rows, blink_frame):
            p = g.get((r["node"], r["index"]))
            if p is not None:
                k = _norm_scale(r["fw"], r["fh"])
                d.append((r["x"] * k - p[0], r["y"] * k - p[1]))
    d = np.array([v for v in d if math.hypot(*v) < 60.0]).reshape(-1, 2)
    out["n_matched"] = int(len(d))
    ph = phase_shift(blink_video, classic_video) if blink_video and classic_video else None
    if ph:
        out["phase"] = {"dx": round(ph[0], 2), "dy": round(ph[1], 2), "response": round(ph[2], 3)}
    if len(d) >= 12:
        m = np.median(d, axis=0)
        out.update(dx=round(float(m[0]), 2), dy=round(float(m[1]), 2), method="matched_leds",
                   mad_px=round(float(np.median(np.hypot(*(d - m).T))), 2))
    elif ph and ph[2] >= 0.05:
        out.update(dx=round(ph[0], 2), dy=round(ph[1], 2), method="phase_correlation")
    mag = math.hypot(out["dx"], out["dy"])
    if mag > 12:
        out["warn"].append("phone moved between the two scans")
    elif mag > 3:
        out["warn"].append("small shift between the two scans (compensated when scoring)")
    if out["method"] == "matched_leds" and ph and ph[2] >= 0.15 and math.hypot(ph[0] - out["dx"], ph[1] - out["dy"]) > 5:
        out["warn"].append("static-feature shift disagrees with the matched-LED shift")
    if out["method"] == "none":
        out["warn"].append("could not measure the alignment (too few matched LEDs, no video detail)")
    return out


# --------------------------------------------------------------------------- scoring
def score_rows(rows, gt, *, frame=None, tol_px=TOL_PX, shift=(0.0, 0.0), min_gt_conf=MIN_GT_CONF,
               groups=1, offsets=None, max_listed=60):
    """Score decoded rows against a ground_truth dict.

    Everything is compared in 1080p-equivalent px (long side scaled to 1920).  `shift` = (dx, dy) in those px, the
    measured offset of the scanned frame against the ground-truth frame (testset alignment) - the ground truth is
    moved by it before comparing.  A row is
      correct  - its ID has a ground-truth position within tol_px
      WRONG    - its ID's ground-truth position is farther than tol_px, or (ID not in the ground truth) the row sits
                 within tol_px/2 of ANOTHER ID's ground-truth position
      unverified - its ID has no (or only a below-min_gt_conf) ground truth and nothing else is near
    recall = correct / eligible ground-truth LEDs.  rms = position RMS of the correct rows (px, 1080p-equiv);
    rms_verified includes the wrong ones.  Duplicated IDs: the more confident row is scored, the rest counted in `dups`.
    groups / offsets: LED global = offsets[node] + index; group = global % groups (blink groups) for the breakdown."""
    groups = max(1, int(groups or 1))
    offsets = offsets or {}
    gk = _norm_scale(gt["frame_w"], gt["frame_h"])
    elig, allgt = {}, {}
    for e in gt["leds"]:
        p = (e["x"] * gk + shift[0], e["y"] * gk + shift[1])
        allgt[(e["node"], e["index"])] = p
        if e["conf"] >= min_gt_conf:
            elig[(e["node"], e["index"])] = p
    keys = list(elig)
    pts = np.array([elig[k] for k in keys]).reshape(-1, 2)

    def grp(node, idx):
        return (offsets.get(node, 0) + idx) % groups if groups > 1 else 0

    best, dups = {}, 0
    for r in norm_rows(rows, frame):
        k = (r["node"], r["index"])
        if k in best:
            dups += 1
            if (r["conf"] or 0) <= (best[k]["conf"] or 0):
                continue
        best[k] = r
    stat = {"correct": 0, "wrong": 0, "unverified": 0}
    err, err_all, wrong_ids = [], [], []
    per_g = {g: {"gt": 0, "correct": 0, "wrong": 0, "err": []} for g in range(groups)}
    per_n = {}
    for (node, idx) in keys:
        per_g[grp(node, idx)]["gt"] += 1
        per_n.setdefault(node, {"gt": 0, "correct": 0, "wrong": 0})["gt"] += 1
    for (node, idx), r in sorted(best.items()):
        k = _norm_scale(r["fw"], r["fh"])
        pos = (r["x"] * k, r["y"] * k)
        key = (node, idx)
        g = grp(node, idx)
        pn = per_n.setdefault(node, {"gt": 0, "correct": 0, "wrong": 0})
        if key in elig:
            d = math.hypot(pos[0] - elig[key][0], pos[1] - elig[key][1])
            err_all.append(d)
            if d <= tol_px:
                stat["correct"] += 1
                err.append(d)
                per_g[g]["correct"] += 1
                per_g[g]["err"].append(d)
                pn["correct"] += 1
            else:
                stat["wrong"] += 1
                per_g[g]["wrong"] += 1
                pn["wrong"] += 1
                wrong_ids.append({"node": node, "index": idx, "kind": "far", "dist_px": round(d, 2),
                                  "pos": [round(pos[0], 1), round(pos[1], 1)],
                                  "gt": [round(elig[key][0], 1), round(elig[key][1], 1)]})
            continue
        near = None
        if len(pts):
            dd = np.hypot(*(pts - np.array(pos)).T)
            j = int(np.argmin(dd))
            if dd[j] <= tol_px / 2 and keys[j] != key:
                near = (keys[j], float(dd[j]))
        if near:
            stat["wrong"] += 1
            per_g[g]["wrong"] += 1
            pn["wrong"] += 1
            wrong_ids.append({"node": node, "index": idx, "kind": "id_conflict", "dist_px": round(near[1], 2),
                              "pos": [round(pos[0], 1), round(pos[1], 1)],
                              "gt_id": [near[0][0], near[0][1]]})
        else:
            stat["unverified"] += 1
    n_gt = len(elig)

    def rms(v):
        return round(float(math.sqrt(sum(x * x for x in v) / len(v))), 3) if v else None
    return {"n_gt": n_gt, "n_gt_total": len(allgt), "excluded_low_conf": len(allgt) - n_gt,
            "decoded": len(best), "dups": dups, "correct": stat["correct"], "wrong": stat["wrong"],
            "unverified": stat["unverified"], "recall": round(stat["correct"] / n_gt, 4) if n_gt else None,
            "rms_px": rms(err), "rms_verified_px": rms(err_all), "max_err_px": round(max(err), 2) if err else None,
            "tol_px": tol_px, "shift_px": [round(shift[0], 2), round(shift[1], 2)],
            "wrong_ids": wrong_ids[:max_listed],
            "per_group": {str(g): {"gt": v["gt"], "correct": v["correct"], "wrong": v["wrong"],
                                   "recall": round(v["correct"] / v["gt"], 4) if v["gt"] else None,
                                   "rms_px": rms(v["err"])} for g, v in per_g.items()} if groups > 1 else {},
            "per_node": {n: dict(v, recall=round(v["correct"] / v["gt"], 4) if v["gt"] else None)
                         for n, v in per_n.items()}}


# --------------------------------------------------------------------------- recording folders
def video_path(rec_dir):
    rec_dir = Path(rec_dir)
    for name in ("video.mp4", "video.webm", "video.mov", "video.mkv", "video.avi"):
        if (rec_dir / name).is_file():
            return rec_dir / name
    for p in sorted(rec_dir.iterdir()) if rec_dir.is_dir() else []:
        if p.suffix.lower() in (".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v"):
            return p
    return None


def live_rows(rec_dir):
    """(rows, frame, source) of the live decode stored with a recording: result_live.json, else meta.live_result."""
    rec_dir = Path(rec_dir)
    meta = _read_json(rec_dir / "meta.json", {})
    for src, blob in (("result_live.json", _read_json(rec_dir / "result_live.json", None)),
                      ("meta.live_result", meta.get("live_result"))):
        rows = extract_rows(blob)
        if rows:
            return rows, find_frame(blob, meta), src
    return [], find_frame(meta), None


def find_schedule(*objs, depth=0):
    """A dict that looks like the blink schedule (symbol_ms + nodes/repeats) anywhere in the given blobs."""
    for o in objs:
        if isinstance(o, dict):
            if "symbol_ms" in o and "repeats" in o and ("nodes" in o or "n" in o):
                return o
            if depth < 4:
                for v in o.values():
                    r = find_schedule(v, depth=depth + 1)
                    if r:
                        return r
        elif isinstance(o, list) and depth < 4:
            for v in o[:50]:
                r = find_schedule(v, depth=depth + 1)
                if r:
                    return r
    return None


# --------------------------------------------------------------------------- store
class TestSets:
    __test__ = False

    def __init__(self, root):
        self.root = Path(root)

    @property
    def base(self):
        return testsets_dir(self.root)

    def _dir(self, tid):
        d = self.base / check_id(tid, "testset id")
        if not (d / "testset.json").is_file():
            raise TestSetError(404, "No such test set.")
        return d

    def _load(self, tid):
        return _read_json(self._dir(tid) / "testset.json", {})

    def _save(self, ts):
        _write_json(self._dir(ts["id"]) / "testset.json", ts)

    def _rec(self, rec_id):
        d = self.root / check_id(rec_id, "rec_id")
        if not d.is_dir():
            raise TestSetError(404, f"No such recording: {rec_id}")
        return d

    def _meta_update(self, rec_dir, **kv):
        p = Path(rec_dir) / "meta.json"
        with _lock:
            m = _read_json(p, {}) if p.exists() else {}
            for k, v in kv.items():
                if v is None:
                    m.pop(k, None)
                else:
                    m[k] = v
            _write_json(p, m)

    # ---- CRUD
    def create(self, view, notes=""):
        if view not in VIEWS:
            raise TestSetError(400, f"view must be one of {list(VIEWS)}")
        tid = time.strftime("ts_%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:4]
        with _lock:
            ts = {"id": tid, "view": view, "notes": str(notes or "")[:500], "created": time.time(), "status": "open",
                  "recordings": {"blink": None, "classic": None}}
            (self.base / tid).mkdir(parents=True, exist_ok=True)
            _write_json(self.base / tid / "testset.json", ts)
        return ts

    def summary(self, ts):
        s = {k: ts.get(k) for k in ("id", "view", "notes", "created", "status", "recordings", "finalized")}
        s["n_gt"] = (ts.get("summary") or {}).get("n_gt")
        s["scores"] = (ts.get("summary") or {}).get("scores")
        s["alignment"] = (ts.get("summary") or {}).get("alignment")
        return s

    def list(self):
        out = []
        for p in sorted(self.base.glob("*/testset.json")) if self.base.is_dir() else []:
            ts = _read_json(p, None)
            if isinstance(ts, dict) and ts.get("id"):
                out.append(self.summary(ts))
        out.sort(key=lambda s: -(s.get("created") or 0))
        return out

    def get(self, tid, with_gt=False):
        ts = self._load(tid)
        self._discover(ts)
        out = dict(ts)
        if with_gt:
            out["ground_truth"] = _read_json(self._dir(tid) / "ground_truth.json", None)
        return out

    def delete(self, tid):
        import shutil
        with _lock:
            d = self._dir(tid)
            ts = _read_json(d / "testset.json", {})
            for rid in (ts.get("recordings") or {}).values():
                if rid and (self.root / rid).is_dir():
                    kv = {"testset_id": None, "role": None}
                    if ts.get("status") == "final":
                        kv["pinned"] = None                      # we pinned it at finalize
                    self._meta_update(self.root / rid, **kv)
            shutil.rmtree(d, ignore_errors=True)
        return {"ok": True}

    def attach(self, tid, rec_id, role):
        if role not in ROLES:
            raise TestSetError(400, f"role must be one of {list(ROLES)}")
        with _lock:
            ts = self._load(tid)
            if ts.get("status") == "final":
                raise TestSetError(409, "This test set is already finalized; delete it to start over.")
            rec = self._rec(rec_id)
            for r, rid in (ts.get("recordings") or {}).items():
                if rid == rec_id and r != role:
                    raise TestSetError(409, f"That recording is already attached as {r}.")
            meta = _read_json(rec / "meta.json", {})
            if meta.get("testset_id") not in (None, tid):
                raise TestSetError(409, "That recording belongs to another test set.")
            self._meta_update(rec, testset_id=tid, role=role)
            ts["recordings"][role] = rec_id
            self._save(ts)
        return self.summary(ts)

    def _discover(self, ts):
        """Recorder stamped {testset_id, role} into meta.json: attach those recordings automatically."""
        if ts.get("status") == "final" or all((ts.get("recordings") or {}).values()):
            return
        changed = False
        for p in sorted(self.root.glob("*/meta.json"), key=lambda q: q.stat().st_mtime):
            m = _read_json(p, {})
            role = m.get("role")
            if m.get("testset_id") == ts["id"] and role in ROLES:
                if ts["recordings"].get(role) != p.parent.name:
                    ts["recordings"][role] = p.parent.name          # the newest one wins (a re-scan replaces)
                    changed = True
        if changed:
            self._save(ts)

    # ---- finalize
    def finalize(self, tid):
        with _lock:
            ts = self._load(tid)
            self._discover(ts)
            rec = ts.get("recordings") or {}
            if not (rec.get("blink") and rec.get("classic")):
                missing = [r for r in ROLES if not rec.get(r)]
                raise TestSetError(409, "Missing the " + " and ".join(missing) + " recording.")
            bdir, cdir = self._rec(rec["blink"]), self._rec(rec["classic"])
            d = self._dir(tid)
            gt = build_ground_truth(ts["view"], d, cdir)
            rows, frame, src = live_rows(bdir)
            bmeta = _read_json(bdir / "meta.json", {})
            sched = find_schedule(bmeta, _read_json(bdir / "server_log.json", {}))
            align = estimate_alignment(gt, rows, frame, video_path(bdir), video_path(cdir))
            gt["alignment"] = align
            _write_json(d / "ground_truth.json", gt)
            scores = {}
            if rows and frame:
                scores["live"] = score_rows(rows, gt, frame=frame, shift=(align["dx"], align["dy"]),
                                            groups=(sched or {}).get("groups", 1),
                                            offsets=node_offsets((sched or {}).get("nodes")), max_listed=20)
                scores["live"]["source"] = src
            for r in rec.values():
                self._meta_update(self.root / r, pinned=True)
            ts.update(status="final", finalized=time.time(),
                      summary={"n_gt": gt["n"], "frame_w": gt["frame_w"], "frame_h": gt["frame_h"],
                               "gt_source": gt["source"], "alignment": align, "scores": scores,
                               "low_conf": sum(1 for e in gt["leds"] if e["conf"] < 0.3)})
            self._save(ts)
        return self.summary(ts) | {"summary": ts["summary"]}

    def score(self, tid, min_gt_conf=0.15):
        """Recompute the live score of a finalized test set."""
        ts = self._load(tid)
        if ts.get("status") != "final":
            raise TestSetError(409, "Finalize the test set first.")
        gt = _read_json(self._dir(tid) / "ground_truth.json", None)
        bdir = self._rec(ts["recordings"]["blink"])
        rows, frame, _ = live_rows(bdir)
        sched = find_schedule(_read_json(bdir / "meta.json", {}), _read_json(bdir / "server_log.json", {}))
        al = gt.get("alignment") or {}
        return score_rows(rows, gt, frame=frame, shift=(al.get("dx", 0.0), al.get("dy", 0.0)),
                          min_gt_conf=min_gt_conf, groups=(sched or {}).get("groups", 1),
                          offsets=node_offsets((sched or {}).get("nodes")))


# --------------------------------------------------------------------------- router
def make_router(ctl):
    """FastAPI router for /api/testsets.  The recordings root is resolved per request (recordings_root(ctl))."""
    router = APIRouter(prefix="/api/testsets", tags=["testsets"])

    def store():
        return TestSets(recordings_root(ctl))

    def call(fn, *a, **kw):
        try:
            return fn(*a, **kw)
        except TestSetError as e:
            raise HTTPException(e.status, e.message)

    @router.post("")
    def create(body: dict = Body(default={})):
        ts = call(store().create, (body or {}).get("view"), (body or {}).get("notes", ""))
        return {"testset_id": ts["id"], "view": ts["view"]}

    @router.get("")
    def list_all():
        return {"testsets": store().list()}

    @router.get("/{tid}")
    def get_one(tid: str, gt: int = 0):
        return call(store().get, tid, bool(gt))

    @router.post("/{tid}/attach")
    def attach(tid: str, body: dict = Body(...)):
        return call(store().attach, tid, body.get("rec_id"), body.get("role"))

    @router.post("/{tid}/finalize")
    def finalize(tid: str):
        return call(store().finalize, tid)

    @router.get("/{tid}/score")
    def score(tid: str, min_gt_conf: float = 0.15):
        return call(store().score, tid, min_gt_conf)

    @router.delete("/{tid}")
    def delete(tid: str):
        return call(store().delete, tid)

    return router
