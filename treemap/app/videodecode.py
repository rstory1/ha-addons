"""Decode a hand-held blink scan from its recorded video (server side, after the upload).

The phone's live check follows the picture with one reference frame and throws frames away when the fit gets poor.
Hand-held, a tree breaks that: near branches move differently from the wall behind them, and hundreds of lights
change all the time.  Here every frame is lined up with the first frame of its blink group:
  1  ~2000 corners are tracked (Lucas-Kanade) on a high-passed picture whose bright spots are clipped
  2  a similarity fit gives the overall movement, the local median of what is left gives the parallax
  3  the BLUE channel is warped back: white blinking LEDs are bright in it, steady warm-white strings are not
Then the brightness at every blinking spot goes through blinkdecode, exactly as in a live scan.  The groups'
positions are brought into one common picture at the end.
"""
import collections
import json
import time
from pathlib import Path

import cv2
import numpy as np

import blinkdecode
import blinkmap
import offline_decode

LONG = 1280                 # working resolution (long side)
CLIP = 150                  # gray level above which a light no longer counts as texture
MAX_LOCAL = 0.012           # largest believable local shift on top of the overall movement (fraction of LONG)
SEARCH_MS = 1200            # clock error between the phone's video and the server that is searched
MIN_MATCH = 0.80            # match of the best spots below this: the clock search found nothing


class Aligner:
    """Lines frames up with one reference frame."""

    def __init__(self, ref_hp):
        self.ref = ref_hp
        self.h, self.w = ref_hp.shape
        pts = cv2.goodFeaturesToTrack(ref_hp, 2000, 0.005, max(6, LONG // 130))
        self.pts = pts if pts is not None else np.zeros((0, 1, 2), np.float32)
        self.ny, self.nx = max(4, self.h // 38), max(4, self.w // 38)
        gx, gy = np.meshgrid((np.arange(self.nx) + .5) * self.w / self.nx, (np.arange(self.ny) + .5) * self.h / self.ny)
        b = self.pts[:, 0]
        d = (gx.ravel()[:, None] - b[None, :, 0]) ** 2 + (gy.ravel()[:, None] - b[None, :, 1]) ** 2
        self.near = np.argsort(d, 1)[:, :40]
        self.X, self.Y = np.meshgrid(np.arange(self.w, dtype=np.float32), np.arange(self.h, dtype=np.float32))
        self.guess = self.pts.copy()

    def track(self, cur_hp, guess=None):
        """(M 2x3, local shift grid) taking reference positions to `cur_hp`, or None when the picture was lost."""
        if len(self.pts) < 30:
            return None
        g = (self.guess if guess is None else guess).astype(np.float32).copy()
        q, st, _ = cv2.calcOpticalFlowPyrLK(self.ref, cur_hp, self.pts, g, winSize=(21, 21), maxLevel=3,
                                            flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        ok = st[:, 0] > 0
        if ok.sum() < 30:
            return None
        M, inl = cv2.estimateAffinePartial2D(self.pts[ok], q[ok], ransacReprojThreshold=4)
        if M is None or inl.sum() < max(20, 0.15 * len(self.pts)) or abs(np.hypot(M[0, 0], M[1, 0]) - 1) > 0.2:
            return None
        pred = self.pts[:, 0] @ M[:, :2].T + M[:, 2]
        res = q[:, 0] - pred
        good = ok & (np.hypot(res[:, 0], res[:, 1]) < MAX_LOCAL * LONG)
        nxt = pred[:, None].astype(np.float32)
        nxt[good] = q[good]
        self.guess = nxt
        res[~good] = 0.0
        loc = np.median(res[self.near], 1).reshape(self.ny, self.nx, 2).astype(np.float32)
        return M, cv2.GaussianBlur(loc, (3, 3), 0)

    def warp(self, img, fit):
        M, loc = fit
        L = cv2.resize(loc, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        M = M.astype(np.float32)
        return cv2.remap(img, M[0, 0] * self.X + M[0, 1] * self.Y + M[0, 2] + L[..., 0],
                         M[1, 0] * self.X + M[1, 1] * self.Y + M[1, 2] + L[..., 1], cv2.INTER_LINEAR)

    def where(self, xy, fit):
        """Reference positions (N,2) -> positions in the other picture."""
        M, loc = fit
        L = cv2.resize(loc, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        i = np.clip(np.rint(xy).astype(int), 0, [self.w - 1, self.h - 1])
        return xy @ M[:, :2].T + M[:, 2] + L[i[:, 1], i[:, 0]]


def highpass(bgr):
    g = np.minimum(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), CLIP).astype(np.float32)
    return np.clip((g - cv2.GaussianBlur(g, (0, 0), 6)) * 2 + 128, 0, 255).astype(np.uint8)


def _between(al, other_hp):
    """Fit from al's reference to another group's reference (a larger step than frame to frame)."""
    orb = cv2.ORB_create(3000)
    (k1, d1), (k2, d2) = orb.detectAndCompute(al.ref, None), orb.detectAndCompute(other_hp, None)
    if d1 is not None and d2 is not None:
        m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2)
        if len(m) >= 12:
            M, _ = cv2.estimateAffinePartial2D(np.float32([k1[a.queryIdx].pt for a in m]),
                                               np.float32([k2[a.trainIdx].pt for a in m]), ransacReprojThreshold=12)
            if M is not None:
                fit = al.track(other_hp, guess=(al.pts[:, 0] @ M[:, :2].T + M[:, 2])[:, None])
                if fit is not None:
                    return fit
    return al.track(other_hp, guess=al.pts)


def _candidates(stack, count):
    """(x, y) of the spots whose brightness changes most."""
    s, s2 = np.zeros(stack[0].shape, np.float32), np.zeros(stack[0].shape, np.float32)
    for a in stack:
        f = a.astype(np.float32)
        s += f
        s2 += f * f
    sd = np.sqrt(np.maximum(s2 / len(stack) - (s / len(stack)) ** 2, 0))
    y, x = np.nonzero((sd == cv2.dilate(sd, np.ones((7, 7)))) & (sd > 3.0))
    o = np.argsort(-sd[y, x])[:count]
    return np.column_stack([x[o], y[o]])


def _clock(t, V, t0, sch, E):
    """(shift ms, match): how much later than planned the video shows group codes; V (frames, spots)."""
    P, R, sym = int(sch["symbols_per_repeat"]), int(sch["repeats"]), float(sch["symbol_ms"])
    En = (E - E.mean(1, keepdims=True)) / E.std(1, keepdims=True)
    best = (-1.0, 0.0)
    top = max(6, V.shape[1] // 25)                       # the best spots only: most others are glow and noise
    for d in np.arange(-SEARCH_MS, SEARCH_MS + 1, 20.0):
        k = (t - t0 - d) / sym
        i = np.floor(k).astype(int)
        use = (i >= 0) & (i < R * P) & (k - i > 0.2) & (k - i < 0.85)
        X = np.zeros((P, V.shape[1]))
        n = np.zeros(P)
        np.add.at(X, i[use] % P, V[use])
        np.add.at(n, i[use] % P, 1)
        if (n == 0).any():
            continue
        X /= n[:, None]
        X = (X - X.mean(0)) / (X.std(0) + 1.0)
        best = max(best, (float(np.sort((En @ X / P).max(0))[-top:].mean()), float(d)))
    return best[1], best[0]


def decode(folder, progress=None, stop=None):
    """Result dict {found, total, view, frame_w, frame_h, rows, stats, schedule, tracks, frame (BGR), created}."""
    t_start = time.time()

    def tick(frac, msg=""):
        if progress:
            progress(min(1.0, frac), msg)
        if stop is not None and stop():
            raise offline_decode.Cancelled()

    rec = offline_decode.load_recording(folder)
    meta = rec["meta"]
    sch = meta.get("schedule") or offline_decode._find_schedule(meta)
    if not sch or "t0_epoch_ms" not in sch:
        raise ValueError("The recording has no blink schedule.")
    start = meta.get("rec_start_epoch_ms")
    if start is None:
        start = float(meta["perf_time_origin_ms"]) + float(meta["rec_start_perf_ms"])
    base = float(start) + float(meta.get("clock_offset_ms") or 0.0)
    G, sym = int(sch.get("groups", 1)), float(sch["symbol_ms"])
    P, R = int(sch["symbols_per_repeat"]), int(sch["repeats"])
    main = {k: v for k, v in sch.items() if k != "group_t0_override"}       # the first pass, not the redone groups
    t0 = [blinkmap.group_t0(main, g) - base for g in range(G)]               # ms on the video's clock
    span = [(a - 2 * sym, a + (R * P + 3) * sym) for a in t0]
    _, _, E = blinkdecode._words(int(sch["bits"]), P)

    src = offline_decode.VideoSource(rec["video"], meta)
    FW, FH = src.width, src.height
    k = min(1.0, LONG / max(FW, FH))
    W, H = int(round(FW * k)), int(round(FH * k))
    groups = {}
    cur = None

    def finish(c):
        """Candidates and brightness tracks of a complete group; frees its pictures."""
        g = c["g"]
        if len(c["blue"]) < 0.5 * R * P * sym / 1000.0 * min(src.fps, 1000.0 / sym * 2):
            groups[g] = dict(ref=c["al"].ref, al=c["al"], frames=len(c["blue"]), lost=c["lost"], xy=np.zeros((0, 2)))
            return
        xy = _candidates(c["blue"], 6 * int(sch["group_size"]))
        V = np.array([b[xy[:, 1], xy[:, 0]] for b in c["blue"]], float).reshape(len(c["blue"]), -1)
        t = np.array(c["t"])
        shift, match = _clock(t, V[:, :400], t0[g], main, E) if len(xy) else (0.0, 0.0)
        groups[g] = dict(ref=c["al"].ref, al=c["al"], xy=xy.astype(float), V=V, t=t, shift=shift, match=match,
                         frames=len(t), lost=c["lost"], bgr=c["bgr"])

    try:
        for _, pts, f in src.frames():
            ms = pts * 1000.0
            if ms > span[-1][1]:
                break
            g = next((i for i, (a, b) in enumerate(span) if a <= ms < (span[i + 1][0] if i + 1 < G else b)), None)
            if g is None:
                continue
            if cur is not None and cur["g"] != g:
                finish(cur)
                cur = None
            f = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA) if k < 1 else f
            hp = highpass(f)
            if cur is None:
                cur = {"g": g, "al": Aligner(hp), "blue": [], "t": [], "lost": 0, "bgr": f}
            fit = cur["al"].track(hp)
            if fit is None:
                cur["lost"] += 1
            else:
                cur["blue"].append(cv2.GaussianBlur(cur["al"].warp(f[..., 0], fit), (0, 0), 1.2))
                cur["t"].append(ms)
            if len(cur["t"]) % 10 == 0:
                tick(0.95 * (ms - span[0][0]) / (span[-1][1] - span[0][0]), f"group {g + 1} of {G}")
        if cur is not None:
            finish(cur)
    finally:
        src.close()

    tick(0.95, "reading the codes")
    usable = {g: d for g, d in groups.items() if len(d["xy"]) and d["match"] >= MIN_MATCH}
    # one clock for all groups: a group whose own search disagrees follows the others
    clock = float(np.median([d["shift"] for d in usable.values()])) if usable else 0.0
    home = min(usable, key=lambda g: abs(g - (G - 1) / 2)) if usable else None      # the picture all positions refer to
    tracks, lost_groups = [], []
    for g, d in sorted(usable.items()):
        xy = d["xy"]
        if g != home:
            fit = _between(d["al"], usable[home]["ref"])
            if fit is None:
                lost_groups.append(g)
                continue
            xy = d["al"].where(xy, fit)
        shift = d["shift"] if abs(d["shift"] - clock) <= sym else clock
        ts = d["t"] - shift
        for i, (x, y) in enumerate(xy):
            if 0 <= x < W and 0 <= y < H:
                tracks.append({"x": float((x + .5) / k - .5), "y": float((y + .5) / k - .5), "group": g,
                               "samples": np.column_stack([ts, d["V"][:, i], np.ones(len(ts))])})
    info = {}
    vs = dict(main, t0_epoch_ms=float(main["t0_epoch_ms"]) - base)                   # schedule on the video's clock
    rows = blinkdecode.decode(tracks, vs, 0.0, FW, FH, info=info) if tracks else []
    for r in rows:              # identified by its code, however dim: keep it above the solver's brightness threshold
        r["peak"] = min(255.0, 100.0 + r["peak"])
    total = int(sch["n"])
    stats = {"decoder": "video", "seconds": round(time.time() - t_start, 1), "clock_ms": clock,
             "strands": strand_counts(rows, sch),
             "groups": [{"group": g, "frames": d["frames"], "lost_frames": d["lost"], "spots": len(d["xy"]),
                         "match": round(d.get("match", 0.0), 3), "shift_ms": d.get("shift")} for g, d in sorted(groups.items())],
             "unplaced_groups": lost_groups,
             **{x: info.get(x) for x in ("sure_readings", "sure_impossible", "placed_by_wire", "off_wire", "dup_conflict")}}
    tick(1.0, f"{len(rows)}/{total}")
    return {"found": len(rows), "total": total, "view": meta.get("view") or sch.get("view"), "frame_w": FW, "frame_h": FH,
            "rows": rows, "stats": stats, "schedule": sch, "created": time.time(),
            "failed": [[t["x"], t["y"]] for t, s in zip(tracks, info.get("track_status") or []) if s not in ("ok", "dup")],
            "frame": usable[home]["bgr"] if usable else None}


def strand_counts(rows, schedule):
    """[{name, lights, found}] in wiring order."""
    c = collections.Counter(r["node"] for r in rows)
    return [{"name": n["name"], "lights": int(n["count"]), "found": c.get(n["name"], 0)} for n in schedule["nodes"]]


def save(result, folder):
    """result_offline.json, frame_offline.jpg and overlay_offline.png in the recording's folder."""
    d = Path(folder)
    img = result.pop("frame", None)
    failed = result.pop("failed", [])
    (d / "result_offline.json").write_text(json.dumps(result, separators=(",", ":"), default=float))
    if img is None:
        for n in ("frame_offline.jpg", "overlay_offline.png"):
            (d / n).unlink(missing_ok=True)
        return
    cv2.imwrite(str(d / "frame_offline.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(str(d / "overlay_offline.png"),
                blinkmap.draw_overlay(img, result["frame_w"], result["frame_h"], result["rows"], failed))


def write_side_files(result, folder, capture_dir, view):
    """Photo, overlay and debug file of the side, so the coach and the capture check see this result."""
    d, out = Path(folder), Path(capture_dir)
    for a, b in (("frame_offline.jpg", f"{view}_frame.jpg"), ("overlay_offline.png", f"{view}_overlay.png")):
        if (d / a).is_file():
            (out / b).write_bytes((d / a).read_bytes())
    st = result.get("stats") or {}
    (out / f"blink_{view}_debug.json").write_text(json.dumps(
        {"view": view, "saved_at": time.time(), "found": result["found"], "total": result["total"], "saved": True,
         "source": "video", "frame_w": result["frame_w"], "frame_h": result["frame_h"], "schedule": result.get("schedule"),
         "groups": st.get("groups"), "decode": {k: v for k, v in st.items() if isinstance(v, (int, float))},
         "client": {"notes": []},
         "tracks": [{"x": r["x"], "y": r["y"], "index": r["global"]} for r in result["rows"]]},
        separators=(",", ":"), default=float))
