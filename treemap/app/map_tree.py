#!/usr/bin/env python3
"""Capture one camera view of the tree: light each LED in turn, find it in the image.

Usage:
    python map_tree.py --view front [--config config.json] [--json]
                       [--color 255,255,255] [--threshold 40] [--preview]

Writes captures/<view>.csv, captures/<view>_dark.png, captures/<view>_overlay.png
"""

import argparse
import csv
import json
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

import wled

VALID_VIEWS = ("front", "right", "back", "left")
BLUR = (11, 11)


# --------------------------------------------------------------------------
# Camera helpers
# --------------------------------------------------------------------------
def camera_backend():
    """DirectShow on Windows (works best with DroidCam), default elsewhere."""
    return cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY


_ROT = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


class RotatedCap:
    """Wraps a VideoCapture so every frame comes out rotated (phone held sideways)."""
    def __init__(self, cap, rotate):
        self.cap, self.code = cap, _ROT[rotate]

    def read(self):
        ok, f = self.cap.read()
        return ok, (cv2.rotate(f, self.code) if ok and f is not None else f)

    def __getattr__(self, name):  # release, set, get, isOpened...
        return getattr(self.cap, name)


def open_camera(index, width=1280, height=720, warmup=30, rotate=0):
    """Open a camera or raise RuntimeError (the GUI shows the message)."""
    if isinstance(index, str) and not index.strip().isdigit():
        # Network stream (DroidCam Wi-Fi: http://<phone-ip>:4747/video). No Windows client needed.
        cap = cv2.VideoCapture(index.strip())
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep latency low; capture also flushes frames
    else:
        cap = cv2.VideoCapture(int(index), camera_backend())
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open camera {index}. "
                           "Use 'Find camera' in Setup (or find_camera.py).")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    for _ in range(warmup):  # let auto exposure / white balance settle
        cap.read()
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera {index} opened at {w}x{h}" + (f", rotated {rotate}" if rotate else ""))
    rotate = int(rotate or 0) % 360
    return RotatedCap(cap, rotate) if rotate in _ROT else cap


def grab(cap, flush=0):
    """Read a frame, first discarding `flush` stale frames from the buffer."""
    for _ in range(flush):
        cap.read()
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("Camera read failed")
    return frame


def detect_peak(frame_bgr, dark_gray, mask=None):
    """Return (x, y, peak) of the brightest blurred difference vs the dark frame.
    If `mask` (uint8, 255 = tree area) is given, only search inside it."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    diff = cv2.subtract(gray, dark_gray)  # saturating: clips at 0
    if mask is not None:
        diff = cv2.bitwise_and(diff, diff, mask=mask)
    blur = cv2.GaussianBlur(diff, BLUR, 0)
    _, peak, _, loc = cv2.minMaxLoc(blur)
    return loc[0], loc[1], float(peak)


# --------------------------------------------------------------------------
# LED control (UDP by default, JSON fallback)
# --------------------------------------------------------------------------
class Lighter:
    def __init__(self, nodes, port, use_json):
        self.nodes = nodes
        self.use_json = use_json
        if use_json and any(int(n.get("start", 0)) for n in nodes):
            raise RuntimeError("strands that share a controller need UDP mode (no --json)")
        self.udp = [] if use_json else [
            wled.RealtimeUDP(n["ip"], n["count"], port, int(n.get("start", 0))) for n in nodes]

    def all_off(self):
        # In UDP mode WLED drops back to its own state 2 s after the last packet,
        # so "off" is re-sent regularly by the capture loop.
        for k, n in enumerate(self.nodes):
            if self.use_json:
                wled.set_single(n["ip"], None, None, n["count"])
            else:
                self.udp[k].blackout()

    def light(self, node_i, idx, rgb):
        """Light only LED `idx` of node `node_i`; every other node stays dark."""
        n = self.nodes[node_i]
        if self.use_json:
            wled.set_single(n["ip"], idx, rgb, n["count"])
            return
        for k, u in enumerate(self.udp):
            if k == node_i:
                frame = np.zeros((n["count"], 3), np.uint8)
                frame[idx] = rgb
                u.send(frame)
            else:
                u.blackout()  # also keeps the other nodes in realtime mode (dark)

    def light_many(self, node_i, leds):
        """Light several LEDs of node `node_i` ({idx: (r,g,b)}); everything else dark."""
        n = self.nodes[node_i]
        if self.use_json:
            raise RuntimeError("parallel capture needs UDP mode")
        for k, u in enumerate(self.udp):
            if k == node_i:
                frame = np.zeros((n["count"], 3), np.uint8)
                for idx, rgb in leds.items():
                    frame[idx] = rgb
                u.send(frame)
            else:
                u.blackout()

    def all_on(self, rgb):
        for k, n in enumerate(self.nodes):
            if self.use_json:
                wled.set_all(n["ip"], n["count"], rgb)
            else:
                self.udp[k].send(np.tile(np.array(rgb, np.uint8), (n["count"], 1)))

    def close(self):
        try:
            self.all_off()
            if self.use_json:
                for n in self.nodes:
                    wled.unfreeze(n["ip"])
        except Exception as e:  # never fail during cleanup
            print("cleanup warning:", e)
        for u in self.udp:
            u.close()


# --------------------------------------------------------------------------
# Modes
# --------------------------------------------------------------------------
def run_preview(cap, lighter):
    """Show the live camera with all LEDs dimly lit so you can aim/frame the tree."""
    print("Preview: frame the whole tree, then press q to quit.")
    last = 0.0
    while True:
        if time.perf_counter() - last > 0.5:  # re-send before the 2 s timeout
            lighter.all_on((40, 40, 40))
            last = time.perf_counter()
        frame = grab(cap)
        cv2.imshow("preview (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


def capture_dark(cap, lighter, settle, n=7):
    """All LEDs off -> median of n frames. Returns (bgr, gray)."""
    lighter.all_off()
    time.sleep(settle)
    for _ in range(3):
        cap.read()
    frames = []
    for _ in range(n):
        lighter.all_off()  # keep realtime alive / re-assert dark
        frames.append(grab(cap))
    dark = np.median(np.stack(frames), axis=0).astype(np.uint8)
    return dark, cv2.cvtColor(dark, cv2.COLOR_BGR2GRAY)


# Colors for parallel capture and the BGR channel each one shows up in.
PAR_COLORS = [((255, 0, 0), 2), ((0, 255, 0), 1), ((0, 0, 255), 0)]  # red, green, blue


def detect_rgb(frame_bgr, dark_bgr, mask=None, crosstalk=0.7):
    """Find one red, one green and one blue LED in the same frame.
    For each channel, score = channel diff - crosstalk * max(other channel diffs),
    so a green LED does not also register as red/blue. Returns [(x, y, peak)] in
    PAR_COLORS order."""
    d = cv2.subtract(frame_bgr, dark_bgr).astype(np.float32)  # per-channel, clipped at 0
    d = cv2.GaussianBlur(d, BLUR, 0)
    out = []
    for _, ch in PAR_COLORS:
        others = [c for c in range(3) if c != ch]
        score = d[:, :, ch] - crosstalk * np.maximum(d[:, :, others[0]], d[:, :, others[1]])
        if mask is not None:
            score[mask == 0] = 0
        _, peak, _, loc = cv2.minMaxLoc(score)
        out.append((loc[0], loc[1], max(0.0, float(peak))))
    return out


def mask_from_lit(lit_gray, dark_gray):
    """Tree-area mask (convex hull of the lit pixels, padded) from an all-on gray frame
    and the dark gray frame. Returns None if nothing usable lit up."""
    diff = cv2.GaussianBlur(cv2.subtract(lit_gray, dark_gray), (5, 5), 0)
    thr = max(25, 0.3 * float(np.percentile(diff, 99.5)))
    bw = (diff >= thr).astype(np.uint8) * 255
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # drop speckle
    pts = cv2.findNonZero(bw)
    h, w = dark_gray.shape
    if pts is None or len(pts) < 50:
        return None
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(pts), 255)
    pad = max(15, int(0.04 * max(h, w)))
    mask = cv2.dilate(mask, np.ones((pad, pad), np.uint8))
    if mask.mean() / 255 > 0.9:  # covers almost everything: not helpful
        return None
    return mask


def tree_mask(cap, lighter, dark_gray, settle, level=110):
    """Light every LED, diff against dark, and return a mask of the tree area
    (convex hull of the lit pixels, padded). Static room lights cancel out in the
    diff, so they fall outside the mask. Returns None if nothing usable lit up."""
    rgb = (level, level, level)
    lighter.all_on(rgb)
    time.sleep(settle)
    for _ in range(3):
        cap.read()
    frames = []
    for _ in range(5):
        lighter.all_on(rgb)  # keep realtime mode alive
        frames.append(cv2.cvtColor(grab(cap), cv2.COLOR_BGR2GRAY))
    lit = np.median(np.stack(frames), axis=0).astype(np.uint8)
    lighter.all_off()
    return mask_from_lit(lit, dark_gray)


def draw_mask(img, mask):
    if mask is not None:
        cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cs, -1, (255, 200, 0), 2)
    return img


def annotate(frame, x, y, ok, text):
    """Draw the detection circle and a progress line on a copy of `frame`."""
    disp = frame.copy()
    cv2.circle(disp, (x, y), 14, (0, 255, 0) if ok else (0, 0, 255), 2)
    cv2.putText(disp, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return disp


# --------------------------------------------------------------------------
# Structured-light (Gray code) scan
# --------------------------------------------------------------------------
GRAY_LEVEL = 150          # per-channel LED level for all-on / calibration / pattern frames


def gray_encode(i):
    return i ^ (i >> 1)


def gray_decode(g):
    """Gray code -> binary (works on ints and integer numpy arrays)."""
    n = np.array(g, dtype=np.int64, copy=True)
    sh = n >> 1
    while np.any(sh):
        n ^= sh
        sh = sh >> 1
    return n


def gray_bits(count):
    return max(1, int(np.ceil(np.log2(max(2, count)))))


def snap(cap, set_fn, settle, n=1, flush=5):
    """Apply an LED state (set_fn is re-sent before every grab to keep WLED realtime
    mode alive), wait, and return one BGR frame (median of n)."""
    set_fn()
    time.sleep(settle)
    frames = []
    for k in range(n):
        if k:
            set_fn()
        frames.append(grab(cap, flush=flush if k == 0 else 1))
    if n == 1:
        return frames[0]
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def find_blobs(lit_bgr, dark_bgr, mask=None, min_thr=6.0):
    """Candidate LED blobs in an all-on frame: local maxima of the blurred diff inside
    the mask above an adaptive threshold. Returns float array (n, 2) of x, y centers."""
    d = cv2.subtract(lit_bgr, dark_bgr).astype(np.float32).mean(axis=2)
    s = cv2.GaussianBlur(d, (0, 0), 1.2)
    inside = s if mask is None else s[mask > 0]
    if inside.size == 0:
        return np.zeros((0, 2), np.float32)
    med = float(np.median(inside))
    noise = 1.4826 * float(np.median(np.abs(inside - med)))
    top = float(np.percentile(inside, 99.7))
    thr = max(min_thr, med + 6 * noise, 0.12 * top)
    cand = (s >= cv2.dilate(s, np.ones((5, 5), np.uint8))) & (s >= thr)
    if mask is not None:
        cand &= mask > 0
    cand = cand.astype(np.uint8)
    n, _, _, cents = cv2.connectedComponentsWithStats(cand, connectivity=8)
    h, w = s.shape
    out = []
    for c in range(1, n):
        cx, cy = int(round(cents[c][0])), int(round(cents[c][1]))
        x0, x1, y0, y1 = max(0, cx - 3), min(w, cx + 4), max(0, cy - 3), min(h, cy + 4)
        win = s[y0:y1, x0:x1]
        wgt = np.clip(win - 0.5 * float(win.max()), 0, None)
        if wgt.sum() <= 0:
            out.append((cx, cy))
            continue
        ys, xs = np.mgrid[y0:y1, x0:x1]
        out.append(((wgt * xs).sum() / wgt.sum(), (wgt * ys).sum() / wgt.sum()))
    return np.array(out, np.float32).reshape(-1, 2)


def sample_rgb(frame_bgr, dark_bgr, xy):
    """Per-blob (n,3) RGB response (diff vs dark, lightly blurred) at the blob centers."""
    d = cv2.GaussianBlur(cv2.subtract(frame_bgr, dark_bgr).astype(np.float32), (0, 0), 1.2)
    xi = np.clip(np.round(xy[:, 0]).astype(int), 0, d.shape[1] - 1)
    yi = np.clip(np.round(xy[:, 1]).astype(int), 0, d.shape[0] - 1)
    return d[yi, xi][:, ::-1]


def estimate_mixing(cal, min_signal):
    """3x3 camera color mixing matrix (columns = response to pure R, G, B, each
    normalised to sum 1) from per-blob calibration samples cal[c] -> (n,3)."""
    cols = []
    for c in range(3):
        v = cal[c]
        good = v.sum(axis=1) >= 3 * min_signal
        if good.sum() < 5:
            return np.eye(3)
        cols.append(np.median(v[good] / v[good].sum(axis=1, keepdims=True), axis=0))
    m = np.stack(cols, axis=1)
    return m if abs(np.linalg.det(m)) > 1e-3 else np.eye(3)


def gray_scan(cap, lighter, nodes, settle, dark_bgr, dark_gray, mask, threshold,
              peak_scale=1.0, level=GRAY_LEVEL, min_conf=0.5, min_signal=8.0,
              sum_range=(0.65, 1.45), verify=True, stop=None, on_frame=None, on_node=None):
    """Decode LED indices by structured light.

    Frames: 1 all-on (blob finding + peak), 3 colour calibration, then per node
    ceil(B/3) pattern frames plus as many inverse frames (R,G,B carry 3 Gray-code bits
    each), plus 1 verification frame. Returns (found, aborted, info) where
    found = {node_index: {led_index: (x, y, peak, conf)}}.
    on_frame(frame_bgr, text, blobs_xy, node_name, conf) is called after every frame;
    on_node(ni, found_for_node, frame_bgr) after each node is decoded.
    """
    found = {ni: {} for ni in range(len(nodes))}
    info = {"frames": 0, "blobs": 0}

    def stopped():
        return stop is not None and stop.is_set()

    def note(frame, text, xy=None, name="", conf=None):
        info["frames"] += 1
        if on_frame:
            on_frame(frame, text, xy, name, conf)

    white = (level, level, level)
    lit = snap(cap, lambda: lighter.all_on(white), settle, n=3)
    note(lit, "all on: finding LEDs")
    xy = find_blobs(lit, dark_bgr, mask)
    nb = len(xy)
    info["blobs"] = nb
    print(f"Gray scan: {nb} candidate LED blobs in the all-on frame")
    if nb == 0:
        return found, False, info
    note(lit, f"{nb} blobs", xy)
    lit_rgb = sample_rgb(lit, dark_bgr, xy)

    # --- colour calibration: all LEDs pure R, then G, then B -------------------
    cal = []
    for c, nm in enumerate("RGB"):
        if stopped():
            return found, True, info
        col = tuple(level if k == c else 0 for k in range(3))
        f = snap(cap, lambda col=col: lighter.all_on(col), settle)
        note(f, f"calibration {nm}", xy)
        cal.append(sample_rgb(f, dark_bgr, xy))
    mix = estimate_mixing(cal, min_signal)
    minv = np.linalg.inv(mix)

    def unmix(v):
        return np.clip(v @ minv.T, 0, None)

    # own-channel response of every blob to each pure colour (the "fully lit" level)
    sig = np.stack([unmix(cal[c])[:, c] for c in range(3)], axis=1)  # (nb, 3)

    # peak value like detect_peak(): blurred gray diff at the blob centre (3x3 max)
    g = cv2.GaussianBlur(cv2.subtract(cv2.cvtColor(lit, cv2.COLOR_BGR2GRAY), dark_gray), BLUR, 0)
    xi = np.clip(np.round(xy[:, 0]).astype(int), 0, g.shape[1] - 1)
    yi = np.clip(np.round(xy[:, 1]).astype(int), 0, g.shape[0] - 1)
    gm = cv2.dilate(g, np.ones((3, 3), np.uint8))
    peaks = gm[yi, xi].astype(np.float32) * peak_scale

    for ni, node in enumerate(nodes):
        if stopped():
            return found, True, info
        N = node["count"]
        B = gray_bits(N)
        T = -(-B // 3)
        idx_all = np.arange(N)
        gcode = idx_all ^ (idx_all >> 1)
        AP = np.zeros((nb, B), np.float32)   # lit amount in pattern frame (1 = fully lit)
        AQ = np.zeros((nb, B), np.float32)   # ... in inverse frame
        for t in range(T):
            for inv in (False, True):
                if stopped():
                    return found, True, info
                leds = {}
                for i in range(N):
                    col = [0, 0, 0]
                    for c in range(3):
                        b = 3 * t + c
                        if b < B and (((gcode[i] >> b) & 1) == 1) != inv:
                            col[c] = level
                    if any(col):
                        leds[i] = tuple(col)
                f = snap(cap, lambda leds=leds, ni=ni: lighter.light_many(ni, leds), settle)
                note(f, f"{node['name']}: bits {3 * t}-{min(B, 3 * t + 3) - 1} "
                        f"{'inverse' if inv else 'pattern'}", xy, node["name"])
                u = unmix(sample_rgb(f, dark_bgr, xy))
                for c in range(3):
                    b = 3 * t + c
                    if b < B:
                        (AQ if inv else AP)[:, b] = u[:, c] / np.maximum(sig[:, c], 1e-3)
        # --- decode -------------------------------------------------------------
        bits = AP > AQ
        conf_bits = np.abs(AP - AQ) / (AP + AQ + 1e-6)
        sums = AP + AQ
        sig_b = sig[:, [b % 3 for b in range(B)]]
        ok = (sig_b >= min_signal).all(axis=1) & (conf_bits >= min_conf).all(axis=1)
        ok &= ((sums >= sum_range[0]) & (sums <= sum_range[1])).all(axis=1)
        conf = conf_bits.min(axis=1)
        gval = (bits.astype(np.int64) << np.arange(B)).sum(axis=1)
        idx = gray_decode(gval)
        ok &= idx < N
        cands = {}
        for bi in np.nonzero(ok)[0]:      # duplicates: keep the most confident blob
            i = int(idx[bi])
            if i not in cands or conf[bi] > conf[cands[i]]:
                cands[i] = int(bi)

        # --- verification frame: light a pseudo-random half of the decoded LEDs ---
        if verify and cands and not stopped():
            rng = np.random.default_rng(1234 + ni)
            pick = {i for i in cands if rng.random() < 0.5}
            f = snap(cap, lambda: lighter.light_many(ni, {i: white for i in pick}), settle)
            note(f, f"{node['name']}: verify", xy, node["name"])
            vs = sample_rgb(f, dark_bgr, xy).sum(axis=1)
            ref = np.maximum(lit_rgb.sum(axis=1), 1e-3)
            for i, bi in list(cands.items()):
                r = vs[bi] / ref[bi]
                if (i in pick and r < 0.35) or (i not in pick and r > 0.65):
                    del cands[i]
        res = {}
        for i, bi in cands.items():
            res[i] = (float(xy[bi, 0]), float(xy[bi, 1]), float(peaks[bi]), float(conf[bi]))
        found[ni] = res
        if on_node:
            on_node(ni, res, lit)
    return found, False, info


def capture_view(cap, lighter, nodes, color, settle, threshold, view, out_dir,
                 progress=None, stop=None, save_on_abort=True, use_mask=True, parallel=1,
                 mode=None):
    """Find every LED in the camera image and write captures/<view>.csv (+ pngs).

    mode: "sequential" (one LED at a time), "parallel" (three at a time in R/G/B) or
    "gray" (structured light: Gray-code patterns, ~20-30 frames per view, then the
    parallel method for any LED that could not be decoded). Default: "parallel" if
    parallel > 1 else "sequential".

    progress(info: dict) is called after the dark reference (done=0) and after each
    LED / frame. Keys: phase ("dark"|"led"), done, total, detected, node, index, count,
    x, y, peak, ok, frame (annotated BGR image), started (perf_counter at start).
    `stop` is a threading.Event; set it to abort. Returns (aborted, rows).
    """
    if mode is None:
        mode = "parallel" if parallel and parallel > 1 else "sequential"
    if mode not in ("sequential", "parallel", "gray"):
        raise ValueError(f"unknown scan mode {mode!r}")
    out_dir.mkdir(parents=True, exist_ok=True)
    total = sum(n["count"] for n in nodes)
    t_start = time.perf_counter()

    def report(**kw):
        if progress:
            progress(dict(total=total, started=t_start, **kw))

    dark_bgr, dark_gray = capture_dark(cap, lighter, settle)
    first_dark = dark_bgr.copy()
    height, width = dark_gray.shape
    lit_bgr = None
    if mode == "gray":
        # the gray scan needs an all-on frame anyway: build the tree mask from it
        # (one extra frame less than a separate tree_mask() pass)
        lit_bgr = snap(cap, lambda: lighter.all_on((GRAY_LEVEL,) * 3), settle, n=3)
        mask = mask_from_lit(cv2.cvtColor(lit_bgr, cv2.COLOR_BGR2GRAY), dark_gray) if use_mask else None
        lighter.all_off()
    else:
        mask = tree_mask(cap, lighter, dark_gray, settle) if use_mask else None
    if mask is not None:
        cv2.imwrite(str(out_dir / f"{view}_mask.png"), mask)
        print(f"Tree mask: {mask.mean() / 255:.0%} of the frame (detections outside are ignored)")
    elif use_mask:
        print("Tree mask: could not find the lit tree; searching the whole frame")
    rows = []  # (node, index, x, y, peak)
    done = detected = 0
    aborted = False
    report(phase="dark", done=0, detected=0, node="", index=0, count=0, x=0, y=0,
           peak=0.0, ok=False, frame=draw_mask(dark_bgr.copy(), mask))

    def parallel_pass(ni, node, idxs, search_mask, zero_misses=False):
        """Light `idxs` of node `ni` three at a time (R/G/B) and detect each.
        Returns True if aborted."""
        nonlocal done, detected, dark_bgr, dark_gray
        lighter.all_off()
        cnt = node["count"]
        m = len(idxs)
        k = -(-m // 3)  # three interleaved blocks
        for step in range(k):
            if stop is not None and stop.is_set():
                return True
            if step and step % 20 == 0:  # ambient drift: refresh dark ref
                dark_bgr, dark_gray = capture_dark(cap, lighter, settle)
            group = [(idxs[step + j * k], PAR_COLORS[j][0]) for j in range(3)
                     if step + j * k < m]
            lighter.light_many(ni, dict(group))
            time.sleep(settle)
            frame = grab(cap, flush=5)
            hits = detect_rgb(frame, dark_bgr, search_mask)
            disp = draw_mask(frame, mask)
            for (idx, rgb), (x, y, peak) in zip(group, hits):
                ok = peak >= threshold
                if zero_misses and not ok:
                    x, y, peak = 0, 0, 0.0
                rows.append((node["name"], idx, x, y, peak))
                done += 1
                detected += ok
                if ok:
                    cv2.circle(disp, (x, y), 14, rgb[::-1], 2)
            cv2.putText(disp, f"{node['name']} {done}/{total}  (3 at a time)", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            hx, hy, hp = hits[0]
            report(phase="led", done=done, detected=detected, node=node["name"],
                   index=group[0][0], count=cnt, x=hx, y=hy, peak=hp,
                   ok=hp >= threshold, frame=disp)
        return False

    try:
        if mode == "gray":
            def on_frame(frame, text, xy, name, conf):
                disp = draw_mask(frame.copy(), mask)
                if xy is not None:
                    for (bx, by) in xy:
                        cv2.circle(disp, (int(bx), int(by)), 5, (160, 160, 160), 1)
                cv2.putText(disp, f"gray: {text}  (resolved {done}/{total})", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                report(phase="led", done=done, detected=detected, node=name, index=0,
                       count=0, x=0, y=0, peak=0.0, ok=False, frame=disp)

            def on_node(ni, res, lit):
                nonlocal done, detected
                node = nodes[ni]
                disp = draw_mask(lit.copy(), mask)
                for i, (x, y, peak, conf) in sorted(res.items()):
                    rows.append((node["name"], i, int(round(x)), int(round(y)), peak))
                    done += 1
                    detected += peak >= threshold
                    c = (0, 255, 0) if conf >= 0.8 else (0, 255, 255)
                    cv2.circle(disp, (int(round(x)), int(round(y))), 5, c, 1)
                cv2.putText(disp, f"gray {node['name']}: decoded {len(res)}/{node['count']}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                report(phase="led", done=done, detected=detected, node=node["name"],
                       index=0, count=node["count"], x=0, y=0, peak=0.0, ok=True, frame=disp)
                print(f"  node {node['name']}: decoded {len(res)}/{node['count']} by gray code")

            found, aborted, ginfo = gray_scan(
                cap, lighter, nodes, settle, dark_bgr, dark_gray, mask, threshold,
                peak_scale=max(color) / GRAY_LEVEL if max(color) else 1.0,
                stop=stop, on_frame=on_frame, on_node=on_node)
            print(f"Gray scan used {ginfo['frames']} frames after the dark reference")
            if not aborted:
                # fallback: undecoded LEDs (hidden, merged, low confidence) one by one
                search = mask.copy() if mask is not None else np.full((height, width), 255, np.uint8)
                for res in found.values():
                    for (x, y, _, _) in res.values():
                        cv2.circle(search, (int(round(x)), int(round(y))), 2, 0, -1)
                for ni, node in enumerate(nodes):
                    missing = [i for i in range(node["count"]) if i not in found[ni]]
                    if missing:
                        print(f"  node {node['name']}: {len(missing)} LEDs left for the "
                              "3-at-a-time fallback")
                        if parallel_pass(ni, node, missing, search, zero_misses=True):
                            aborted = True
                            break
        elif mode == "parallel":
            for ni, node in enumerate(nodes):
                if parallel_pass(ni, node, list(range(node["count"])), mask):
                    aborted = True
                    break
        else:
          for ni, node in enumerate(nodes):
            lighter.all_off()
            for idx in range(node["count"]):
                if stop is not None and stop.is_set():
                    aborted = True
                    break
                if done and done % 50 == 0:  # ambient drift: refresh dark ref
                    dark_bgr, dark_gray = capture_dark(cap, lighter, settle)
                lighter.light(ni, idx, color)
                time.sleep(settle)
                frame = grab(cap, flush=5)
                x, y, peak = detect_peak(frame, dark_gray, mask)
                rows.append((node["name"], idx, x, y, peak))
                done += 1
                ok = peak >= threshold
                detected += ok
                disp = annotate(draw_mask(frame, mask), x, y, ok,
                                f"{node['name']} {idx + 1}/{node['count']}  "
                                f"total {done}/{total}  peak {peak:.0f}")
                report(phase="led", done=done, detected=detected, node=node["name"],
                       index=idx, count=node["count"], x=x, y=y, peak=peak, ok=ok,
                       frame=disp)
            if aborted:
                break
    except KeyboardInterrupt:
        aborted = True
    print(f"\n{'Aborted' if aborted else 'Done'}: {done}/{total} LEDs in "
          f"{time.perf_counter() - t_start:.0f} s")
    if aborted and not save_on_abort:
        print("Aborted: nothing saved.")
        return aborted, rows

    rows.sort(key=lambda r: ([n["name"] for n in nodes].index(r[0]), r[1]))
    # ---- save outputs (also on abort: partial save) ----
    csv_path = out_dir / f"{view}.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["node", "index", "x", "y", "peak", "width", "height"])
        for name, idx, x, y, peak in rows:
            w.writerow([name, idx, x, y, f"{peak:.1f}", width, height])
    cv2.imwrite(str(out_dir / f"{view}_dark.png"), first_dark)

    overlay = draw_mask(cv2.convertScaleAbs(first_dark, alpha=1.5, beta=15), mask)
    for _, _, x, y, peak in rows:
        if peak >= threshold:
            c = cv2.applyColorMap(np.uint8([[min(255, int(peak))]]), cv2.COLORMAP_JET)[0, 0]
            cv2.circle(overlay, (x, y), 4, tuple(int(v) for v in c), -1)
        else:
            cv2.circle(overlay, (x, y), 1, (120, 120, 120), -1)
    cv2.imwrite(str(out_dir / f"{view}_overlay.png"), overlay)

    # ---- summary ----
    print(f"Saved {csv_path}")
    for node in nodes:
        mine = [r for r in rows if r[0] == node["name"]]
        good = sum(1 for r in mine if r[4] >= threshold)
        print(f"  node {node['name']}: {good}/{len(mine)} detected (peak >= {threshold})")
    print(f"  total: {detected}/{len(rows)}")
    return aborted, rows


def run_capture(cap, lighter, nodes, color, settle, threshold, view, out_dir, mode=None):
    """CLI wrapper: capture_view with an OpenCV window; ESC aborts."""
    stop = threading.Event()

    def show(info):
        disp = info["frame"]
        w = disp.shape[1]
        if w > 960:
            disp = cv2.resize(disp, None, fx=960 / w, fy=960 / w)
        cv2.imshow("map_tree", disp)
        if cv2.waitKey(1) & 0xFF == 27:
            stop.set()

    print("ESC in the window aborts (partial result is saved).")
    aborted, _ = capture_view(cap, lighter, nodes, color, settle, threshold, view,
                              out_dir, progress=show, stop=stop, mode=mode)
    return aborted


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--view", choices=VALID_VIEWS)
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--json", action="store_true", help="use slow JSON API instead of UDP")
    ap.add_argument("--color", default="255,255,255", help="R,G,B of the lit LED")
    ap.add_argument("--threshold", type=float, default=40)
    ap.add_argument("--preview", action="store_true", help="aim camera; all LEDs dim")
    ap.add_argument("--mode", choices=("sequential", "parallel", "gray"),
                    help="scan mode (default: sequential; gray = fast structured light)")
    ap.add_argument("--out", default="captures", help="output folder")
    args = ap.parse_args()
    if not args.preview and not args.view:
        ap.error("--view is required (unless --preview)")

    with open(args.config) as f:
        cfg = json.load(f)
    nodes = cfg["nodes"]
    color = tuple(int(c) for c in args.color.split(","))
    settle = cfg.get("settle_ms", 120) / 1000.0

    # Check the controllers are reachable and report what they think they are.
    for n in nodes:
        try:
            count, rgbw = wled.led_summary(wled.get_info(n["ip"]))
        except Exception as e:
            sys.exit(f"Node {n['name']} ({n['ip']}) unreachable: {e}")
        need = max(int(m.get("start", 0)) + m["count"] for m in nodes if m["ip"] == n["ip"])
        note = "" if count == need else f"  <-- WARNING config says {need}"
        print(f"Node {n['name']} {n['ip']}: WLED reports {count} LEDs, rgbw={rgbw}{note}")

    print("\nTips: dim the room lights as much as you can, and lock exposure / "
          "white balance in DroidCam if possible (auto-exposure hurts detection).\n")

    try:
        cap = open_camera(cfg.get("camera_index", 0), rotate=cfg.get("rotate", 0))
    except RuntimeError as e:
        sys.exit(str(e))
    lighter = Lighter(nodes, cfg.get("udp_port", 21324), args.json)
    try:
        if args.preview:
            run_preview(cap, lighter)
        else:
            run_capture(cap, lighter, nodes, color, settle, args.threshold,
                        args.view, Path(args.out), mode=args.mode)
    finally:
        lighter.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
