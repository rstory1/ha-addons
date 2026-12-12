"""Offline decoder for RECORDED blink-scan videos (server side, no GPU, a few minutes per side).

Input, one recording folder:
    video.<mp4|mov|webm>     the hand-held scan (up to 4K, ~36 s a side)
    meta.json                {view, mode, width, height, portrait, rec_start_perf_ms, clock_offset_ms,
                              frames: [[mediaTime_s, perf_ms, presentedFrames]], gyro: [[perf_ms, a, b, g]],
                              schedule, lens, live_result}
    server_log.json          [[epoch_ms, group, slot_symbol_index, repeat, kind]]  (symbol send times)
Time model: server_epoch_ms = perf_ms + clock_offset_ms (+ the offset correction found here).

Pipeline (decode_recording):
  1  decode every frame once at low resolution (video decoded with cv2 / ffmpeg, rotation handled)
  2  stabilise: LK tracking of high-passed features (LED glows masked) -> similarity per frame against one
     reference frame, keyframe chain, robust fit, forward/backward (RTS) smoothing, optional gyro bridging of
     frames where tracking failed; frames with low confidence are flagged and get zero weight later
  3  time alignment: cross-correlate the brightness of the LED region with the symbol timeline of server_log
     (exposure-integrated), per slot too; reports the offset correction and its residual
  4  second pass over the video at "work" resolution (<= 1920 px long side; a 4K frame is area-averaged by 2):
     frames of each group slot are warped into the reference frame and buffered; the slot's activity map
     (temporal variance, gain-normalised) is searched at several scales for blobs
  5  matched filter: every candidate's stabilised series is correlated (detrended per repeat, edge-weighted)
     against EVERY raw code pattern of its group (2^(B+1), valid or not); a candidate is accepted only when the
     best pattern is a valid parity-consistent in-range code, clearly above the runner-up, repeats agree, the
     pilot is seen, no second code explains the residual, and a refined re-measurement gives the same ID
  6  duplicates are resolved with blinkmap's rules (same ID close: keep the better; far apart: drop both)
  7  optional cross-check against tree_coords.csv (fitted affine, RANSAC) flags suspects, never adds rows
Output: result_offline.json, overlay_offline.png; write_captures() writes captures/<view>.csv on request.
"""
import csv
import json
import math
import os
import queue
import shutil
import threading
import time
from pathlib import Path

import cv2
import numpy as np

import blinkmap

VIDEO_EXTS = (".mp4", ".mov", ".webm", ".m4v", ".mkv", ".avi")
WORK_LONG = 1920            # decode / activity / sampling resolution (long side, px)
REG_LONG = 960              # stabilisation resolution
REG_BYTES = 800e6           # memory cap of the low-res stack
SLOT_BYTES = 1.4e9          # memory cap of one slot's stabilised frame buffer

# decision thresholds (see _decide)
RHO_MIN = 0.55
MARGIN_MIN = 0.12          # best valid word vs the best other VALID word
MARGIN_ANY_MIN = 0.035     # ... vs any other raw pattern (one-bit neighbours are only ~0.13 away)
REPEAT_STRONG = 0.15
PILOT_RHO_MIN = 0.30
MIXED_RHO = 0.50
MIXED_FRAC = 0.20
MIN_CONF = 0.30

REASONS = ("border", "no_signal", "low_rho", "low_margin", "parity", "range", "repeat_conflict", "few_repeats",
           "no_pilot", "mixed", "unstable", "dup", "dup_conflict", "low_conf")


class Cancelled(Exception):
    pass


# ============================================================================== recording
def find_video(folder):
    folder = Path(folder)
    for ext in VIDEO_EXTS:
        p = folder / ("video" + ext)
        if p.is_file():
            return p
    for p in sorted(folder.glob("video.*")):
        if p.suffix.lower() in VIDEO_EXTS:
            return p
    return None


def load_recording(folder):
    folder = Path(folder)
    mp = folder / "meta.json"
    if not mp.is_file():
        raise FileNotFoundError(f"{mp} missing")
    meta = json.loads(mp.read_text())
    log = []
    lp = folder / "server_log.json"
    if lp.is_file():
        try:
            log = json.loads(lp.read_text())
        except ValueError:
            log = []
    video = find_video(folder)
    if video is None:
        raise FileNotFoundError(f"no video.<ext> in {folder}")
    return {"folder": folder, "video": video, "meta": meta, "log": log}


def _find_schedule(o, depth=0):
    if isinstance(o, dict):
        if "symbol_ms" in o and "repeats" in o and ("nodes" in o or "n" in o):
            return o
        if depth < 4:
            for v in o.values():
                r = _find_schedule(v, depth + 1)
                if r:
                    return r
    return None


# ============================================================================== video reading
class VideoSource:
    """Sequential frame reader with a prefetch thread; hides rotation (portrait recordings)."""

    def __init__(self, path, meta=None, prefetch=6):
        self.path = str(path)
        self.meta = meta or {}
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise IOError(f"cannot open video {path}")
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if not (1.0 <= self.fps <= 240.0):
            self.fps = 30.0
        self.count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.rot = None
        mw, mh = self.meta.get("width"), self.meta.get("height")
        want_portrait = bool(self.meta.get("portrait")) or (mw and mh and mw < mh)
        if mw and mh and (w, h) == (int(mh), int(mw)) and (w, h) != (int(mw), int(mh)):
            self.rot = self._rot_code()
        elif not (mw and mh) and want_portrait and w > h:
            self.rot = self._rot_code()
        self.width, self.height = (h, w) if self.rot in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE) else (w, h)
        self.prefetch = prefetch

    def _rot_code(self):
        try:
            o = int(round(self.cap.get(cv2.CAP_PROP_ORIENTATION_META))) % 360
        except Exception:
            o = 0
        return {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(o, cv2.ROTATE_90_CLOCKWISE)

    def frames(self):
        """yield (index, pts_seconds, bgr)."""
        q = queue.Queue(self.prefetch)
        stop = threading.Event()

        def worker():
            i = 0
            try:
                while not stop.is_set():
                    ok, f = self.cap.read()
                    if not ok:
                        break
                    pts = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                    if self.rot is not None:
                        f = cv2.rotate(f, self.rot)
                    while not stop.is_set():
                        try:
                            q.put((i, pts, f), timeout=0.2)
                            break
                        except queue.Full:
                            continue
                    i += 1
            finally:
                while not stop.is_set():
                    try:
                        q.put(None, timeout=0.2)
                        break
                    except queue.Full:
                        continue

        th = threading.Thread(target=worker, daemon=True)
        th.start()
        try:
            while True:
                it = q.get()
                if it is None:
                    break
                yield it
        finally:
            stop.set()
            while not q.empty():
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
            th.join(timeout=2.0)

    def close(self):
        try:
            self.cap.release()
        except Exception:
            pass


# ============================================================================== frame times
def frame_server_times(pts_s, meta, fps):
    """Server-epoch ms of every decoded frame (before the alignment correction).  Uses meta.frames
    [[mediaTime_s, perf_ms, presented]] when available (nearest media time; outliers of the callback jitter
    are replaced by the local median), else the container timestamps relative to rec_start_perf_ms."""
    pts = np.asarray(pts_s, float)
    off = float(meta.get("clock_offset_ms") or 0.0)
    rows = meta.get("frames") or []
    info = {"source": "container", "matched": 0, "outliers": 0}
    arr = None
    if len(rows) >= 2:
        try:
            arr = np.asarray([[float(r[0]), float(r[1])] for r in rows if r and r[0] is not None and r[1] is not None])
            arr = arr[np.argsort(arr[:, 0], kind="stable")]
        except (ValueError, TypeError, IndexError):
            arr = None
    if arr is None or len(arr) < 2:
        base = float(meta.get("rec_start_perf_ms") or 0.0)
        return base + pts * 1000.0 + off, info
    mt, pf = arr[:, 0], arr[:, 1]
    j = np.clip(np.searchsorted(mt, pts), 1, len(mt) - 1)
    jj = np.where(np.abs(mt[j - 1] - pts) <= np.abs(mt[j] - pts), j - 1, j)
    dt = np.abs(mt[jj] - pts)
    ok = dt <= 0.6 / fps
    perf = pf[jj]
    # residual of perf against media time, local median -> outlier replacement
    res = np.where(ok, perf - pts * 1000.0, np.nan)
    if ok.sum() >= 10:
        idx = np.nonzero(ok)[0]
        r_ok = res[idx]
        k = 5
        med = np.array([np.median(r_ok[max(0, i - k):i + k + 1]) for i in range(len(r_ok))])
        bad = np.abs(r_ok - med) > 30.0
        info["outliers"] = int(bad.sum())
        res[idx[bad]] = med[bad]
        # frames without a meta match: interpolate the residual
        fill = np.interp(np.arange(len(pts)), idx, res[idx])
        res = np.where(np.isfinite(res), res, fill)
        perf = pts * 1000.0 + res
    else:
        base = pf[0] - mt[0] * 1000.0
        perf = np.where(ok, perf, base + pts * 1000.0)
    info.update(source="meta.frames", matched=int(ok.sum()))
    return perf + off, info


# ============================================================================== schedule, slots, codes
def _group_size(sched, g):
    n, G = int(sched["n"]), int(sched.get("groups", 1))
    return len(range(g, n, G))


def build_slots(schedule, log):
    """Slot instances [{group, ts (S+1 symbol boundaries, server epoch ms), source, logged}] sorted by start.
    ts[w] is the SEND time of slot symbol w (server_log when available, else the schedule); ts[S] is the end."""
    sym = float(schedule["symbol_ms"])
    S = blinkmap.slot_symbols(schedule)
    G = int(schedule.get("groups", 1))
    per_g = {}
    off_events = []
    for e in log or []:
        try:
            ep = float(e[0])
            g = int(e[1])
            w = int(e[2]) if e[2] is not None else -1
        except (TypeError, ValueError, IndexError):
            continue
        kind = str(e[4]).lower() if len(e) > 4 and e[4] is not None else ""
        if w < 0 or w >= S or g < 0 or g >= G:
            if "off" in kind or "stop" in kind or "end" in kind:
                off_events.append(ep)
            continue
        per_g.setdefault(g, []).append((ep, w))
    slots = []
    for g in range(G):
        nominal0 = blinkmap.group_t0(schedule, g) - schedule["pilot_symbols"] * sym
        ents = sorted(per_g.get(g, []))
        insts, cur = [], []
        for ep, w in ents:
            if cur and (w <= cur[-1][1] or ep - cur[-1][0] > 6 * sym + 1000):
                insts.append(cur)
                cur = []
            cur.append((ep, w))
        if cur:
            insts.append(cur)
        if not insts:
            ts = nominal0 + np.arange(S + 1) * sym
            slots.append({"group": g, "ts": ts, "source": "schedule", "logged": 0})
            continue
        for ins in insts:
            ep = np.array([a for a, _ in ins])
            ww = np.array([b for _, b in ins])
            # nominal start of this instance: from the first logged symbol
            start = float(np.median(ep - ww * sym))
            ts = start + np.arange(S + 1) * sym
            ts[ww] = ep
            miss = np.ones(S + 1, bool)
            miss[ww] = False
            # missing symbols: interpolate between logged neighbours
            known = np.nonzero(~miss)[0]
            if miss.any() and len(known) >= 2:
                ts[miss] = np.interp(np.nonzero(miss)[0], known, ts[known])
            ts[S] = ts[S - 1] + sym if not (len(ww) and ww.max() == S) else ts[S]
            slots.append({"group": g, "ts": ts, "source": "server_log", "logged": int(len(ww))})
    slots.sort(key=lambda s: s["ts"][0])
    return slots, off_events


class CodeBank:
    """All raw patterns of one schedule: SYNC + Manchester(B data bits + parity bit), valid or not."""

    def __init__(self, schedule):
        self.B = int(schedule["bits"])
        self.P = int(schedule["symbols_per_repeat"])
        nb = self.B + 1
        self.npat = 1 << nb
        pat = np.arange(self.npat)
        bits = ((pat[:, None] >> (nb - 1 - np.arange(nb))[None, :]) & 1).astype(np.uint8)          # data MSB first, parity last
        rows = np.zeros((self.npat, self.P), np.float32)
        rows[:, :4] = blinkmap.SYNC
        rows[:, 4::2] = bits
        rows[:, 5::2] = 1 - bits
        self.rows = rows
        self.parity_ok = (bits.sum(1) % 2) == 0
        self.value = (pat >> 1)                                           # data bits as an integer
        self.G = int(schedule.get("groups", 1))
        self.n = int(schedule["n"])

    def valid(self, g):
        """bool (npat,): parity-consistent and value in range for group g."""
        ng = len(range(g, self.n, self.G))
        return self.parity_ok & (self.value >= 1) & (self.value <= ng)

    def gi(self, v, g):
        return (int(v) - 1) * self.G + g


def pilot_values(n):
    return (np.arange(n) % 2 == 0).astype(np.float32)


# ============================================================================== geometry helpers
def _sr(r):
    """idx coords of space A -> idx coords of space B whose size is r x A's (area-averaged)."""
    return np.array([[r, 0, (r - 1) / 2.0], [0, r, (r - 1) / 2.0], [0, 0, 1.0]])


def _apply(F, pts):
    return pts @ F[:2, :2].T + F[:2, 2]


def fit_similarity(p, q):
    """LS similarity q ~ [[a,-b],[b,a]] p + t.  -> 3x3."""
    pc, qc = p.mean(0), q.mean(0)
    pp, qq = p - pc, q - qc
    den = float((pp ** 2).sum())
    if den < 1e-9:
        return None
    a = float((pp * qq).sum()) / den
    b = float((pp[:, 0] * qq[:, 1] - pp[:, 1] * qq[:, 0]).sum()) / den
    A = np.array([[a, -b], [b, a]])
    F = np.eye(3)
    F[:2, :2] = A
    F[:2, 2] = qc - A @ pc
    return F


def robust_similarity(p, q, thr=1.5):
    """-> (F 3x3 | None, inlier mask, rms of inliers)."""
    n = len(p)
    if n < 6:
        return None, np.zeros(n, bool), 99.0
    p32, q32 = p.astype(np.float32), q.astype(np.float32)
    M, inl = cv2.estimateAffinePartial2D(p32, q32, method=cv2.RANSAC, ransacReprojThreshold=thr, maxIters=400,
                                         confidence=0.995, refineIters=0)
    if M is None or inl is None or inl.sum() < 6:
        return None, np.zeros(n, bool), 99.0
    keep = inl.ravel().astype(bool)
    F = fit_similarity(p[keep], q[keep])
    for _ in range(3):
        if F is None:
            return None, np.zeros(n, bool), 99.0
        r = np.linalg.norm(_apply(F, p) - q, axis=1)
        s = max(0.15, 1.4826 * float(np.median(r[keep])))
        keep2 = r < max(0.45, 3.0 * s)
        if keep2.sum() < 6:
            break
        F2 = fit_similarity(p[keep2], q[keep2])
        if F2 is None:
            break
        F, keep = F2, keep2
    r = np.linalg.norm(_apply(F, p) - q, axis=1)
    return F, keep, float(np.sqrt(np.mean(r[keep] ** 2)))


def _params(F, c):
    A = F[:2, :2]
    s = math.sqrt(max(1e-12, abs(np.linalg.det(A))))
    th = math.atan2(A[1, 0], A[0, 0])
    t = F[:2, 2] + A @ c - c
    return np.array([t[0], t[1], s, th])


def _from_params(p, c):
    s, th = p[2], p[3]
    A = s * np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    F = np.eye(3)
    F[:2, :2] = A
    F[:2, 2] = c + p[:2] - A @ c
    return F


# ============================================================================== stabilisation
def _hp8(gray_u8, sigma=5.0):
    f = gray_u8.astype(np.float32)
    hp = f - cv2.GaussianBlur(f, (0, 0), sigma)
    sub = hp[::3, ::3]
    s = max(1.0, 1.4826 * float(np.median(np.abs(sub - np.median(sub)))))
    return np.clip(hp * (20.0 / s) + 128.0, 0, 255).astype(np.uint8)


def _lk(prev, nxt, p0, guess, win, levels):
    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, nxt, p0, guess.copy(), winSize=(win, win), maxLevel=levels,
                                         criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 0.01),
                                         flags=cv2.OPTFLOW_USE_INITIAL_FLOW, minEigThreshold=1e-3)
    return p1, st.ravel().astype(bool) if st is not None else np.zeros(len(p0), bool)


class _Key:
    def __init__(self, img, pts, A):
        self.img, self.pts, self.A, self.n0 = img, pts, A, len(pts)


def _detect_points(hp, allow, prefer, maxn=400):
    """Features of a high-passed image, preferring `prefer` (tree region); `allow` excludes LED glows."""
    m = allow if prefer is None else (allow & prefer)
    pts = cv2.goodFeaturesToTrack(hp, maxCorners=maxn, qualityLevel=0.006, minDistance=7, blockSize=5,
                                  mask=(m * 255).astype(np.uint8)) if m.any() else None
    pts = np.zeros((0, 1, 2), np.float32) if pts is None else pts
    if prefer is not None and len(pts) < 150:
        rest = allow & ~prefer
        more = cv2.goodFeaturesToTrack(hp, maxCorners=200, qualityLevel=0.006, minDistance=7, blockSize=5,
                                       mask=(rest * 255).astype(np.uint8)) if rest.any() else None
        if more is not None:
            pts = np.concatenate([pts, more], 0)
    return pts.astype(np.float32)


def _track(key, hp, seed):
    """Track the key's points into hp.  seed: 3x3 key -> frame guess.  -> (F key->frame, n_inl, rms, mask) or None."""
    p0 = key.pts.reshape(-1, 2)
    g = _apply(seed, p0).astype(np.float32).reshape(-1, 1, 2)
    p1, st = _lk(key.img, hp, key.pts, g, 21, 3)
    h, w = hp.shape
    q = p1.reshape(-1, 2)
    ok = st & (q[:, 0] > 2) & (q[:, 0] < w - 3) & (q[:, 1] > 2) & (q[:, 1] < h - 3)
    if ok.sum() < 10:
        return None
    F, inl, rms = robust_similarity(p0[ok], q[ok], 2.0)
    if F is None:
        return None
    # refine around the model with a smaller window
    g2 = _apply(F, p0).astype(np.float32).reshape(-1, 1, 2)
    p1b, st = _lk(key.img, hp, key.pts, g2, 15, 1)
    qb = p1b.reshape(-1, 2)
    ok2 = st & (np.linalg.norm(qb - g2.reshape(-1, 2), axis=1) < 3.0) & (qb[:, 0] > 2) & (qb[:, 0] < w - 3) & \
        (qb[:, 1] > 2) & (qb[:, 1] < h - 3)
    if ok2.sum() >= 10:
        F2, inl2, rms2 = robust_similarity(p0[ok2], qb[ok2], 0.9)
        if F2 is not None and inl2.sum() >= 0.5 * inl.sum():
            idx = np.nonzero(ok2)[0][inl2]
            mask = np.zeros(len(p0), bool)
            mask[idx] = True
            return F2, int(inl2.sum()), rms2, mask
    idx = np.nonzero(ok)[0][inl]
    mask = np.zeros(len(p0), bool)
    mask[idx] = True
    return F, int(inl.sum()), rms, mask


def _phase_seed(key_img, hp):
    try:
        (dx, dy), resp = cv2.phaseCorrelate(key_img.astype(np.float32), hp.astype(np.float32))
        return dx, dy, resp
    except cv2.error:
        return 0.0, 0.0, 0.0


def stabilize_pass(stack, allow, prefer, stop=None, progress=None, F_hint=None):
    """Track every frame of the low-res stack.  allow/prefer: bool masks (reg res) for feature selection.
    -> dict(F (nf,3,3) frame -> frame-0 coords, ok (nf,), inl (nf,), rms (nf,))"""
    nf, h, w = stack.shape
    F = np.tile(np.eye(3), (nf, 1, 1))
    okf = np.zeros(nf, bool)
    inl = np.zeros(nf, int)
    rms = np.full(nf, 99.0)
    key = None
    last_B = np.eye(3)
    fails = 0
    for t in range(nf):
        if stop is not None and stop():
            raise Cancelled()
        hp = _hp8(stack[t])
        if key is None:
            pts = _detect_points(hp, allow, prefer)
            if len(pts) >= 60:
                A = F[t - 1].copy() if t > 0 else np.eye(3)
                key = _Key(hp, pts, A)
                F[t] = A
                last_B = np.eye(3)
                okf[t] = True
                inl[t], rms[t] = len(pts), 0.0
            else:
                F[t] = F[t - 1] if t > 0 else np.eye(3)
            continue
        res = _track(key, hp, last_B)
        if res is None:                                   # fall back: phase correlation seed
            dx, dy, resp = _phase_seed(key.img, hp)
            seed = np.eye(3)
            seed[:2, 2] = (dx, dy)
            res = _track(key, hp, seed)
        if res is None or res[1] < 15:
            fails += 1
            F[t] = F[t - 1]
            if fails > 90 and t > 0:                        # lost for 3 s: start a new chain at this frame
                pts = _detect_points(hp, allow, prefer)
                if len(pts) >= 60:
                    key = _Key(hp, pts, F[t].copy())
                    last_B = np.eye(3)
                    fails = 0
            continue
        fails = 0
        B, n_in, r, mask = res
        last_B = B
        F[t] = key.A @ np.linalg.inv(B)                    # frame t -> frame-0 coords
        okf[t] = True
        inl[t], rms[t] = n_in, r
        if n_in < 0.4 * key.n0 or n_in < 50:               # key is wearing out: re-key on this frame (continuity)
            pts = _detect_points(hp, allow, prefer)
            if len(pts) >= 100:
                key = _Key(hp, pts, F[t].copy())
                last_B = np.eye(3)
        if progress and t % 40 == 0:
            progress(t / nf)
    return {"F": F, "ok": okf, "inl": inl, "rms": rms}


def _rts_smooth(z, R, valid, q):
    """Constant-velocity RTS smoother of one channel.  z (n,), R meas variance, valid mask, q accel std."""
    n = len(z)
    xs = np.zeros((n, 2))
    Ps = np.zeros((n, 2, 2))
    xp = np.zeros((n, 2))
    Pp = np.zeros((n, 2, 2))
    Fm = np.array([[1.0, 1.0], [0.0, 1.0]])
    Q = q * q * np.array([[0.25, 0.5], [0.5, 1.0]])
    first = int(np.argmax(valid)) if valid.any() else 0
    x = np.array([z[first], 0.0])
    P = np.diag([1e3, 1e3])
    for i in range(n):
        x = Fm @ x
        P = Fm @ P @ Fm.T + Q
        xp[i], Pp[i] = x, P
        if valid[i]:
            S = P[0, 0] + R[i]
            K = P[:, 0] / S
            x = x + K * (z[i] - x[0])
            P = P - np.outer(K, P[0])
        xs[i], Ps[i] = x, P
    out = xs.copy()
    for i in range(n - 2, -1, -1):
        C = Ps[i] @ Fm.T @ np.linalg.inv(Pp[i + 1] + 1e-12 * np.eye(2))
        out[i] = xs[i] + C @ (out[i + 1] - xp[i + 1])
    return out[:, 0]


class GyroPrior:
    """Self-calibrating gyro model: the stabiliser's own good frames are regressed on the device angles
    (alpha, beta, gamma); used only to shape the bridge over frames where tracking failed (R^2 gated)."""

    def __init__(self, gyro, perf_ms):
        self.ok = False
        self.r2 = [0.0, 0.0, 0.0]
        try:
            g = np.asarray(gyro, float)
            if g.ndim != 2 or g.shape[0] < 20 or g.shape[1] < 4:
                return
            g = g[np.argsort(g[:, 0])]
            ang = np.column_stack([np.unwrap(np.radians(g[:, k]), period=2 * np.pi) for k in (1, 2, 3)])
            self.ang = np.column_stack([np.interp(perf_ms, g[:, 0], ang[:, k]) for k in range(3)])
            self.ok = True
        except (ValueError, TypeError):
            self.ok = False

    def bridge(self, P, good):
        """P (nf,4) params (tx,ty,s,th) with NaN where bad; returns P with bad runs filled using the gyro shape."""
        if not self.ok or good.sum() < 40:
            return P, False
        X = np.column_stack([self.ang, np.ones(len(P))])
        coef, pred = [], np.zeros((len(P), 4))
        for k in (0, 1, 3):
            c, *_ = np.linalg.lstsq(X[good], P[good, k], rcond=None)
            res = P[good, k] - X[good] @ c
            tot = float(np.var(P[good, k])) + 1e-12
            self.r2[min(k, 2)] = 1.0 - float(np.var(res)) / tot
            coef.append(c)
            pred[:, k] = X @ c
        if self.r2[0] < 0.7 or self.r2[1] < 0.7:
            return P, False
        out = P.copy()
        idx = np.arange(len(P))
        for k, c in zip((0, 1, 3), coef):
            lin = np.interp(idx, idx[good], P[good, k])
            lin_g = np.interp(idx, idx[good], pred[good, k])
            fill = lin + (pred[:, k] - lin_g)
            out[~good, k] = fill[~good]
        return out, True


def stabilize(stack, led_mask_fn, perf_ms, gyro=None, stop=None, progress=None):
    """Two iterations: a quick one at half resolution (robust to LED glows) only to learn where the LEDs are, then
    the real one at full registration resolution with the LED mask and the tree region preferred."""
    nf, h, w = stack.shape
    small = np.empty((nf, (h + 1) // 2, (w + 1) // 2), np.uint8)
    for t in range(nf):
        small[t] = cv2.pyrDown(stack[t], dstsize=(small.shape[2], small.shape[1]))
    r1 = stabilize_pass(small, np.ones(small.shape[1:], bool), None, stop, (lambda f: progress(0.25 * f)) if progress else None)
    S2 = _sr(2.0)
    r1["F"] = np.array([S2 @ f @ np.linalg.inv(S2) for f in r1["F"]])
    mask = led_mask_fn(r1)
    r2 = stabilize_pass(stack, mask["allow"], mask["prefer"], stop, (lambda f: progress(0.25 + 0.75 * f)) if progress else None)
    if r2["ok"].sum() < 0.5 * r1["ok"].sum():
        r2 = r1
    return r2, mask


def finalize_stabilization(raw, perf_ms, size_reg, gyro=None):
    """Confidence, interpolation, gyro bridge, RTS smoothing, reference choice.
    -> dict(F_reg (nf,3,3) frame -> ref (reg idx coords), conf (nf), ref, stats)"""
    F, okf, inl, rms = raw["F"], raw["ok"], raw["inl"], raw["rms"]
    nf = len(F)
    h, w = size_reg
    c = np.array([(w - 1) / 2.0, (h - 1) / 2.0])
    D = math.hypot(w, h) / 2.0
    good = okf & (inl >= 20) & (rms <= 0.6)
    conf = np.where(good, np.clip(1.15 - rms / 0.6, 0.0, 1.0) * np.clip(inl / 60.0, 0.3, 1.0), 0.0)
    P = np.array([_params(F[i], c) for i in range(nf)])
    P[~good] = np.nan
    stats = {"frames": nf, "good": int(good.sum()), "low_conf": int((~good).sum()),
             "rms_reg_px_median": float(np.median(rms[good])) if good.any() else None,
             "rms_reg_px_p95": float(np.percentile(rms[good], 95)) if good.any() else None,
             "inliers_median": float(np.median(inl[good])) if good.any() else None,
             "gyro": False, "failed": False}
    if good.sum() < max(10, 0.2 * nf):
        stats["failed"] = True
        Fi = np.tile(np.eye(3), (nf, 1, 1))
        return {"F": Fi, "conf": np.full(nf, 0.5), "ref": nf // 2, "stats": stats, "good": good}
    idx = np.arange(nf)
    if gyro is not None and gyro.ok:
        P, used = gyro.bridge(P, good)
        stats["gyro"] = bool(used)
        stats["gyro_r2"] = [round(v, 3) for v in gyro.r2]
    for k in range(4):
        v = np.isfinite(P[:, k])
        P[:, k] = np.interp(idx, idx[v], P[v, k])
    # smoothing in px-equivalent units
    Z = np.column_stack([P[:, 0], P[:, 1], (P[:, 2] - 1.0) * D, P[:, 3] * D])
    Rv = np.maximum(0.05, np.where(good, rms, 1.5)) ** 2
    Zs = np.column_stack([_rts_smooth(Z[:, k], Rv, good, 4.0) for k in range(4)])
    Ps = np.column_stack([Zs[:, 0], Zs[:, 1], 1.0 + Zs[:, 2] / D, Zs[:, 3] / D])
    Fs = np.array([_from_params(Ps[i], c) for i in range(nf)])
    # reference frame: the one whose translation is closest to the median pose
    cen = np.array([_apply(Fs[i], c[None])[0] for i in range(nf)])
    med = np.median(cen[good], axis=0)
    vel = np.linalg.norm(np.gradient(cen, axis=0), axis=1)                  # px / frame: a blurred, jerking frame is no reference
    calm = good & (vel <= max(0.5, 1.2 * float(np.median(vel[good]))))
    if calm.sum() < 5:
        calm = good
    ref = int(np.argmin(np.where(calm, np.linalg.norm(cen - med, axis=1), 1e9)))
    Fr = np.linalg.inv(Fs[ref])
    F2 = np.array([Fr @ Fs[i] for i in range(nf)])
    stats["motion_px_reg"] = float(np.ptp(cen[good], axis=0).max())
    return {"F": F2, "conf": conf, "ref": ref, "stats": stats, "good": good}


# ============================================================================== pass 1
def read_lowres(src, nf_hint, reg_long, progress=None, stop=None):
    """Decode all frames to a low-res gray stack.  -> stack, pts_s, mean_all, reg_size (w,h)."""
    W, H = src.width, src.height
    cnt = max(nf_hint, 1)
    area = REG_BYTES / cnt
    long_ok = math.sqrt(area * max(W, H) / max(1, min(W, H)))
    long = min(reg_long, max(320, long_ok), max(W, H))
    r = long / max(W, H)
    rw, rh = max(32, int(round(W * r))), max(32, int(round(H * r)))
    stack = np.empty((cnt + 16, rh, rw), np.uint8)
    pts, means = [], []
    n = 0
    for i, p, f in src.frames():
        if stop is not None and stop():
            raise Cancelled()
        if n >= len(stack):
            stack = np.concatenate([stack, np.empty((len(stack) // 2 + 16, rh, rw), np.uint8)], 0)
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        stack[n] = cv2.resize(g, (rw, rh), interpolation=cv2.INTER_AREA) if (rw, rh) != (W, H) else g
        means.append(float(stack[n].mean()))
        pts.append(p)
        n += 1
        if progress and n % 30 == 0:
            progress(min(1.0, n / cnt))
    return stack[:n], np.array(pts), np.array(means), (rw, rh)


def led_mask_from(stack, stab_raw, size, dilate_px):
    """Temporal std image of the (roughly) stabilised stack -> LED glow mask, allowed / preferred regions."""
    nf, h, w = stack.shape
    mean = stack.reshape(nf, -1).mean(1)
    gnorm = mean / max(1e-6, np.median(mean))
    S1 = np.zeros((h, w), np.float32)
    S2 = np.zeros((h, w), np.float32)
    N = 0
    for t in range(nf):
        if not stab_raw["ok"][t]:
            continue
        Minv = np.linalg.inv(stab_raw["F"][t])[:2]
        im = cv2.warpAffine(stack[t], Minv, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_REPLICATE).astype(np.float32) / gnorm[t]
        S1 += im
        S2 += im * im
        N += 1
    if N < 10:
        return {"allow": np.ones((h, w), bool), "prefer": None, "led": np.zeros((h, w), bool)}
    m = S1 / N
    sd = np.sqrt(np.maximum(S2 / N - m * m, 0))
    med = float(np.median(sd))
    thr = max(3.5, 4.0 * med)
    led = sd > thr
    led = cv2.morphologyEx(led.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)).astype(bool)
    k = int(max(3, dilate_px))
    led_d = cv2.dilate(led.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))).astype(bool)
    prefer = None
    ys, xs = np.nonzero(led)
    if len(xs) > 200:
        hull = cv2.convexHull(np.column_stack([xs, ys]).astype(np.int32))
        pm = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(pm, hull, 1)
        grow = int(0.08 * max(w, h))
        pm = cv2.dilate(pm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
        prefer = pm.astype(bool)
    return {"allow": ~led_d, "prefer": prefer, "led": led, "led_dilated": led_d}


def brightness_series(stack, F_reg, mask_info):
    """-> B_led (mean of the LED region, stabilised), gain (mean of the non-LED region / median)."""
    nf, h, w = stack.shape
    led = mask_info.get("led_dilated")
    if led is None or led.sum() < 20:
        m = stack.reshape(nf, -1).mean(1)
        return m, m / max(1e-6, np.median(m))
    other = ~led
    # region sums by warping the masks into every frame instead of every frame into the reference
    B = np.zeros(nf)
    gn = np.zeros(nf)
    ledu = led.astype(np.uint8)
    othu = other.astype(np.uint8)
    nl, no = max(1, int(ledu.sum())), max(1, int(othu.sum()))
    for t in range(nf):
        M = F_reg[t][:2]                                   # ref -> frame
        ml = cv2.warpAffine(ledu, M, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=0)
        mo = cv2.warpAffine(othu, M, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=0)
        f = stack[t]
        B[t] = float(f[ml > 0].mean()) if ml.any() else 0.0
        gn[t] = float(f[mo > 0].mean()) if mo.any() else float(f.mean())
    gain = gn / max(1e-6, np.median(gn))
    return B, gain


# ============================================================================== time alignment
def _on_fraction(schedule, g, book_cache):
    """Fraction of group g's LEDs that are ON in each slot symbol (pilot / code)."""
    key = g
    if key in book_cache:
        return book_cache[key]
    S = blinkmap.slot_symbols(schedule)
    pil = int(schedule["pilot_symbols"])
    P = int(schedule["symbols_per_repeat"])
    cnt = _group_size(schedule, g)
    book = blinkmap.make_codebook(schedule["group_size"])[:cnt]
    fr = np.zeros(S)
    for w in range(S):
        fr[w] = (1.0 if w % 2 == 0 else 0.0) if w < pil else float(book[:, (w - pil) % P].mean())
    book_cache[key] = fr
    return fr


def _timeline(schedule, slots):
    """1 ms grid model of the summed ON fraction over all slots.  -> (t_min, array)"""
    cache = {}
    t_min = min(s["ts"][0] for s in slots) - 2000.0
    t_max = max(s["ts"][-1] for s in slots) + 2000.0
    n = int(t_max - t_min) + 2
    M = np.zeros(n)
    for s in slots:
        fr = _on_fraction(schedule, s["group"], cache)
        ts = s["ts"]
        for w in range(len(ts) - 1):
            a = int(round(ts[w] - t_min))
            b = int(round(ts[w + 1] - t_min))
            M[a:b] += fr[w]
    return t_min, M


def _hp_filter(x, size=31):
    from scipy.ndimage import uniform_filter1d
    return x - uniform_filter1d(x, size=size, axis=-1, mode="nearest")


def align_time(s_ms, B, schedule, slots, search_ms=900.0, step=2.0, exposures=(10.0, 16.7, 25.0, 33.0)):
    """Offset correction delta (ms) such that the LED state seen in the frame stamped s_ms is the state of the
    send timeline at s_ms + delta.  -> dict(delta_ms, exposure_ms, corr, peak_ratio, per_slot, residual_ms, ok)"""
    out = {"delta_ms": 0.0, "delta_norm_ms": 0.0, "exposure_ms": 16.7, "corr": 0.0, "peak_ratio": 0.0, "ok": False,
           "per_slot": [], "residual_ms": None}
    if not slots or len(s_ms) < 30:
        return out
    t_min, M = _timeline(schedule, slots)
    cs = np.concatenate([[0.0], np.cumsum(M)])
    lo = min(s["ts"][0] for s in slots) - 1500.0
    hi = max(s["ts"][-1] for s in slots) + 1500.0
    act0 = (s_ms >= lo - search_ms) & (s_ms <= hi + search_ms)
    if act0.sum() < 30:
        return out
    Bh = _hp_filter(np.asarray(B, float))

    def model_at(tau, E):
        e = int(round(E))
        a = np.clip(np.round(tau - e - t_min).astype(int), 0, len(M))
        b = np.clip(np.round(tau - t_min).astype(int), 0, len(M))
        return (cs[b] - cs[a]) / max(1, e)

    deltas = np.arange(-search_ms, search_ms + 1e-6, step)

    def curve(idx, E, deltas_):
        y = Bh[idx]
        y = y - y.mean()
        ny = float(np.linalg.norm(y)) + 1e-9
        cor = np.zeros(len(deltas_))
        for k, d in enumerate(deltas_):
            m = model_at(s_ms + d, E)
            mh = _hp_filter(m)[idx]
            mh = mh - mh.mean()
            nm = float(np.linalg.norm(mh)) + 1e-9
            cor[k] = float(y @ mh) / (ny * nm)
        return cor

    # active frames = those inside the playback (+-1.5 s of the nominal timeline, shifted by the search)
    idx_all = np.nonzero(act0)[0]
    best = None
    for E in exposures:
        cor = curve(idx_all, E, deltas)
        k = int(np.argmax(cor))
        if best is None or cor[k] > best[0]:
            best = (float(cor[k]), k, E, cor)
    cmax, k, E, cor = best
    # parabolic refinement
    d0 = deltas[k]
    if 0 < k < len(deltas) - 1:
        y0, y1, y2 = cor[k - 1], cor[k], cor[k + 1]
        den = y0 - 2 * y1 + y2
        if den < -1e-12:
            d0 = deltas[k] + 0.5 * (y0 - y2) / den * step
    far = np.abs(deltas - d0) > 60.0
    out.update(delta_ms=float(d0), delta_norm_ms=float(d0 - 0.5 * (E - 16.7)), exposure_ms=float(E), corr=float(cmax),
               peak_ratio=float(cmax / max(1e-6, cor[far].max())) if far.any() else 99.0, ok=cmax >= 0.2)
    # per slot (and per half slot): residual of the offset
    fine = np.arange(d0 - 120.0, d0 + 120.0 + 1e-6, step)
    est = []
    for si, s in enumerate(slots):
        a, b = s["ts"][0] + d0 - 300.0, s["ts"][-1] + d0 + 300.0
        idx = np.nonzero((s_ms >= a) & (s_ms <= b))[0]
        if len(idx) < 40:
            continue
        halves = [idx, idx[: len(idx) // 2], idx[len(idx) // 2:]]
        vals = []
        for ii in halves:
            c = curve(ii, E, fine)
            kk = int(np.argmax(c))
            dd = fine[kk]
            if 0 < kk < len(fine) - 1:
                y0, y1, y2 = c[kk - 1], c[kk], c[kk + 1]
                den = y0 - 2 * y1 + y2
                if den < -1e-12:
                    dd = fine[kk] + 0.5 * (y0 - y2) / den * step
            vals.append((float(dd), float(c[kk])))
        out["per_slot"].append({"slot": si, "group": s["group"], "delta_ms": vals[0][0], "corr": vals[0][1],
                                "halves_ms": [vals[1][0], vals[2][0]]})
        est += [v[0] for v in vals[1:]]
    if est:
        out["residual_ms"] = float(np.sqrt(np.mean((np.array(est) - d0) ** 2)))
    return out


# ============================================================================== candidate detection
def estimate_sigma(D):
    Dn = D - float(np.median(D[::3, ::3]))
    G = cv2.GaussianBlur(Dn, (0, 0), 1.5)
    hi = float(np.percentile(G[::2, ::2], 99.7))
    if hi <= 0:
        return None
    dil = cv2.dilate(G, np.ones((9, 9), np.uint8))
    ys, xs = np.nonzero((G >= dil) & (G >= 0.35 * hi))
    order = np.argsort(-G[ys, xs])[:200]
    pts = [(int(xs[o]), int(ys[o])) for o in order]
    H, W = D.shape
    sig = []
    for (x, y) in pts:
        if x < 9 or y < 9 or x >= W - 9 or y >= H - 9:
            continue
        if sum(1 for (a, b) in pts if (a, b) != (x, y) and abs(a - x) < 10 and abs(b - y) < 10):
            continue
        win = Dn[y - 8:y + 9, x - 8:x + 9]
        pk = float(win.max())
        if pk <= 0:
            continue
        w = np.clip(win - 0.15 * pk, 0, None)
        sw = float(w.sum())
        if sw <= 0:
            continue
        gy, gx = np.mgrid[-8:9, -8:9]
        cx, cy = float((w * gx).sum() / sw), float((w * gy).sum() / sw)
        v = float((w * ((gx - cx) ** 2 + (gy - cy) ** 2)).sum() / sw) / 2.0
        sig.append(math.sqrt(max(v, 0.01)) * 1.15)          # 15 % compensates the 15 %-of-peak truncation
        if len(sig) >= 40:
            break
    if len(sig) < 5:
        return None
    return float(np.clip(np.median(sig), 1.2, 6.0))


def detect_candidates(D, sigma0, max_cands, snr_min=6.0, amp_min=0.6):
    """Multi-scale local-contrast blob detection with NMS and sub-pixel refinement.
    -> dict(x, y, snr, amp) in pixel-index coordinates of D."""
    H, W = D.shape
    Dn = D - float(np.median(D[::3, ::3]))
    bg = cv2.GaussianBlur(Dn, (0, 0), 3.0 * sigma0)
    best_snr = None
    best_R = None
    for f in (1.0, 1.7):
        s = sigma0 * f
        R = cv2.GaussianBlur(Dn, (0, 0), s) - bg
        sub = R[::3, ::3]
        sn = max(1e-3, 1.4826 * float(np.median(np.abs(sub - np.median(sub)))))
        snr = R / sn
        if best_snr is None:
            best_snr, best_R = snr, R
        else:
            better = snr > best_snr
            best_snr = np.where(better, snr, best_snr)
            best_R = np.where(better, R, best_R)
    k = int(max(3, 2 * round(0.9 * sigma0) + 1))
    dil = cv2.dilate(best_snr, np.ones((k, k), np.uint8))
    m = (best_snr >= dil) & (best_snr >= snr_min) & (best_R >= amp_min)
    m[:3] = m[-3:] = False
    m[:, :3] = m[:, -3:] = False
    ys, xs = np.nonzero(m)
    if not len(xs):
        return {"x": np.zeros(0), "y": np.zeros(0), "snr": np.zeros(0), "amp": np.zeros(0)}
    snr = best_snr[ys, xs]
    order = np.argsort(-snr)[:max_cands]
    ys, xs, snr = ys[order], xs[order], snr[order]
    Rm = best_R
    c = Rm[ys, xs]
    dx = Rm[ys, xs - 1] - 2 * c + Rm[ys, xs + 1]
    dy = Rm[ys - 1, xs] - 2 * c + Rm[ys + 1, xs]
    ox = np.where(dx < -1e-9, 0.5 * (Rm[ys, xs - 1] - Rm[ys, xs + 1]) / dx, 0.0)
    oy = np.where(dy < -1e-9, 0.5 * (Rm[ys - 1, xs] - Rm[ys + 1, xs]) / dy, 0.0)
    return {"x": xs + np.clip(ox, -0.5, 0.5), "y": ys + np.clip(oy, -0.5, 0.5), "snr": snr, "amp": D[ys, xs] - float(np.median(D[::3, ::3]))}


# ============================================================================== matched filter
class SlotMatcher:
    """Templates + weights of one slot instance; scores candidate series against every raw pattern."""

    def __init__(self, schedule, slot, tau, E, bank, base_w, jitter_ms=14.0):
        self.sched, self.slot, self.bank = schedule, slot, bank
        self.tau = np.asarray(tau, float)
        self.E = float(E)
        nf = len(self.tau)
        ts = slot["ts"]
        S = len(ts) - 1
        self.S, self.ts = S, ts
        pil, P, R = int(schedule["pilot_symbols"]), bank.P, int(schedule["repeats"])
        self.pil, self.P, self.R = pil, P, R
        symv = np.zeros((bank.npat, S), np.float32)
        symv[:, :pil] = pilot_values(pil)[None]
        for r in range(R):
            a = pil + r * P
            symv[:, a:a + P] = bank.rows
        self.symv = symv
        a_ = self.tau - self.E
        lo = np.maximum(a_[:, None], ts[None, :S])
        hi = np.minimum(self.tau[:, None], ts[None, 1:S + 1])
        self.O = (np.clip(hi - lo, 0, None) / self.E).astype(np.float32)             # (nf, S)
        self.T = symv @ self.O.T                                                      # (npat, nf)
        self.Tpil = (pilot_values(pil) @ self.O[:, :pil].T).astype(np.float32)[None] if pil else None
        # edge sensitivity: a boundary where some pattern changes state lies inside the exposure +- jitter
        chg = np.zeros(S + 1, bool)
        d = np.abs(np.diff(symv, axis=1)).max(0) > 0
        chg[1:S] = d
        chg[pil] = True
        bnd = ts[chg]
        near = ((bnd[None, :] >= (a_ - jitter_ms)[:, None]) & (bnd[None, :] <= (self.tau + jitter_ms)[:, None])).any(1)
        self.edge = np.where(near, 0.35, 1.0)
        mid = self.tau - 0.5 * self.E
        bounds = [ts[0], ts[pil]] + [ts[pil + (r + 1) * P] for r in range(R)]
        bounds[-1] = ts[S]
        self.seg = []
        for i in range(len(bounds) - 1):
            idx = np.nonzero((mid >= bounds[i]) & (mid < bounds[i + 1]))[0]
            self.seg.append(idx)
        self.base_w = np.asarray(base_w, float)
        self.dead = np.zeros(S, bool)
        self.build()

    def frame_dead(self):
        """frames overlapping a dead symbol -> weight 0"""
        if not self.dead.any():
            return np.ones(len(self.tau), bool)
        ov = self.O[:, self.dead].sum(1)
        return ov <= 1e-6

    def build(self):
        w = self.base_w * self.edge * self.frame_dead()
        self.w = w
        self.proj = []
        self.Tp = []
        self.ET = []
        npat = self.bank.npat
        for si, idx in enumerate(self.seg):
            if len(idx) < 8 or w[idx].sum() < 4 or (si == 0 and self.Tpil is None):
                self.proj.append(None)
                self.Tp.append(None)
                continue
            u = np.linspace(-1, 1, len(idx))
            Dm = np.column_stack([np.ones(len(idx)), u, u * u])
            Wd = w[idx]
            A = Dm.T @ (Dm * Wd[:, None]) + 1e-6 * np.eye(3)
            Pi = np.eye(len(idx)) - Dm @ np.linalg.solve(A, Dm.T * Wd[None, :])
            self.proj.append(Pi.astype(np.float32))
            Tsrc = self.Tpil if si == 0 else self.T
            self.Tp.append((Tsrc[:, idx] @ Pi.T).astype(np.float32))

    def score(self, Y):
        """Y (nc, nf).  -> dict(rho (nc,npat), rho_r (R,nc,npat), usable (nc,R), rho_pilot (nc), EY, beta ...)"""
        nc = Y.shape[0]
        R = self.R
        npat = self.bank.npat
        C = np.zeros((nc, npat))
        EYt = np.zeros(nc)
        ETt = np.zeros(npat)
        rho_r = np.zeros((R, nc, npat), np.float32)
        usable = np.zeros((nc, R), bool)
        rho_p = np.zeros(nc)
        n_pilot = 0
        EYr = np.zeros((nc, R))
        for si, idx in enumerate(self.seg):
            Pi = self.proj[si]
            if Pi is None:
                continue
            Wd = self.w[idx].astype(np.float32)
            Yp = Y[:, idx].astype(np.float32) @ Pi.T
            if si == 0:
                Tp = self.Tp[0][:1]
                c = (Yp * Wd) @ Tp.T
                ey = ((Yp ** 2) * Wd).sum(1)
                et = float(((Tp ** 2) * Wd).sum()) + 1e-9
                rho_p = (c[:, 0] / np.sqrt(ey * et + 1e-12))
                n_pilot = int((Wd > 0.3).sum())
                continue
            Tp = self.Tp[si]
            c = (Yp * Wd) @ Tp.T                                   # (nc, npat)
            ey = ((Yp ** 2) * Wd).sum(1)
            et = ((Tp ** 2) * Wd).sum(1) + 1e-9
            r = si - 1
            rho_r[r] = c / np.sqrt(np.outer(ey + 1e-9, et))
            usable[:, r] = True
            EYr[:, r] = ey
            C += c
            EYt += ey
            ETt += et
        rho = C / np.sqrt(np.outer(EYt + 1e-9, ETt))
        return {"rho": rho, "rho_r": rho_r, "usable": usable, "rho_pilot": rho_p, "n_pilot": n_pilot,
                "C": C, "EY": EYt, "ET": ETt, "EYr": EYr}


def _gram(matcher):
    """Gram matrix of the detrended templates over the code segments (npat, npat)."""
    npat = matcher.bank.npat
    G = np.zeros((npat, npat), np.float32)
    for si, idx in enumerate(matcher.seg):
        if si == 0 or matcher.proj[si] is None:
            continue
        Wd = matcher.w[idx].astype(np.float32)
        Tp = matcher.Tp[si]
        G += (Tp * Wd) @ Tp.T
    return G


def _decide(sc, valid, ci, gram, ET, n_rep):
    """Accept / reject candidate ci.  -> (reason, info)"""
    rho = sc["rho"][ci]
    usable = sc["usable"][ci]
    if usable.sum() < min(2, n_rep) or sc["EY"][ci] <= 1e-6:
        return "few_repeats" if usable.sum() < min(2, n_rep) and sc["EY"][ci] > 0 else "no_signal", None
    p1 = int(np.argmax(rho))
    r1 = float(rho[p1])
    other = rho.copy()
    other[p1] = -9
    p2 = int(np.argmax(other))
    r2 = float(other[p2])
    r2v = float(np.max(np.where(valid, other, -9)))
    info = {"pat": p1, "rho": r1, "rho2": r2, "margin": r1 - r2v, "margin_any": r1 - r2}
    if r1 < RHO_MIN:
        return "low_rho", info
    if not valid[p1]:
        return "parity", info              # the best raw pattern is not a valid code word (parity / range)
    # a valid word must clearly beat every other VALID word (>= 2 bits = 4 symbols apart, typically 0.25 away) and
    # beat the parity-violating one-bit neighbours (which exist only to catch corrupted series) by a little
    if r1 - r2v < MARGIN_MIN or r1 - r2 < MARGIN_ANY_MIN:
        return "low_margin", info
    rr = sc["rho_r"][:, ci, :]
    sup = 0
    for r in range(len(rr)):
        if not usable[r]:
            continue
        oth = rr[r].copy()
        oth[p1] = -9
        top = int(np.argmax(oth))
        if rr[r][p1] - oth[top] >= 0.0 and rr[r][p1] >= 0.5:
            sup += 1
        elif valid[top] and oth[top] >= 0.6 and oth[top] - rr[r][p1] >= REPEAT_STRONG:
            return "repeat_conflict", info
    info["repeats_ok"] = sup
    if sup < min(2, int(usable.sum())):
        return "few_repeats", info
    if sc["n_pilot"] >= 8 and sc["rho_pilot"][ci] < PILOT_RHO_MIN:
        return "no_pilot", info
    # mixture test: does a second code explain the residual?
    beta = sc["C"][ci, p1] / ET[p1]
    res_E = sc["EY"][ci] - beta * beta * ET[p1]
    if res_E > MIXED_FRAC * sc["EY"][ci]:
        cross = sc["C"][ci] - beta * gram[p1]
        rho_res = cross / np.sqrt(np.maximum(res_E, 1e-9) * ET)
        rho_res[p1] = -9
        j = int(np.argmax(np.where(valid, rho_res, -9)))
        if rho_res[j] >= MIXED_RHO:
            return "mixed", info
    info["amp_beta"] = float(beta)
    return None, info


def _confidence(info):
    s1 = np.clip((info["margin"] - 0.05) / 0.35, 0, 1)
    s2 = np.clip((info["rho"] - 0.4) / 0.5, 0, 1)
    s3 = info.get("repeats_ok", 1) / max(1, info.get("n_rep", 3))
    return float(math.sqrt(s1 * s2) * (0.5 + 0.5 * min(1.0, s3)))


# ============================================================================== slot processing
def _gauss_weights(cx, cy, fx, fy, dx, dy, sig):
    """(nc, npx) spatial weights, normalised to sum 1."""
    w = np.exp(-(((dx[None, :] - (fx - cx)[:, None]) ** 2) + ((dy[None, :] - (fy - cy)[:, None]) ** 2)) / (2 * sig * sig))
    return w / np.maximum(w.sum(1, keepdims=True), 1e-9)


def process_slot(job, ctx):
    """job: frames of one slot instance -> list of accepted dicts + stats.  ctx: shared settings."""
    sched, bank, G = ctx["sched"], ctx["bank"], ctx["G"]
    slot = job["slot"]
    g = slot["group"]
    st = {"candidates": 0, "accepted": 0, "rejects": {k: 0 for k in REASONS}}
    imgs, tau, gain, conf = job["imgs"], np.array(job["tau"]), np.array(job["gain"]), np.array(job["conf"])
    nf = len(imgs)
    if nf < 20 or job["N"] < 10:
        return [], st
    Hh, Ww = imgs[0].shape
    S1, Q = job["S1"], job["Q"]
    N = job["N"]
    mean = S1 / N
    D = np.sqrt(np.maximum(Q / N - mean * mean, 0)).astype(np.float32)
    if ctx.get("sigma0") is None:
        ctx["sigma0"] = estimate_sigma(D) or max(1.5, ctx["psf_fallback"])
    sigma0 = ctx["sigma0"]
    ng = _group_size(sched, g)
    cd = detect_candidates(D, sigma0, int(1.6 * ng) + 12)
    st["candidates"] = int(len(cd["x"]))
    if not len(cd["x"]):
        return [], st
    r = int(np.clip(math.ceil(2.6 * sigma0), 4, 10))
    dy, dx = np.mgrid[-r:r + 1, -r:r + 1]
    dy, dx = dy.ravel(), dx.ravel()
    cx, cy = np.round(cd["x"]).astype(int), np.round(cd["y"]).astype(int)
    inside = (cx >= r) & (cx < Ww - r) & (cy >= r) & (cy < Hh - r)
    st["rejects"]["border"] += int((~inside).sum())
    sel = np.nonzero(inside)[0]
    cx, cy, fx, fy = cx[sel], cy[sel], cd["x"][sel], cd["y"][sel]
    nc = len(sel)
    if nc == 0:
        return [], st
    npx = len(dx)
    Pt = np.empty((nc, npx, nf), np.float32)
    for f in range(nf):
        Pt[:, :, f] = imgs[f][cy[:, None] + dy[None, :], cx[:, None] + dx[None, :]]
    Pt /= gain[None, None, :]
    sig_w = max(0.8 * sigma0, 1.1)
    base_w = np.where(conf > 0, np.clip(conf, 0.3, 1.0), 0.0)
    matcher = SlotMatcher(sched, slot, tau, ctx["E"], bank, base_w)
    valid = bank.valid(g)
    R = int(sched["repeats"])
    st["segments"] = [[int(len(ix)), round(float(matcher.w[ix].sum()), 1)] for ix in matcher.seg]

    def run(fx_, fy_, matcher_):
        Wsp = _gauss_weights(cx, cy, fx_, fy_, dx, dy, sig_w)
        Y = np.einsum("cpf,cp->cf", Pt, Wsp)
        sc = matcher_.score(Y)
        return Y, sc

    Y, sc = run(fx, fy, matcher)
    gram = _gram(matcher)
    if ctx.get("debug") is not None:
        ctx["debug"].append({"slot": job["index"], "matcher": matcher, "Y": Y, "sc": sc, "fx": fx, "fy": fy, "tau": tau,
                             "cx": cx, "cy": cy, "valid": valid})

    def decisions(sc_, matcher_, gram_):
        out = []
        for ci in range(nc):
            reason, info = _decide(sc_, valid, ci, gram_, sc_["ET"], R)
            if info is not None:
                info["n_rep"] = R
            out.append((reason, info))
        return out

    dec = decisions(sc, matcher, gram)
    # dead symbols: frames where the confident LEDs disagree with the expected state (a WLED frame never shown)
    acc = [ci for ci, (rs, inf) in enumerate(dec)
           if rs in (None, "few_repeats", "repeat_conflict") and inf is not None and inf["rho"] >= 0.7 and inf["margin"] >= 0.12
           and valid[inf["pat"]]]
    if len(acc) >= 10:
        dead = _find_dead(matcher, Y, acc, dec)
        if dead.any():
            matcher.dead = dead
            matcher.build()
            Y, sc = run(fx, fy, matcher)
            gram = _gram(matcher)
            dec = decisions(sc, matcher, gram)
            st["dead_symbols"] = int(dead.sum())
    # sub-pixel refinement with the winner's amplitude map, then re-measure and require the same code
    out = []
    for ci, (rs, inf) in enumerate(dec):
        if rs is not None:
            st["rejects"][rs] += 1
    # refine every candidate whose best pattern is a plausible valid word (also the near misses: a candidate sitting
    # 2 px beside its LED mixes in a neighbour), measure again, and require the same code
    accepted = [ci for ci, (rs, inf) in enumerate(dec)
                if inf is not None and valid[inf["pat"]] and inf["rho"] >= 0.6 and rs not in ("no_signal",)]
    if not accepted:
        return [], st
    Wf = matcher.w.astype(np.float32)
    nfx, nfy = fx.copy(), fy.copy()
    amp_peak = {}
    for ci in accepted:
        p1 = dec[ci][1]["pat"]
        Tfull = np.zeros(nf, np.float32)
        for si, idx in enumerate(matcher.seg):
            if si == 0 or matcher.Tp[si] is None:
                continue
            Tfull[idx] = matcher.Tp[si][p1]
        et = float(((Tfull ** 2) * Wf).sum()) + 1e-9
        A = Pt[ci] @ (Tfull * Wf) / et                          # (npx,) amplitude of every pixel
        Ag = A.reshape(2 * r + 1, 2 * r + 1)
        k0 = np.unravel_index(int(np.argmax(Ag)), Ag.shape)
        pk = float(Ag[k0])
        amp_peak[ci] = pk
        if pk <= 0:
            continue
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        d2 = (yy - (k0[0] - r)) ** 2 + (xx - (k0[1] - r)) ** 2
        w = np.clip(Ag - 0.2 * pk, 0, None) * (d2 <= (1.8 * sigma0 + 1) ** 2)
        sw = float(w.sum())
        if sw > 0:
            nfx[ci] = cx[ci] + float((w * xx).sum() / sw)
            nfy[ci] = cy[ci] + float((w * yy).sum() / sw)
    Y2, sc2 = run(nfx, nfy, matcher)
    for ci in accepted:
        rs2, inf2 = _decide(sc2, valid, ci, gram, sc2["ET"], R)
        inf = dec[ci][1]
        if rs2 is not None:
            if dec[ci][0] is None:
                st["rejects"]["unstable"] += 1
            continue
        if inf2["pat"] != inf["pat"]:
            st["rejects"]["unstable"] += 1
            continue
        if dec[ci][0] is not None:
            st["rejects"][dec[ci][0]] -= 1                       # rescued by the refined position
        inf2["n_rep"] = R
        conf_c = _confidence(inf2)
        out.append({"gi": bank.gi(bank.value[inf2["pat"]], g), "group": g, "x": float(nfx[ci]), "y": float(nfy[ci]),
                    "peak": float(max(amp_peak.get(ci, 0.0), 0.0)), "confidence": conf_c, "rho": inf2["rho"],
                    "margin": inf2["margin"], "repeats_ok": inf2.get("repeats_ok", 0), "pilot_rho": float(sc2["rho_pilot"][ci]),
                    "snr": float(cd["snr"][sel][ci]), "slot": job["index"]})
    st["accepted"] = len(out)
    return out, st


def _find_dead(matcher, Y, acc, dec):
    """Symbols (code part) where > 30 % of the confident LEDs contradict the expected state."""
    S = matcher.S
    nf = Y.shape[1]
    ts = matcher.ts
    dead = np.zeros(S, bool)
    # detrended observed / expected per frame for the accepted LEDs
    obs = np.zeros((len(acc), nf), np.float32)
    exp = np.zeros((len(acc), nf), np.float32)
    have = np.zeros(nf, bool)
    for si, idx in enumerate(matcher.seg):
        Pi = matcher.proj[si]
        if Pi is None:
            continue
        Yp = Y[acc][:, idx] @ Pi.T
        if si == 0:
            Tp = np.repeat(matcher.Tp[0][:1], len(acc), 0)
        else:
            Tp = matcher.Tp[si][[dec[ci][1]["pat"] for ci in acc]]
        beta = (Yp * Tp).sum(1) / np.maximum((Tp * Tp).sum(1), 1e-9)
        obs[:, idx] = Yp / np.maximum(beta[:, None], 1e-6)
        exp[:, idx] = Tp
        have[idx] = True
    a_ = matcher.tau - matcher.E
    for k in range(S):
        inside = have & (a_ >= ts[k] + 15.0) & (matcher.tau <= ts[k + 1] - 15.0)
        if inside.sum() < 1:
            continue
        e = exp[:, inside]
        o = obs[:, inside]
        big = np.abs(e) > 0.3
        if big.sum() < 8:
            continue
        bad = big & (np.sign(o) != np.sign(e)) & (np.abs(o) > 0.2)
        if bad.sum() / big.sum() > 0.30:
            dead[k] = True
    return dead


# ============================================================================== duplicates (blinkmap rules)
def resolve_duplicates(allc, frame_w, frame_h, stats):
    scale = max(float(frame_w or 0), float(frame_h or 0), 1.0) / 1920.0
    dup_px, spot_px = blinkmap.DUP_PX * max(0.25, scale), blinkmap.SAME_SPOT_PX * max(0.25, scale)
    G = None
    dead = set()
    byid = {}
    for i, c in enumerate(allc):
        byid.setdefault(c["gi"], []).append(i)
    for gi, lst in byid.items():
        if len(lst) < 2:
            continue
        cs = [allc[i] for i in lst]
        far = any(math.hypot(a["x"] - b["x"], a["y"] - b["y"]) > dup_px for a in cs for b in cs if a is not b)
        if far:
            stats["dup_conflict"] += len(lst)
            dead.update(lst)
            continue
        best = max(lst, key=lambda i: (allc[i]["confidence"], allc[i]["peak"]))
        for i in lst:
            if i != best:
                dead.add(i)
                stats["dup"] += 1
    alive = [i for i in range(len(allc)) if i not in dead]
    for ai, i in enumerate(alive):
        a = allc[i]
        for j in alive[ai + 1:]:
            b = allc[j]
            if a["gi"] != b["gi"] and a["slot"] != b["slot"] and a["group"] == b["group"] and \
                    math.hypot(a["x"] - b["x"], a["y"] - b["y"]) <= spot_px:
                for k in (i, j):
                    if k not in dead:
                        dead.add(k)
                        stats["dup_conflict"] += 1
    # different IDs of different groups can not share one pixel either (two LEDs closer than the PSF): both dropped
    alive = [i for i in range(len(allc)) if i not in dead]
    for ai, i in enumerate(alive):
        a = allc[i]
        for j in alive[ai + 1:]:
            b = allc[j]
            if a["group"] != b["group"] and math.hypot(a["x"] - b["x"], a["y"] - b["y"]) <= 0.6 * spot_px:
                for k in (i, j):
                    if k not in dead:
                        dead.add(k)
                        stats["dup_conflict"] += 1
    return [allc[i] for i in range(len(allc)) if i not in dead]


# ============================================================================== map cross-check
def map_crosscheck(rows, view, schedule, coords_path, frame_w, frame_h):
    """Project tree_coords.csv into this view (affine, RANSAC); flag decoded rows far from the prediction."""
    info = {"used": False}
    try:
        import solve_3d
        if not coords_path or not Path(coords_path).is_file():
            return info
        co = solve_3d.read_coords_csv(coords_path)
    except Exception as e:                                  # pragma: no cover
        info["error"] = str(e)
        return info
    toward = getattr(solve_3d, "TOWARD_CAMERA", {"front": (0, -1), "right": (1, 0), "back": (0, 1), "left": (-1, 0)}).get(view)
    if toward is None or len(rows) < 12:
        return info
    names = []
    off = {}
    tot = 0
    for nd in schedule["nodes"]:
        off[nd["name"]] = tot
        tot += int(nd["count"])
    gl = {}
    for i in range(len(co["x"])):
        nm = str(co["node"][i])
        if nm in off:
            gl[off[nm] + int(co["index"][i])] = i
    right = np.array([-toward[1], toward[0]], float)
    pts, img, keys = [], [], []
    for r in rows:
        i = gl.get(r["global"])
        if i is None:
            continue
        pts.append([right[0] * co["x"][i] + right[1] * co["y"][i], -co["z"][i]])
        img.append([r["x"], r["y"]])
        keys.append(r["global"])
    if len(pts) < 12:
        return info
    pts, img = np.array(pts, np.float32), np.array(img, np.float32)
    M, inl = cv2.estimateAffine2D(pts, img, method=cv2.RANSAC, ransacReprojThreshold=0.03 * max(frame_w, frame_h),
                                  maxIters=2000, confidence=0.999)
    if M is None or inl is None or inl.sum() < 10:
        return info
    pred = pts @ M[:, :2].T + M[:, 2]
    err = np.linalg.norm(pred - img, axis=1)
    keep = inl.ravel().astype(bool)
    s = max(1.4826 * float(np.median(err[keep])), 0.004 * max(frame_w, frame_h))
    thr = max(5.0 * s, 0.04 * max(frame_w, frame_h))
    suspects = {k: float(e) for k, e, in zip(keys, err) if e > thr}
    info.update(used=True, matches=len(pts), inliers=int(keep.sum()), thr_px=float(thr), suspects=len(suspects),
                median_err_px=float(np.median(err[keep])), mirrored=bool(np.linalg.det(M[:, :2]) > 0 and False))
    return {"info": info, "suspects": suspects}


# ============================================================================== comparison with the live result
def live_rows(meta):
    lr = meta.get("live_result")
    rows = []
    if isinstance(lr, dict):
        for k in ("rows", "decoded", "points", "result"):
            if isinstance(lr.get(k), list):
                lr = lr[k]
                break
    if isinstance(lr, list):
        for r in lr:
            if isinstance(r, dict) and "x" in r and ("global" in r or "index" in r):
                rows.append(r)
    return rows


def _row_global(r, offsets):
    if "global" in r and r["global"] is not None:
        return int(r["global"])
    return offsets.get(str(r.get("node")), 0) + int(r["index"])


def compare_live(rows, live, schedule, tol_px):
    """-> dict(both, off_only, live_only, disagree, items[], align) after fitting live -> offline similarity on common IDs."""
    off = {}
    tot = 0
    for nd in schedule["nodes"]:
        off[nd["name"]] = tot
        tot += int(nd["count"])
    L = {_row_global(r, off): (float(r["x"]), float(r["y"])) for r in live}
    O = {r["global"]: (r["x"], r["y"]) for r in rows}
    common = sorted(set(L) & set(O))
    F = None
    if len(common) >= 6:
        p = np.array([L[k] for k in common])
        q = np.array([O[k] for k in common])
        F, inl, rms = robust_similarity(p, q, max(1.5, 0.8 * tol_px))
    items = {"both": [], "off_only": [], "live_only": [], "disagree": []}
    Lm = {k: (tuple(_apply(F, np.array([v]))[0]) if F is not None else v) for k, v in L.items()}
    allpts = [(k, Lm[k]) for k in Lm]
    for k, (x, y) in O.items():
        if k in Lm:
            d = math.hypot(x - Lm[k][0], y - Lm[k][1])
            if d <= tol_px:
                items["both"].append((k, x, y))
            else:
                items["disagree"].append((k, x, y, Lm[k][0], Lm[k][1], "pos"))
        else:
            # same place, other ID?
            hit = [(kk, p) for kk, p in allpts if math.hypot(x - p[0], y - p[1]) <= tol_px]
            if hit:
                items["disagree"].append((k, x, y, hit[0][1][0], hit[0][1][1], f"live id {hit[0][0]}"))
            else:
                items["off_only"].append((k, x, y))
    dis_ids = {d[0] for d in items["disagree"]}
    for k, (x, y) in Lm.items():
        if k not in O and not any(math.hypot(x - d[1], y - d[2]) <= tol_px for d in items["disagree"]):
            items["live_only"].append((k, x, y))
    return {"both": len(items["both"]), "offline_only": len(items["off_only"]), "live_only": len(items["live_only"]),
            "disagree": len(items["disagree"]), "common_ids": len(common), "aligned": F is not None, "_items": items}


def draw_compare(base, scale_to_base, cmp_, fw, fh, rows):
    """BGR overlay: green both, blue offline only, red live only, orange disagree."""
    H, W = base.shape[:2]
    sx, sy = W / float(fw), H / float(fh)
    img = cv2.cvtColor(cv2.convertScaleAbs(base, alpha=2.0, beta=12), cv2.COLOR_GRAY2BGR) if base.ndim == 2 else base.copy()
    it = cmp_["_items"]
    fs = max(0.3, min(0.5, W / 2000.0))
    col = {"both": (64, 220, 64), "off_only": (255, 128, 0), "live_only": (60, 60, 255), "disagree": (0, 150, 255)}
    for key in ("both", "off_only", "live_only", "disagree"):
        for t in it[key]:
            k, x, y = t[0], t[1], t[2]
            p = (int(round(x * sx)), int(round(y * sy)))
            cv2.circle(img, p, 4, col[key], -1 if key != "disagree" else 2, cv2.LINE_AA)
            if key == "disagree":
                q = (int(round(t[3] * sx)), int(round(t[4] * sy)))
                cv2.line(img, p, q, col[key], 1, cv2.LINE_AA)
            cv2.putText(img, str(k), (p[0] + 5, p[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
    legend = [("both", "both"), ("off_only", "offline only"), ("live_only", "live only"), ("disagree", "disagree")]
    for i, (k, txt) in enumerate(legend):
        cv2.circle(img, (12, 14 + 16 * i), 4, col[k], -1, cv2.LINE_AA)
        cv2.putText(img, f"{txt} {len(it[k])}", (22, 18 + 16 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return img


# ============================================================================== main
def decode_recording(folder, coords_path=None, work_long=WORK_LONG, reg_long=REG_LONG, progress=None, stop=None,
                     write=True, overlay_long=960, return_internal=False, debug=None):
    """Decode one recording folder.  progress(stage, frac, message); stop() -> True aborts (Cancelled).
    Returns the result dict (also written to result_offline.json together with overlay_offline.png)."""
    t_all = time.time()
    tim = {}

    def prog(stage, frac, msg=""):
        if progress:
            progress(stage, float(min(1.0, max(0.0, frac))), msg)
        if stop is not None and stop():
            raise Cancelled()

    rec = load_recording(folder)
    meta, log = rec["meta"], rec["log"]
    sched = meta.get("schedule")
    if not sched or "symbol_ms" not in sched:
        sched = _find_schedule(meta) or _find_schedule(log if isinstance(log, dict) else None)
    if not sched or "symbol_ms" not in sched:
        raise ValueError("meta.json has no schedule")
    sched = dict(sched)
    sym = float(sched["symbol_ms"])
    G = int(sched.get("groups", 1))
    n_total = int(sched["n"])
    view = meta.get("view") or "front"
    slots, off_events = build_slots(sched, log)
    bank = CodeBank(sched)

    # ---- pass 1
    t0 = time.time()
    src = VideoSource(rec["video"], meta)
    prog("read", 0.0, f"{src.width}x{src.height} {src.fps:.1f} fps")
    stack, pts, mean_all, (rw, rh) = read_lowres(src, src.count, reg_long, lambda f: prog("read", f, "decoding"), stop)
    src.close()
    nf = len(stack)
    if nf < 30:
        raise ValueError(f"only {nf} frames decoded")
    FW, FH = src.width, src.height
    tim["read1_s"] = time.time() - t0
    s_ms, tinfo = frame_server_times(pts, meta, src.fps)

    # ---- stabilisation
    t0 = time.time()
    prog("stabilize", 0.0, "tracking")
    dil = max(3, int(round(8.0 * rw / 1080.0)))
    led_state = {}

    def mask_fn(r1):
        m = led_mask_from(stack, r1, (rw, rh), dil)
        led_state.update(m)
        return m

    gyro = GyroPrior(meta.get("gyro"), s_ms - float(meta.get("clock_offset_ms") or 0.0)) if meta.get("gyro") else None
    raw, mask = stabilize(stack, mask_fn, s_ms, gyro, stop, lambda f: prog("stabilize", f, "tracking"))
    fin = finalize_stabilization(raw, s_ms - float(meta.get("clock_offset_ms") or 0.0), (rh, rw), gyro)
    tim["stabilize_s"] = time.time() - t0
    ref = fin["ref"]
    F_reg = fin["F"]                                           # frame -> ref, reg idx coords
    B_led, gain = brightness_series(stack, F_reg, mask)
    del stack

    # ---- time alignment
    t0 = time.time()
    prog("align", 0.0, "time alignment")
    al = align_time(s_ms, B_led, sched, slots)
    delta = al["delta_ms"] if al["ok"] else 0.0
    E = al["exposure_ms"]
    tim["align_s"] = time.time() - t0

    # ---- pass 2
    t0 = time.time()
    scale = min(1.0, work_long / float(max(FW, FH)))
    ww, wh = int(round(FW * scale)), int(round(FH * scale))
    sc_f = scale
    r_reg_to_work = ww / float(rw)
    Sw = _sr(r_reg_to_work)
    F_work = np.array([Sw @ F_reg[i] @ np.linalg.inv(Sw) for i in range(nf)])
    # slot windows (server time of the model timeline -> frames via s_ms + delta)
    per_slot_delta = {}
    for ps in al["per_slot"]:
        if ps["corr"] >= 0.5 * al["corr"] and abs(ps["delta_ms"] - delta) < 60:
            per_slot_delta[ps["slot"]] = ps["delta_ms"]
    jobs = []
    for si, s in enumerate(slots):
        d = per_slot_delta.get(si, delta)
        jobs.append({"index": si, "slot": s, "delta": d, "lo": s["ts"][0] - 1.0 * sym, "hi": s["ts"][-1] + 1.0 * sym,
                     "imgs": [], "tau": [], "gain": [], "conf": [], "S1": None, "Q": None, "N": 0, "done": False})
    ctx = {"sched": sched, "bank": bank, "G": G, "E": E, "psf_fallback": 2.8 * max(ww, wh) / 1920.0, "sigma0": None, "debug": debug}
    allc, slot_stats = [], []
    rejects = {k: 0 for k in REASONS}
    max_frames = int(SLOT_BYTES / (ww * wh))
    ref_img = None
    src = VideoSource(rec["video"], meta)
    n_seen = 0

    def finish_job(j):
        j["done"] = True
        if j["N"] >= 10:
            out, st = process_slot(j, ctx)
        else:
            out, st = [], {"candidates": 0, "accepted": 0, "rejects": {k: 0 for k in REASONS}}
        st.update(slot=j["index"], group=j["slot"]["group"], frames=len(j["imgs"]), delta_ms=j["delta"])
        slot_stats.append(st)
        for k, v in st["rejects"].items():
            rejects[k] += v
        allc.extend(out)
        j["imgs"], j["S1"], j["Q"] = [], None, None
        prog("decode", 0.35 + 0.6 * min(1.0, sum(1 for q in jobs if q["done"]) / max(1, len(jobs))),
             f"slot {j['index'] + 1}/{len(jobs)} group {j['slot']['group']}: {len(out)} decoded")

    for i, p, bgr in src.frames():
        if i >= nf:
            break
        n_seen += 1
        need = [j for j in jobs if not j["done"] and j["lo"] <= s_ms[i] + j["delta"] <= j["hi"]]
        if i == ref or need:
            g8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            if scale < 0.999:
                g8 = cv2.resize(g8, (ww, wh), interpolation=cv2.INTER_AREA)
        if i == ref:
            ref_img = g8.copy()
        if need:
            Minv = np.linalg.inv(F_work[i])[:2]
            wimg = cv2.warpAffine(g8, Minv, (ww, wh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_REPLICATE)
            for j in need:
                if len(j["imgs"]) >= max_frames:
                    continue
                tau_i = s_ms[i] + j["delta"]
                j["imgs"].append(wimg)
                j["tau"].append(tau_i)
                j["gain"].append(max(0.2, float(gain[i])))
                j["conf"].append(float(fin["conf"][i]))
                ts = j["slot"]["ts"]
                if ts[0] <= tau_i <= ts[-1] and fin["conf"][i] > 0:
                    f32 = cv2.addWeighted(wimg, 1.0 / max(0.2, float(gain[i])), wimg, 0.0, 0.0, dtype=cv2.CV_32F)
                    if j["S1"] is None:
                        j["S1"] = np.zeros((wh, ww), np.float32)
                        j["Q"] = np.zeros((wh, ww), np.float32)
                    cv2.accumulate(f32, j["S1"])
                    cv2.accumulateSquare(f32, j["Q"])
                    j["N"] += 1
        for j in jobs:
            if not j["done"] and s_ms[i] + j["delta"] > j["hi"] + 100:
                finish_job(j)
        if i % 30 == 0:
            prog("decode", 0.35 + 0.6 * min(0.99, i / nf) * 0.3 + 0.0, "frames")
    src.close()
    for j in jobs:
        if not j["done"]:
            finish_job(j)
    tim["decode_s"] = time.time() - t0

    # ---- duplicates, rows
    t0 = time.time()
    dup_stats = {"dup": 0, "dup_conflict": 0}
    kept = resolve_duplicates(allc, FW, FH, dup_stats)
    rejects["dup"] += dup_stats["dup"]
    rejects["dup_conflict"] += dup_stats["dup_conflict"]
    node_of = blinkmap._global_to_node
    rows = []
    inv = 1.0 / sc_f
    for c in kept:
        if c["confidence"] < MIN_CONF:
            rejects["low_conf"] += 1
            continue
        node, idx = node_of(sched, c["gi"])
        x_full, y_full = (c["x"] + 0.5) * inv - 0.5, (c["y"] + 0.5) * inv - 0.5
        rows.append({"node": node, "index": idx, "x": round(x_full, 2), "y": round(y_full, 2),
                     "peak": round(c["peak"], 1), "width": FW, "height": FH, "confidence": round(c["confidence"], 3),
                     "global": c["gi"], "group": c["group"], "rho": round(c["rho"], 3), "margin": round(c["margin"], 3),
                     "repeats_ok": c["repeats_ok"], "pilot_rho": round(c["pilot_rho"], 3)})
    rows.sort(key=lambda r: r["global"])

    # ---- map cross-check
    xc = {"used": False}
    if coords_path is None:
        cands = [Path(folder).parent.parent / "tree_coords.csv", Path(folder).parent / "tree_coords.csv"]
        for cp in cands:
            if cp.is_file():
                coords_path = cp
                break
    if coords_path:
        res = map_crosscheck(rows, view, sched, coords_path, FW, FH)
        if "suspects" in res:
            xc = res["info"]
            for r in rows:
                if r["global"] in res["suspects"]:
                    r["suspect"] = True
                    r["map_err_px"] = round(res["suspects"][r["global"]], 1)
        elif res.get("used") is False:
            xc = res

    # ---- live comparison + overlay
    live = live_rows(meta)
    cmp_ = compare_live(rows, live, sched, tol_px=max(3.0, 0.004 * max(FW, FH))) if live else None
    if ref_img is None:
        ref_img = np.zeros((int(FH * sc_f), int(FW * sc_f)), np.uint8)
    ov_scale = overlay_long / float(max(ref_img.shape[:2]))
    base = cv2.resize(ref_img, (max(1, int(ref_img.shape[1] * ov_scale)), max(1, int(ref_img.shape[0] * ov_scale))),
                      interpolation=cv2.INTER_AREA)
    if cmp_ is None:
        cmp_ = {"_items": {"both": [(r["global"], r["x"], r["y"]) for r in rows], "off_only": [], "live_only": [], "disagree": []},
                "both": 0, "offline_only": len(rows), "live_only": 0, "disagree": 0, "common_ids": 0, "aligned": False}
        for r in rows:
            cmp_["_items"]["off_only"].append((r["global"], r["x"], r["y"]))
        cmp_["_items"]["both"] = []
    overlay = draw_compare(base, ov_scale, cmp_, FW, FH, rows)
    tim["finish_s"] = time.time() - t0
    tim["total_s"] = time.time() - t_all
    tim["frames"] = nf
    tim["per_frame_ms"] = 1000.0 * tim["total_s"] / max(1, nf)

    st = fin["stats"]
    stats = {
        "timings": {k: round(v, 2) for k, v in tim.items()},
        "offset": {"delta_ms": round(al["delta_norm_ms"], 2), "delta_model_ms": round(al["delta_ms"], 2), "applied": bool(al["ok"]), "exposure_ms": al["exposure_ms"],
                   "corr": round(al["corr"], 3), "peak_ratio": round(al["peak_ratio"], 2),
                   "residual_ms": None if al["residual_ms"] is None else round(al["residual_ms"], 2),
                   "per_slot": [{"slot": p["slot"], "group": p["group"], "delta_ms": round(p["delta_ms"], 1),
                                 "corr": round(p["corr"], 3)} for p in al["per_slot"]],
                   "frame_times": tinfo},
        "stabilization": dict(st, ref_frame=int(ref), reg_size=[rw, rh], low_conf_frames=st["low_conf"]),
        "rejects": {k: v for k, v in rejects.items() if v},
        "slots": slot_stats, "work_size": [ww, wh], "scale": scale, "sigma0_work_px": ctx.get("sigma0"),
        "crosscheck": xc, "server_log_slots": [{"group": s["group"], "source": s["source"], "logged": s["logged"]} for s in slots],
        "compare_live": None if not live else {k: v for k, v in cmp_.items() if k != "_items"},
    }
    result = {"found": len(rows), "total": n_total, "view": view, "frame_w": FW, "frame_h": FH, "rows": rows,
              "stats": stats, "ref_frame": int(ref), "offset_delta_ms": float(delta), "created": time.time()}
    if return_internal:
        Sfull = _sr(FW / float(rw))
        result["_F_full"] = np.array([Sfull @ F_reg[i] @ np.linalg.inv(Sfull) for i in range(nf)])
        result["_slots"] = slot_stats
    if write:
        fo = Path(folder)
        (fo / "result_offline.json").write_text(json.dumps({k: v for k, v in result.items() if not k.startswith('_')}, separators=(",", ":"), default=float))
        ok, buf = cv2.imencode(".png", overlay)
        if ok:
            (fo / "overlay_offline.png").write_bytes(buf.tobytes())
    prog("done", 1.0, f"{len(rows)}/{n_total}")
    return result


# ============================================================================== apply
def write_captures(result, capture_dir, view=None, backup=True, min_frac=None, force=False):
    """captures/<view>.csv from a result (the only place offline decoding touches captures).  The previous CSV is
    copied to <view>.bak-<timestamp>.csv first.  -> {saved, csv, backup, found, total, reason?}"""
    view = view or result.get("view") or "front"
    if not all(c.isalnum() or c in "_-" for c in view):
        raise ValueError("bad view name")
    rows = [r for r in result["rows"] if not (r.get("suspect") and not force and False)]
    found, total = len(rows), int(result.get("total") or 0)
    frac = blinkmap.MIN_SAVE_FRAC if min_frac is None else min_frac
    if found < frac * total and not force:
        return {"saved": False, "found": found, "total": total,
                "reason": f"Only {found}/{total} found (need {int(round(frac * 100))}%); nothing written"}
    out = Path(capture_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{view}.csv"
    bak = None
    if backup and path.exists():
        bak = out / f"{view}.bak-{time.strftime('%Y%m%d-%H%M%S')}.csv"
        k = 1
        while bak.exists():
            bak = out / f"{view}.bak-{time.strftime('%Y%m%d-%H%M%S')}-{k}.csv"
            k += 1
        shutil.copyfile(path, bak)
    blinkmap.write_rows_csv(rows, view, out, result.get("frame_w"), result.get("frame_h"))
    return {"saved": True, "csv": str(path), "backup": str(bak) if bak else None, "found": found, "total": total}


def stab_error(F_est, F_true, size_wh, n=6):
    """RMS / max displacement error (px) between two lists of frame -> ref 3x3 transforms on an n x n grid."""
    w, h = size_wh
    gx, gy = np.meshgrid(np.linspace(0.1 * w, 0.9 * w, n), np.linspace(0.1 * h, 0.9 * h, n))
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    e = np.array([np.linalg.norm(_apply(a, pts) - _apply(b, pts), axis=1) for a, b in zip(F_est, F_true)])
    return {"rms": float(np.sqrt(np.mean(e ** 2))), "max": float(e.max()), "per_frame": e.mean(1)}


if __name__ == "__main__":
    import sys
    r = decode_recording(sys.argv[1], progress=lambda s, f, m: print(f"\r{s} {f * 100:3.0f}% {m}      ", end="", flush=True))
    print()
    print(json.dumps({k: v for k, v in r.items() if k != "rows"}, indent=1, default=float)[:4000])
