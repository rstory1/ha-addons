"""Blink-code mapping: every LED blinks its own ID at once, the phone decodes them all.

Server side only (no FastAPI import).  The browser half is web/blinkcam.js.

Code layout (per LED, per repeat), one symbol = `symbol_ms`:
    [ON ON OFF OFF]  start sync (common to all LEDs)
    [bit_{B-1} .. bit_0, parity]  Manchester coded, B = n.bit_length() bits
Bit 1 = ON,OFF; bit 0 = OFF,ON, so every LED is lit exactly 50 % of the time during
the data part (stable phone auto-exposure).  The value sent is (global_index + 1) so
an all-zero word is never a valid LED.  Parity is even over the B bits + parity bit.
Before the first repeat there is a short "pilot" (all LEDs ON/OFF/ON/... at symbol
rate) that lets the phone find the blinking pixels (temporal max-min) in ~1 s.

Interleaved groups (blink_groups = G, default 4 in the app): LED i belongs to group i % G and
gets the id (i // G) + 1 inside its group, so LEDs that are neighbours along the string never
blink together.  The groups play one after another ("slots"); each slot has its own pilot and
its own `repeats` x code, every other group stays OFF.  A slot is
`pilot_symbols + repeats * symbols_per_repeat` symbols long, a side takes G slots.  The phone
finds the candidates of each group from that group's pilot, so the blinkers it has to
separate are spatially sparse, and the code only has to identify ceil(n/G) ids (7 bits for
300 LEDs at G=4 instead of 9).  Walk-around mode (loop=True) always uses G=1.

Mono warm white only.  (A 3-bit-per-symbol R/G/B mode was left out: phone colour
separation is the weak point that made the spatial codes fail.)
"""

import collections
import csv
import itertools
import json
import math
import threading
import time
from pathlib import Path

import numpy as np

SYNC = (1, 1, 0, 0)
WARM_RGB = (255, 147, 41)          # same warm white wled.rgb_to_rgbw maps onto the W LED
MAX_GROUPS = 8
MIN_SAVE_FRAC = 0.35
CSV_HEADER = ["node", "index", "x", "y", "peak", "width", "height"]


# ---------------------------------------------------------------- codebook
def code_bits(n):
    """Number of ID bits for n ids (values 1..n): ceil(log2(n+1))."""
    return max(1, int(n).bit_length())


def symbols_per_repeat(n):
    """Symbols in one repeat of the code for n ids (n = ids per group)."""
    return len(SYNC) + 2 * (code_bits(n) + 1)


def make_codebook(n):
    """uint8 array (n, symbols_per_repeat): 1 = ON.  Row i encodes value i+1."""
    B = code_bits(n)
    S = symbols_per_repeat(n)
    book = np.zeros((n, S), np.uint8)
    book[:, :4] = SYNC
    for i in range(n):
        v = i + 1
        bits = [(v >> (B - 1 - k)) & 1 for k in range(B)]
        bits.append(sum(bits) & 1)                    # even parity
        for k, b in enumerate(bits):
            book[i, 4 + 2 * k] = b
            book[i, 5 + 2 * k] = 1 - b
    return book


def clamp_groups(groups, n=None):
    g = max(1, min(MAX_GROUPS, int(groups or 1)))
    return max(1, min(g, int(n))) if n else g


def group_of(i, G):
    """(group, id inside the group) of global LED index i."""
    return i % G, i // G


def build_schedule(nodes, symbol_ms=100, repeats=3, pilot_symbols=10, t0_epoch_ms=0.0, groups=1):
    """Schedule dict.  t0_epoch_ms = server epoch ms when repeat 0 of group 0's code starts
    (its pilot occupies the pilot_symbols*symbol_ms before it).  Group g's slot starts
    g * slot_symbols * symbol_ms later (see group_t0)."""
    counts = [int(n["count"]) for n in nodes]
    n = sum(counts)
    G = clamp_groups(groups, n)
    m = -(-n // G)                                   # ids per group (largest group)
    P = symbols_per_repeat(m)
    return {"t0_epoch_ms": float(t0_epoch_ms), "symbol_ms": float(symbol_ms),
            "symbols_per_repeat": P, "repeats": int(repeats),
            "bits": code_bits(m), "n": n, "pilot_symbols": int(pilot_symbols),
            "groups": G, "group_size": m, "slot_symbols": int(pilot_symbols) + int(repeats) * P,
            "nodes": [{"name": nd.get("name", str(i)), "count": counts[i]}
                      for i, nd in enumerate(nodes)]}


def slot_symbols(schedule):
    return int(schedule["pilot_symbols"]) + int(schedule["repeats"]) * int(schedule["symbols_per_repeat"])


def group_t0(schedule, g):
    """Server epoch ms at which repeat 0 of group g's code starts."""
    return schedule["t0_epoch_ms"] + g * slot_symbols(schedule) * schedule["symbol_ms"]


def total_ms(schedule):
    """All group slots (pilot + repeats of the code each), in ms."""
    return schedule["symbol_ms"] * schedule.get("groups", 1) * slot_symbols(schedule)


def _global_to_node(schedule, g):
    for ni, nd in enumerate(schedule["nodes"]):
        if g < nd["count"]:
            return nd["name"], g
        g -= nd["count"]
    raise IndexError(g)


# ---------------------------------------------------------------- player
class BlinkPlayer:
    """Plays pilot + `repeats` x code on all nodes with perf_counter scheduling."""

    def __init__(self, nodes, lighter_factory, symbol_ms=100, repeats=3,
                 pilot_symbols=10, lead_ms=900, level=0.55, color=WARM_RGB, loop=False, groups=1):
        """loop=True: after the pilot, repeat the code until stop() (walk-around scan: the
        phone decodes short windows at any time).  `repeats` then only sets the schedule
        field; the loop period is symbols_per_repeat * symbol_ms from schedule t0_epoch_ms.
        groups = G interleaved groups (LED i in group i % G, played one after another); loop
        mode always uses G=1."""
        self.nodes = nodes
        self.loop = bool(loop)
        self.lighter_factory = lighter_factory
        self.symbol_ms = float(symbol_ms)
        self.repeats = int(repeats)
        self.pilot_symbols = int(pilot_symbols)
        self.lead_ms = float(lead_ms)
        self.rgb = tuple(int(round(c * level)) for c in color)
        self.counts = [int(n["count"]) for n in nodes]
        self.n = sum(self.counts)
        self.groups = 1 if self.loop else clamp_groups(groups, self.n)
        self.schedule = build_schedule(nodes, symbol_ms, repeats, pilot_symbols, 0.0, self.groups)
        self.book = make_codebook(self.schedule["group_size"])
        self.lighter = None
        self._stop = threading.Event()
        self._thread = None
        self._state = "idle"
        self._sym = -1
        self._errors = collections.deque(maxlen=20000)  # send-time error per symbol, ms (actual - scheduled)
        self._error = None
        self._pc0 = None
        self.total_symbols = self.groups * self.schedule["slot_symbols"]
        if self.loop:
            self.schedule["loop"] = True

    # -- symbol -> frame
    def _on_vector(self, k):
        P = self.schedule["symbols_per_repeat"]
        if self.groups == 1:
            if k < self.pilot_symbols:
                return np.full(self.n, 1 if k % 2 == 0 else 0, np.uint8)
            return self.book[:, (k - self.pilot_symbols) % P]
        G = self.groups
        g, w = divmod(k, self.schedule["slot_symbols"])
        on = np.zeros(self.n, np.uint8)
        if g >= G:
            return on
        cnt = len(range(g, self.n, G))
        if w < self.pilot_symbols:
            on[g::G] = 1 if w % 2 == 0 else 0
        else:
            on[g::G] = self.book[:cnt, (w - self.pilot_symbols) % P]
        return on

    def _send(self, on):
        L = self.lighter
        off = 0
        for ni, cnt in enumerate(self.counts):
            sel = np.nonzero(on[off:off + cnt])[0]
            off += cnt
            if len(self.counts) == 1:
                L.light_many(0, {int(i): self.rgb for i in sel})
                return
            if hasattr(L, "udp") and L.udp:
                frame = np.zeros((cnt, 3), np.uint8)
                frame[sel] = self.rgb
                L.udp[ni].send(frame)
            else:
                raise RuntimeError("multi-node blink mapping needs UDP mode")

    def _wait_until(self, target):
        while not self._stop.is_set():
            rem = target - time.perf_counter()
            if rem <= 0:
                return
            if rem > 0.004:
                self._stop.wait(rem - 0.003)
        return

    def _run(self):
        try:
            sym = self.symbol_ms / 1000.0
            self.lighter.all_off()
            pc0 = self._pc0
            ks = itertools.count() if self.loop else range(self.total_symbols)
            for k in ks:
                self._wait_until(pc0 + k * sym)
                if self._stop.is_set():
                    break
                self._send(self._on_vector(k))
                self._errors.append((time.perf_counter() - (pc0 + k * sym)) * 1000)
                self._sym = k
            else:
                self._wait_until(pc0 + self.total_symbols * sym)
            self.lighter.all_off()
            self._state = "stopped" if self._stop.is_set() else "done"
        except Exception as e:  # keep thread failure visible through status()
            self._error = str(e)
            self._state = "error"

    def start(self):
        if self._thread is not None:
            raise RuntimeError("already started")
        self.lighter = self.lighter_factory()
        pc_now, epoch_now = time.perf_counter(), time.time() * 1000.0
        self._pc0 = pc_now + self.lead_ms / 1000.0
        start_epoch = epoch_now + self.lead_ms
        self.schedule["t0_epoch_ms"] = start_epoch + self.pilot_symbols * self.symbol_ms
        self.schedule["t_start_epoch_ms"] = start_epoch
        self._state = "running"
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self.schedule

    def stop(self):
        self._stop.set()
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout=3)
        if self.lighter is not None:
            try:
                self.lighter.close()
            except Exception as e:
                print("blinkmap cleanup:", e)
            self.lighter = None
        if self._state == "running":
            self._state = "stopped"

    def status(self):
        err = self._errors
        return {"state": self._state, "symbol": self._sym,
                "symbols_total": self.total_symbols,
                "remaining_ms": max(0.0, (self._pc0 - time.perf_counter()) * 1000 +
                                    self.total_symbols * self.symbol_ms)
                if self._pc0 is not None and self._state == "running" and not self.loop else 0.0,
                "max_send_error_ms": max(err) if err else 0.0,
                "error": self._error, "loop": self.loop, "schedule": self.schedule}


# ---------------------------------------------------------------- decoder
def _window_means(ts, cs, starts, ends):
    """Mean of samples with ts in [start, end) for each window (NaN when empty)."""
    lo = np.searchsorted(ts, starts, "left")
    hi = np.searchsorted(ts, ends, "left")
    cnt = hi - lo
    out = np.full(len(starts), np.nan)
    ok = cnt > 0
    out[ok] = (cs[hi[ok]] - cs[lo[ok]]) / cnt[ok]
    return out


def decode_tracks(tracks, schedule, clock_offset_ms=0.0, frame_w=None, frame_h=None,
                  refine=True, min_range=5.0, min_conf=0.2, info=None, search_symbols=2.0):
    """Decode phone tracks into mapping rows.

    tracks: [{x, y, group (default 0), samples: [[t_ms, brightness], ...]}] with t_ms on the
    phone clock; server time = t_ms + clock_offset_ms.  A track of group g is only read in
    group g's slot.  Returns rows {node, index, x, y, peak, width, height, confidence, track}
    sorted by (node, index).  The clock offset is refined per group from the sync pattern, by
    searching +-search_symbols symbols (default 2.0) around the measured offset, which covers
    WLED/UDP latency, clock-sync error and a jittery frame timeline.
    `info` (dict) receives refine_ms (per group), counters, per-track status and per-group counts.
    """
    sym = schedule["symbol_ms"]
    P = schedule["symbols_per_repeat"]
    R = schedule["repeats"]
    n = schedule["n"]
    B = schedule["bits"]
    G = int(schedule.get("groups", 1))
    rep_off = np.arange(R)[:, None] * P * sym                        # (R,1)
    k = np.arange(P)[None, :]
    sym_start = {g: group_t0(schedule, g) + rep_off + k * sym for g in range(G)}   # (R,P) each
    a_off, b_off = 0.2 * sym, 0.85 * sym                              # sampling window in a symbol

    prep, tgroup = [], []
    for tr in tracks:
        g = int(tr.get("group", 0) or 0)
        tgroup.append(g)
        s = np.asarray(tr.get("samples") or [], dtype=float).reshape(-1, 2)
        if not 0 <= g < G or len(s) < R * P // 2:
            prep.append(None)
            continue
        s = s[np.argsort(s[:, 0])]
        ts = s[:, 0] + clock_offset_ms
        cs = np.concatenate([[0.0], np.cumsum(s[:, 1])])
        lo, hi = np.percentile(s[:, 1], [3, 97])
        prep.append((ts, cs, hi - lo))

    def sym_means(p, g, delta):
        ts, cs, _ = p
        st = (sym_start[g] + delta).ravel()
        return _window_means(ts, cs, st + a_off, st + b_off).reshape(R, P)

    # ---- clock refinement from the sync pattern, one offset per group
    refine_g = [0.0] * G
    if refine:
        deltas = np.arange(-search_symbols * sym, search_symbols * sym + 1e-6, sym / 25.0)
        found_any = []
        for g in range(G):
            score = np.zeros(len(deltas))
            for p, tg in zip(prep, tgroup):
                if p is None or tg != g or p[2] < min_range:
                    continue
                for di, d in enumerate(deltas):
                    S = sym_means(p, g, d)[:, :4]
                    v = (S[:, 0] + S[:, 1] - S[:, 2] - S[:, 3]) / (2 * p[2])
                    score[di] += max(0.0, float(np.nanmean(v))) if np.isfinite(v).any() else 0.0
            if score.max() > 0:
                pk = int(np.argmax(score))      # centre of the contiguous plateau around the peak
                lo_i = pk
                while lo_i - 1 >= 0 and score[lo_i - 1] >= 0.93 * score.max():
                    lo_i -= 1
                hi_i = pk
                while hi_i + 1 < len(score) and score[hi_i + 1] >= 0.93 * score.max():
                    hi_i += 1
                refine_g[g] = float(0.5 * (deltas[lo_i] + deltas[hi_i]))
                found_any.append(g)
            else:
                refine_g[g] = None
        med = float(np.median([refine_g[g] for g in found_any])) if found_any else 0.0
        refine_g = [med if v is None else v for v in refine_g]

    cands = {}
    stats = {"tracks": len(tracks), "no_signal": 0, "no_sync": 0, "weak": 0,
             "parity": 0, "range": 0, "dup": 0}
    status = ["no_signal"] * len(tracks)
    per_group = [{"tracks": 0, "decoded": 0} for _ in range(G)]
    for ti, (tr, p, g) in enumerate(zip(tracks, prep, tgroup)):
        if 0 <= g < G:
            per_group[g]["tracks"] += 1
        if p is None or p[2] < min_range:
            stats["no_signal"] += 1
            continue
        S = sym_means(p, g, refine_g[g])
        fin = np.isfinite(S)
        if fin.sum() < S.size * 0.5:
            stats["no_signal"] += 1
            continue
        lo, hi = float(np.nanmin(S)), float(np.nanmax(S))
        rng = hi - lo
        if rng < min_range:
            stats["no_signal"] += 1
            continue
        mid = 0.5 * (lo + hi)
        Sf = np.where(fin, S, mid)
        on = Sf[:, :2].mean(1)
        off = Sf[:, 2:4].mean(1)
        q = np.where((on > mid) & (off < mid), np.clip((on - off) / rng, 0, 1), 0.0)
        W = float(q.sum())
        if W < 0.5:
            stats["no_sync"] += 1
            status[ti] = "no_sync"
            continue
        dpairs = np.clip((Sf[:, 4::2] - Sf[:, 5::2]) / rng, -1, 1)    # (R, B+1)
        wts = np.clip(q, 0.4, 1.0)         # a repeat with a damaged sync symbol still votes, with less weight
        dbar = (wts[:, None] * dpairs).sum(0) / wts.sum()
        bits = (dbar > 0).astype(int)
        if bits.sum() % 2:
            stats["parity"] += 1
            status[ti] = "parity"
            continue
        mag = np.abs(dbar)
        if mag.mean() < 0.4 or mag.min() < 0.12:
            stats["weak"] += 1
            status[ti] = "weak"
            continue
        # per-bit vote across the repeats: a bit seen with the opposite sign in a minority of repeats is a
        # dropped / late symbol, not a different code; ambiguous pairs (|d| < 0.25) abstain
        dec = np.abs(dpairs) >= 0.25
        dec_n = dec.sum(0)
        agree_n = (dec & ((dpairs > 0) == (bits[None] > 0))).sum(0)
        if (dec_n < 1).any() or (agree_n / np.maximum(dec_n, 1)).min() < 0.6:
            stats["weak"] += 1
            status[ti] = "weak"
            continue
        agree_b = agree_n / np.maximum(dec_n, 1)
        v = 0
        for b in bits[:B]:
            v = (v << 1) | int(b)
        gi = (v - 1) * G + g                       # id inside the group -> global index
        if v < 1 or gi >= n:
            stats["range"] += 1
            status[ti] = "range"
            continue
        conf = float(mag.mean() * (0.5 + 0.5 * float(agree_b.mean() * dec_n.mean() / R)) * min(1.0, W / max(1, R - 1)))
        row = {"x": float(tr["x"]), "y": float(tr["y"]), "peak": rng, "confidence": conf, "track": ti}
        old = cands.get(gi)
        if old is not None:
            stats["dup"] += 1
            if (old["confidence"], old["peak"]) >= (conf, rng):
                status[ti] = "dup"
                continue
            status[old["track"]] = "dup"
        status[ti] = "ok"
        cands[gi] = row

    rows = []
    for gi in sorted(cands):
        c = cands[gi]
        node, idx = _global_to_node(schedule, gi)
        rows.append({"node": node, "index": idx, "x": c["x"], "y": c["y"],
                     "peak": c["peak"], "width": frame_w, "height": frame_h,
                     "confidence": c["confidence"], "track": c["track"], "global": gi})
    stats["low_conf"] = 0
    kept = []
    for r in rows:
        if r["confidence"] >= min_conf:
            kept.append(r)
            per_group[r["global"] % G]["decoded"] += 1
        else:
            status[r["track"]] = "low_conf"
            stats["low_conf"] += 1
    if info is not None:
        info.update(stats, refine_ms=refine_g[0] if G == 1 else refine_g, decoded=len(kept),
                    sync_found=len(tracks) - stats["no_signal"] - stats["no_sync"],
                    parity_fail=stats["parity"], dup_drops=stats["dup"],
                    low_contrast_drops=stats["no_signal"], groups=per_group,
                    refine_ms_groups=[round(v, 1) for v in refine_g], track_status=status)
    return kept


def window_schedule(schedule, tracks, clock_offset_ms=0.0, max_repeats=2):
    """Schedule for decoding one short window of a looping code (BlinkPlayer(loop=True)).

    Aligns t0 to the first whole code repeat that starts inside the time span covered by
    `tracks` (phone clock + clock_offset_ms) and sets repeats to the number of whole
    repeats that fit (1..max_repeats).  Returns None when no whole repeat fits."""
    lo, hi = None, None
    for tr in tracks:
        s = tr.get("samples") or []
        if len(s) < 2:
            continue
        a, b = float(s[0][0]), float(s[-1][0])
        lo = a if lo is None else max(lo, a)       # span covered by (almost) all tracks
        hi = b if hi is None else min(hi, b)
    if lo is None or hi is None:
        return None
    lo += clock_offset_ms
    hi += clock_offset_ms
    period = schedule["symbol_ms"] * schedule["symbols_per_repeat"]
    base = schedule["t0_epoch_ms"]
    k0 = math.ceil((lo - base) / period - 1e-9)
    fit = int(math.floor((hi - (base + k0 * period)) / period + 1e-9))
    if fit < 1:
        return None
    out = dict(schedule)
    out["t0_epoch_ms"] = base + k0 * period
    out["repeats"] = min(int(max_repeats), fit)
    return out


# ---------------------------------------------------------------- session glue
def server_time():
    """Endpoint body for GET api/blinkmap/time."""
    return {"t_ms": time.time() * 1000.0}


def write_rows_csv(rows, view, capture_dir, fw, fh):
    """captures/<view>.csv in the map_tree format.  Returns the path."""
    out = Path(capture_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{view}.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_HEADER)
        for r in rows:
            w.writerow([r["node"], r["index"], int(round(r["x"])), int(round(r["y"])),
                        f"{r['peak']:.1f}", int(fw or 0), int(fh or 0)])
    return path


def _imdecode(data):
    if not data:
        return None
    try:
        import cv2
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        return None


def draw_overlay(base_img, frame_w, frame_h, rows, failed, group_of_row=None):
    """BGR image: the dark frame (brightened) with decoded points labelled by global LED index
    (green) and candidates that failed to decode (orange, small).  base_img may be None."""
    import cv2
    if base_img is None:
        h = 1280
        w = max(1, int(round(h * (frame_w or 720) / float(frame_h or 1280))))
        img = np.zeros((h, w, 3), np.uint8)
    else:
        img = cv2.convertScaleAbs(base_img, alpha=2.2, beta=15)
    H, W = img.shape[:2]
    sx = W / float(frame_w or W)
    sy = H / float(frame_h or H)
    for x, y in failed:
        cv2.circle(img, (int(round(x * sx)), int(round(y * sy))), 3, (0, 140, 255), 1, cv2.LINE_AA)
    fs = max(0.3, min(0.5, W / 2400.0))
    for r in rows:
        p = (int(round(r["x"] * sx)), int(round(r["y"] * sy)))
        cv2.circle(img, p, 3, (64, 255, 64), -1, cv2.LINE_AA)
        cv2.putText(img, str(r.get("global", r["index"])), (p[0] + 4, p[1] - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
    return img


DEBUG_MAX_BYTES = 1_500_000


def _debug_tracks(tracks, status, track_index):
    """Tracks for the debug file, samples thinned until the JSON stays under ~1.5 MB."""
    out = []
    for i, t in enumerate(tracks):
        out.append({"x": round(float(t.get("x", 0)), 1), "y": round(float(t.get("y", 0)), 1),
                    "group": int(t.get("group", 0) or 0), "status": status[i] if i < len(status) else "?",
                    "index": track_index.get(i), "samples": t.get("samples") or []})
    stride = 1
    while True:
        thin = [dict(o, samples=[[int(round(a)), int(round(b))] for a, b in o["samples"][::stride]])
                for o in out]
        size = sum(len(json.dumps(o, separators=(",", ":"))) for o in thin)
        if size < 0.8 * DEBUG_MAX_BYTES or stride >= 64:
            return thin, stride
        stride += 1 if stride < 4 else stride // 2


class BlinkSession:
    """start(view)/finish(payload)/cancel() glue around BlinkPlayer for the web API."""

    def __init__(self, nodes, lighter_factory, **player_kw):
        self.nodes = nodes
        self.player = BlinkPlayer(nodes, lighter_factory, **player_kw)
        self.view = None
        self.closed = False
        self.pending = None          # decoded rows not saved (too few found), for "keep anyway"

    def start(self, view):
        self.view = view
        return self.player.start()

    def finish(self, payload, capture_dir, images=None, min_frac=MIN_SAVE_FRAC, keep=False):
        """payload: {view, tracks, frame_w, frame_h, clock_offset_ms, group_info?, client?}.
        images: {"frame": jpeg bytes, "dark": png bytes} (optional).
        Writes captures/<view>.csv in the map_tree format unless fewer than min_frac of the
        LEDs were decoded (and keep is false); then the previous csv is left alone.
        Always writes blink_<view>_debug.json, <view>_frame.jpg, <view>_dark.png and
        <view>_overlay.png.  Returns {found,total,saved,reason?,csv,rows,info,files}."""
        view = payload.get("view") or self.view
        fw, fh = payload.get("frame_w"), payload.get("frame_h")
        self.player.stop()
        info = {}
        tracks = payload.get("tracks") or []
        sch = self.player.schedule
        rows = decode_tracks(tracks, sch, payload.get("clock_offset_ms", 0.0), fw, fh, info=info)
        total = self.player.n
        out = Path(capture_dir)
        out.mkdir(parents=True, exist_ok=True)
        found = len(rows)
        saved, reason, path = True, None, out / f"{view}.csv"
        if found < min_frac * total and not keep:
            saved = False
            reason = (f"Only {found}/{total} found (need {int(round(min_frac * 100))}%); "
                      f"kept your previous scan" if path.exists() else
                      f"Only {found}/{total} found (need {int(round(min_frac * 100))}%); nothing saved")
            self.pending = {"rows": rows, "frame_w": fw, "frame_h": fh, "view": view}
        else:
            write_rows_csv(rows, view, out, fw, fh)
            self.pending = None
        files = {}
        images = images or {}
        try:
            if images.get("frame"):
                (out / f"{view}_frame.jpg").write_bytes(images["frame"])
                files["frame"] = f"{view}_frame.jpg"
            if images.get("dark"):
                (out / f"{view}_dark.png").write_bytes(images["dark"])
                files["dark"] = f"{view}_dark.png"
            base = _imdecode(images.get("dark")) if images.get("dark") else _imdecode(images.get("frame"))
            ok_tracks = {r["track"] for r in rows}
            failed = [(float(t["x"]), float(t["y"])) for i, t in enumerate(tracks) if i not in ok_tracks]
            import cv2
            ov = draw_overlay(base, fw, fh, rows, failed)
            ok, buf = cv2.imencode(".png", ov)
            if ok:
                (out / f"{view}_overlay.png").write_bytes(buf.tobytes())
                files["overlay"] = f"{view}_overlay.png"
        except Exception as e:                       # images are diagnostics only
            info["image_error"] = str(e)
        track_index = {r["track"]: r["global"] for r in rows}
        thin, stride = _debug_tracks(tracks, info.get("track_status", []), track_index)
        gi = payload.get("group_info") or []
        groups = []
        for g, d in enumerate(info.get("groups", [])):
            e = dict(d)
            e["group"] = g
            e["candidates"] = (gi[g].get("candidates") if g < len(gi) and isinstance(gi[g], dict) else None)
            e["refine_ms"] = (info["refine_ms_groups"][g] if g < len(info.get("refine_ms_groups", [])) else None)
            if g < len(gi) and isinstance(gi[g], dict):
                e["client"] = {k: v for k, v in gi[g].items() if k != "candidates"}
            groups.append(e)
        dec = {k: v for k, v in info.items() if k not in ("track_status", "groups", "refine_ms_groups")}
        debug = {"view": view, "saved_at": time.time(), "found": found, "total": total,
                 "saved": saved, "reason": reason, "min_frac": min_frac, "keep": bool(keep),
                 "frame_w": fw, "frame_h": fh,
                 "clock_offset_ms": payload.get("clock_offset_ms", 0.0),
                 "schedule": sch, "total_ms": total_ms(sch), "groups": groups, "decode": dec,
                 "client": payload.get("client"), "sample_stride": stride, "tracks": thin}
        dbg = out / f"blink_{view}_debug.json"
        try:
            dbg.write_text(json.dumps(debug, separators=(",", ":"), default=float))
            files["debug"] = dbg.name
        except OSError as e:
            info["debug_error"] = str(e)
        self.closed = True
        res = {"found": found, "total": total, "saved": saved, "csv": str(path) if saved else None,
               "rows": found, "info": {k: v for k, v in info.items() if k != "track_status"},
               "files": files}
        if reason:
            res["reason"] = reason
        return res

    def keep_pending(self, capture_dir):
        """Save the rows of the last unsaved decode ("Keep anyway")."""
        p = self.pending
        if not p:
            return None
        path = write_rows_csv(p["rows"], p["view"], capture_dir, p["frame_w"], p["frame_h"])
        self.pending = None
        return {"found": len(p["rows"]), "total": self.player.n, "saved": True, "csv": str(path),
                "view": p["view"]}

    def cancel(self):
        self.player.stop()
        self.closed = True
