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

Mono warm white only.  (A 3-bit-per-symbol R/G/B mode was left out: phone colour
separation is the weak point that made the spatial codes fail.)
"""

import collections
import csv
import itertools
import math
import threading
import time
from pathlib import Path

import numpy as np

SYNC = (1, 1, 0, 0)
WARM_RGB = (255, 147, 41)          # same warm white wled.rgb_to_rgbw maps onto the W LED
CSV_HEADER = ["node", "index", "x", "y", "peak", "width", "height"]


# ---------------------------------------------------------------- codebook
def code_bits(n):
    """Number of ID bits for n LEDs (values 1..n): ceil(log2(n+1))."""
    return max(1, int(n).bit_length())


def symbols_per_repeat(n):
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


def build_schedule(nodes, symbol_ms=100, repeats=3, pilot_symbols=10, t0_epoch_ms=0.0):
    """Schedule dict.  t0_epoch_ms = server epoch ms when repeat 0 of the code starts
    (the pilot occupies the pilot_symbols*symbol_ms before it)."""
    counts = [int(n["count"]) for n in nodes]
    n = sum(counts)
    return {"t0_epoch_ms": float(t0_epoch_ms), "symbol_ms": float(symbol_ms),
            "symbols_per_repeat": symbols_per_repeat(n), "repeats": int(repeats),
            "bits": code_bits(n), "n": n, "pilot_symbols": int(pilot_symbols),
            "nodes": [{"name": nd.get("name", str(i)), "count": counts[i]}
                      for i, nd in enumerate(nodes)]}


def total_ms(schedule):
    """Pilot + all repeats, in ms."""
    return schedule["symbol_ms"] * (schedule["pilot_symbols"] +
                                    schedule["repeats"] * schedule["symbols_per_repeat"])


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
                 pilot_symbols=10, lead_ms=900, level=0.55, color=WARM_RGB, loop=False):
        """loop=True: after the pilot, repeat the code until stop() (walk-around scan: the
        phone decodes short windows at any time).  `repeats` then only sets the schedule
        field; the loop period is symbols_per_repeat * symbol_ms from schedule t0_epoch_ms."""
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
        self.book = make_codebook(self.n)
        self.schedule = build_schedule(nodes, symbol_ms, repeats, pilot_symbols, 0.0)
        self.lighter = None
        self._stop = threading.Event()
        self._thread = None
        self._state = "idle"
        self._sym = -1
        self._errors = collections.deque(maxlen=20000)  # send-time error per symbol, ms (actual - scheduled)
        self._error = None
        self._pc0 = None
        self.total_symbols = (self.pilot_symbols +
                              self.repeats * self.schedule["symbols_per_repeat"])
        if self.loop:
            self.schedule["loop"] = True

    # -- symbol -> frame
    def _on_vector(self, k):
        if k < self.pilot_symbols:
            return np.full(self.n, 1 if k % 2 == 0 else 0, np.uint8)
        P = self.schedule["symbols_per_repeat"]
        return self.book[:, (k - self.pilot_symbols) % P]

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
                  refine=True, min_range=6.0, min_conf=0.35, info=None):
    """Decode phone tracks into mapping rows.

    tracks: [{x, y, samples: [[t_ms, brightness], ...]}] with t_ms on the phone clock;
    server time = t_ms + clock_offset_ms.  Returns rows
    {node, index, x, y, peak, width, height, confidence} sorted by (node, index).
    `info` (dict) receives refine_ms and counters.
    """
    sym = schedule["symbol_ms"]
    P = schedule["symbols_per_repeat"]
    R = schedule["repeats"]
    n = schedule["n"]
    B = schedule["bits"]
    t0 = schedule["t0_epoch_ms"]
    rep_start = t0 + np.arange(R)[:, None] * P * sym                 # (R,1)
    k = np.arange(P)[None, :]
    sym_start = (rep_start + k * sym)                                 # (R,P)
    a_off, b_off = 0.12 * sym, 0.92 * sym                             # sampling window in a symbol

    prep = []
    for tr in tracks:
        s = np.asarray(tr.get("samples") or [], dtype=float).reshape(-1, 2)
        if len(s) < R * P // 2:
            prep.append(None)
            continue
        s = s[np.argsort(s[:, 0])]
        ts = s[:, 0] + clock_offset_ms
        cs = np.concatenate([[0.0], np.cumsum(s[:, 1])])
        lo, hi = np.percentile(s[:, 1], [3, 97])
        prep.append((ts, cs, hi - lo))

    def sym_means(p, delta):
        ts, cs, _ = p
        st = (sym_start + delta).ravel()
        return _window_means(ts, cs, st + a_off, st + b_off).reshape(R, P)

    # ---- global clock refinement from the sync pattern
    refine_ms = 0.0
    if refine:
        deltas = np.arange(-1.2 * sym, 1.2 * sym + 1e-6, sym / 25.0)
        score = np.zeros(len(deltas))
        for p in prep:
            if p is None or p[2] < min_range:
                continue
            for di, d in enumerate(deltas):
                S = sym_means(p, d)[:, :4]
                v = (S[:, 0] + S[:, 1] - S[:, 2] - S[:, 3]) / (2 * p[2])
                score[di] += max(0.0, float(np.nanmean(v))) if np.isfinite(v).any() else 0.0
        if score.max() > 0:
            # centre of the contiguous plateau around the peak
            pk = int(np.argmax(score))
            lo_i = pk
            while lo_i - 1 >= 0 and score[lo_i - 1] >= 0.93 * score.max():
                lo_i -= 1
            hi_i = pk
            while hi_i + 1 < len(score) and score[hi_i + 1] >= 0.93 * score.max():
                hi_i += 1
            refine_ms = float(0.5 * (deltas[lo_i] + deltas[hi_i]))

    cands = {}
    stats = {"tracks": len(tracks), "no_signal": 0, "no_sync": 0, "weak": 0,
             "parity": 0, "range": 0, "dup": 0}
    for tr, p in zip(tracks, prep):
        if p is None or p[2] < min_range:
            stats["no_signal"] += 1
            continue
        S = sym_means(p, refine_ms)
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
            continue
        dpairs = np.clip((Sf[:, 4::2] - Sf[:, 5::2]) / rng, -1, 1)    # (R, B+1)
        dbar = (q[:, None] * dpairs).sum(0) / W
        bits = (dbar > 0).astype(int)
        if bits.sum() % 2:
            stats["parity"] += 1
            continue
        mag = np.abs(dbar)
        if mag.mean() < 0.4 or mag.min() < 0.12:
            stats["weak"] += 1
            continue
        agree = [(dpairs[r] > 0).astype(int) for r in range(R) if q[r] >= 0.5]
        agree = [float(np.all(a == bits)) for a in agree]
        if not agree or max(agree) < 1.0:
            stats["weak"] += 1
            continue
        v = 0
        for b in bits[:B]:
            v = (v << 1) | int(b)
        if not 1 <= v <= n:
            stats["range"] += 1
            continue
        conf = float(mag.mean() * (sum(agree) / len(agree)) * min(1.0, W / max(1, R - 1)))
        row = {"x": float(tr["x"]), "y": float(tr["y"]), "peak": rng, "confidence": conf}
        g = v - 1
        old = cands.get(g)
        if old is not None:
            stats["dup"] += 1
            if (old["confidence"], old["peak"]) >= (conf, rng):
                continue
        cands[g] = row

    rows = []
    for g in sorted(cands):
        c = cands[g]
        node, idx = _global_to_node(schedule, g)
        rows.append({"node": node, "index": idx, "x": c["x"], "y": c["y"],
                     "peak": c["peak"], "width": frame_w, "height": frame_h,
                     "confidence": c["confidence"]})
    if info is not None:
        info.update(stats, refine_ms=refine_ms, decoded=len(rows))
    rows = [r for r in rows if r["confidence"] >= min_conf]
    return rows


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


class BlinkSession:
    """start(view)/finish(payload)/cancel() glue around BlinkPlayer for the web API."""

    def __init__(self, nodes, lighter_factory, **player_kw):
        self.nodes = nodes
        self.player = BlinkPlayer(nodes, lighter_factory, **player_kw)
        self.view = None
        self.closed = False

    def start(self, view):
        self.view = view
        return self.player.start()

    def finish(self, payload, capture_dir):
        """payload: {view, tracks, frame_w, frame_h, clock_offset_ms}.  Writes
        captures/<view>.csv in the map_tree format.  Returns {found,total,csv,rows}."""
        view = payload.get("view") or self.view
        fw, fh = payload.get("frame_w"), payload.get("frame_h")
        self.player.stop()
        info = {}
        rows = decode_tracks(payload.get("tracks") or [], self.player.schedule,
                             payload.get("clock_offset_ms", 0.0), fw, fh, info=info)
        out = Path(capture_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{view}.csv"
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(CSV_HEADER)
            for r in rows:
                w.writerow([r["node"], r["index"], int(round(r["x"])), int(round(r["y"])),
                            f"{r['peak']:.1f}", int(fw or 0), int(fh or 0)])
        self.closed = True
        return {"found": len(rows), "total": self.player.n, "csv": str(path),
                "rows": len(rows), "info": info}

    def cancel(self):
        self.player.stop()
        self.closed = True
