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
import uuid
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
    """Server epoch ms at which repeat 0 of group g's code starts.  A group that was replayed
    (BlinkPlayer.replay_group) carries its own start in schedule["group_t0_override"] {g: epoch ms}."""
    ov = schedule.get("group_t0_override") or {}
    if g in ov:
        return float(ov[g])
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


# ---------------------------------------------------------------- send-log registry
SEND_LOG_KEEP = 5                    # sessions whose send log stays available (recordings.finish fetches it)
LOOP_LOG_CAP = 60000                 # loop-mode (walk-around) frames logged per player
_SESSIONS = collections.OrderedDict()   # session_id -> BlinkSession, newest last
_SESSIONS_LOCK = threading.Lock()


def register_session(session):
    with _SESSIONS_LOCK:
        _SESSIONS.pop(session.session_id, None)
        _SESSIONS[session.session_id] = session
        while len(_SESSIONS) > SEND_LOG_KEEP:
            _SESSIONS.popitem(last=False)


def get_send_log(session_id):
    """send_log() dict of a recent session (last SEND_LOG_KEEP), or None."""
    with _SESSIONS_LOCK:
        s = _SESSIONS.get(str(session_id))
    return s.send_log() if s is not None else None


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
        self.replays = []                               # [{group, t_start_epoch_ms, t0_epoch_ms}] slots played again
        self._replay_end = None                         # perf_counter end of the running replay slot
        self.total_symbols = self.groups * self.schedule["slot_symbols"]
        if self.loop:
            self.schedule["loop"] = True
        # send log: preallocated rows [epoch_ms, k, err_ms, replay_no]; k = global symbol index, -1 = all-off
        cap = (LOOP_LOG_CAP if self.loop else self.total_symbols) + 4
        self._log = np.zeros((cap, 4), np.float64)
        self._log_n = 0
        self._log_cap = cap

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

    def _rec(self, k, err_ms, replay=0):
        """Log one sent frame (called right after the UDP send; no allocation, no I/O)."""
        n = self._log_n
        if n < self._log_cap:
            row = self._log[n]
            row[0] = time.time() * 1000.0
            row[1] = k
            row[2] = err_ms
            row[3] = replay
            self._log_n = n + 1

    def send_log(self):
        """{session fields, frames: [[epoch_ms, group, slot_symbol_index, repeat, kind], ...], jitter_ms}.
        slot_symbol_index counts symbols inside the group's slot (pilot first); repeat is the code repeat
        (0-based; -1 for pilot/off); kind is pilot|code|off (off: group/slot index/repeat are -1).
        replays[i] frames carry a 6th element: the replay number (0 = first pass)."""
        n = self._log_n
        rows = self._log[:n].tolist()
        slot, pil, P, G = self.schedule["slot_symbols"], self.pilot_symbols, self.schedule["symbols_per_repeat"], self.groups
        frames, errs = [], []
        for t, k, err, rp in rows:
            k = int(k)
            if k < 0:
                fr = [t, -1, -1, -1, "off"]
            else:
                g, w = (0, k) if (G == 1) else divmod(k, slot)
                if w < pil:
                    fr = [t, g, w, -1, "pilot"]
                else:
                    fr = [t, g, w, (w - pil) // P, "code"]
                errs.append(err)
            if rp:
                fr.append(int(rp))
            frames.append(fr)
        if errs:
            a = np.asarray(errs)
            jit = {"n": len(errs), "mean": float(a.mean()), "max": float(a.max()), "min": float(a.min()),
                   "p95": float(np.percentile(a, 95)), "std": float(a.std())}
        else:
            jit = {"n": 0, "mean": 0.0, "max": 0.0, "min": 0.0, "p95": 0.0, "std": 0.0}
        return {"symbol_ms": self.symbol_ms, "groups": G, "pilot_symbols": pil, "repeats": self.repeats,
                "loop": self.loop, "schedule": dict(self.schedule), "replays": list(self.replays),
                "frames": frames, "jitter_ms": jit, "truncated": n >= self._log_cap,
                "columns": ["epoch_ms", "group", "slot_symbol_index", "repeat", "kind"]}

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
            self._rec(-1, 0.0)
            pc0 = self._pc0
            ks = itertools.count() if self.loop else range(self.total_symbols)
            for k in ks:
                self._wait_until(pc0 + k * sym)
                if self._stop.is_set():
                    break
                self._send(self._on_vector(k))
                err = (time.perf_counter() - (pc0 + k * sym)) * 1000
                self._rec(k, err)
                self._errors.append(err)
                self._sym = k
            else:
                self._wait_until(pc0 + self.total_symbols * sym)
            self.lighter.all_off()
            self._rec(-1, 0.0)
            self._state = "stopped" if self._stop.is_set() else "done"
        except Exception as e:  # keep thread failure visible through status()
            self._error = str(e)
            self._state = "error"

    def _run_slot(self, g, pc0, rp=1):
        """Play group g's slot (pilot + repeats of its code) once, starting at perf_counter pc0."""
        try:
            sym = self.symbol_ms / 1000.0
            slot = self.schedule["slot_symbols"]
            self.lighter.all_off()
            self._rec(-1, 0.0, rp)
            for w in range(slot):
                self._wait_until(pc0 + w * sym)
                if self._stop.is_set():
                    break
                self._send(self._on_vector(g * slot + w))
                err = (time.perf_counter() - (pc0 + w * sym)) * 1000
                self._rec(g * slot + w, err, rp)
                self._errors.append(err)
                self._sym = g * slot + w
            else:
                self._wait_until(pc0 + slot * sym)
            self.lighter.all_off()
            self._rec(-1, 0.0, rp)
            self._state = "stopped" if self._stop.is_set() else "done"
        except Exception as e:
            self._error = str(e)
            self._state = "error"

    def replay_group(self, g, max_per_group=2):
        """Play just group g's slot again (the phone was shaken during the first pass).  Returns
        {group, t_start_epoch_ms, t0_epoch_ms, symbol_ms, slot_symbols, replay}: the slot starts lead_ms
        from now, its code at t0_epoch_ms.  The main schedule (decoder timing of the other groups) is unchanged."""
        if self.loop or self.lighter is None or self._thread is None:
            raise RuntimeError("no running blink scan to replay")
        g = int(g)
        if not 0 <= g < self.groups:
            raise ValueError(f"group must be 0..{self.groups - 1}")
        if sum(1 for r in self.replays if r["group"] == g) >= max_per_group:
            raise RuntimeError(f"group {g} was already replayed {max_per_group} times")
        old = self._thread
        if old.is_alive():                               # the first pass is only just ending
            old.join(timeout=5)
            if old.is_alive():
                raise RuntimeError("the first pass is still running")
        if self._stop.is_set():
            raise RuntimeError("scan was stopped")
        pc_now, epoch_now = time.perf_counter(), time.time() * 1000.0
        pc0 = pc_now + self.lead_ms / 1000.0
        start_epoch = epoch_now + self.lead_ms
        info = {"group": g, "t_start_epoch_ms": start_epoch,
                "t0_epoch_ms": start_epoch + self.pilot_symbols * self.symbol_ms,
                "symbol_ms": self.symbol_ms, "slot_symbols": self.schedule["slot_symbols"],
                "replay": len(self.replays) + 1}
        self.replays.append(dict(info))
        self._pc0 = pc0
        self._replay_end = pc0 + self.schedule["slot_symbols"] * self.symbol_ms / 1000.0
        self._state = "running"
        extra = self.schedule["slot_symbols"] + 4          # grow the preallocated send log (thread not running now)
        self._log = np.concatenate([self._log, np.zeros((extra, 4), np.float64)])
        self._log_cap = len(self._log)
        self._thread = threading.Thread(target=self._run_slot, args=(g, pc0, info["replay"]), daemon=True)
        self._thread.start()
        return info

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
                "remaining_ms": max(0.0, ((self._replay_end - time.perf_counter()) * 1000 if self._replay_end
                                          else (self._pc0 - time.perf_counter()) * 1000 + self.total_symbols * self.symbol_ms))
                if self._pc0 is not None and self._state == "running" and not self.loop else 0.0,
                "replays": len(self.replays),
                "max_send_error_ms": max(err) if err else 0.0,
                "error": self._error, "loop": self.loop, "schedule": self.schedule}


# ---------------------------------------------------------------- decoder
# Safety rules (a wrong ID puts a bulb in the wrong place, which is worse than a miss):
#   * samples are [t_ms, v] or [t_ms, v, w], w in 0..1 (0 invalid frame, 0.5 gyro-only, 1 image-locked)
#   * a symbol with too little valid weight abstains
#   * a bit is accepted only when >= 2 repeats vote for it with margin >= VOTE_MARGIN and none votes
#     strongly (>= STRONG_AGAINST) against it; the bit margin must be >= MIN_BIT_MARGIN
#   * the final word must pass parity, be in range / in its group, and re-match the code template in
#     >= 2 repeats (symbol level); repeats with steps / level drift (disc slipping) do not count
#   * a track carries a 0..1 confidence; below min_conf it is dropped
#   * the same ID decoded twice: close -> keep the more confident one; far apart -> drop both
VOTE_MARGIN = 0.15
STRONG_AGAINST = 0.80
MIN_BIT_MARGIN = 0.18
MIN_SYM_WEIGHT = 0.9          # valid-frame weight a symbol window needs (capped by what the frame rate offers)
SINGLE_MARGIN = 0.6           # a lone vote (the other repeats' symbol was dropped for everybody) needs this margin
MIN_SYNC_Q = 0.25
BAD_SYMBOL = 0.5              # symbol mean farther than this x contrast from its expected level = mismatch
GOOD_REPEAT = 0.15            # a repeat is consistent when at most this fraction of its symbols mismatch
MAX_LEVEL_RATIO = 1.8         # ON level may not change more than this between consistent repeats
MIN_CONF = 0.35
DUP_PX = 6.0                  # same ID decoded at positions farther apart than this (at 1920 px) is a conflict
SAME_SPOT_PX = 1.0            # different IDs decoded at one spot by different passes of a group: conflict


def parse_samples(raw):
    """-> (t, v, w) float arrays sorted by t.  Accepts [[t, v], ...], [[t, v, w], ...] or a mix;
    w defaults to 1, is clipped to 0..1, and non-finite w / v mean w = 0 (frame missing)."""
    empty = (np.zeros(0), np.zeros(0), np.zeros(0))
    if raw is None or len(raw) == 0:
        return empty
    try:
        a = np.asarray(raw, dtype=float)
        if a.ndim != 2 or a.shape[1] < 2:
            raise ValueError
    except (ValueError, TypeError):
        rows = []
        for s in raw:
            try:
                rows.append((float(s[0]), float(s[1]), float(s[2]) if len(s) > 2 and s[2] is not None else 1.0))
            except (TypeError, ValueError, IndexError):
                continue
        a = np.array(rows, dtype=float).reshape(-1, 3)
    if a.shape[1] == 2:
        a = np.column_stack([a, np.ones(len(a))])
    a = a[:, :3]
    a = a[np.isfinite(a[:, 0])]
    if not len(a):
        return empty
    a = a[np.argsort(a[:, 0], kind="stable")]
    t, v, w = a[:, 0], a[:, 1], a[:, 2]
    w = np.where(np.isfinite(w) & np.isfinite(v), np.clip(w, 0.0, 1.0), 0.0)
    return t, np.where(np.isfinite(v), v, 0.0), w


def code_row(v, B):
    """Expected symbols (1 = ON) of one repeat for value v (>=1) with B id bits."""
    bits = [(v >> (B - 1 - k)) & 1 for k in range(B)]
    bits.append(sum(bits) & 1)
    row = list(SYNC)
    for b in bits:
        row += [b, 1 - b]
    return np.array(row, np.uint8)


def _weighted_windows(ts, cw, cwv, starts, ends):
    """(sum of weights, weighted mean) of the samples with ts in [start, end) for each window."""
    lo = np.searchsorted(ts, starts, "left")
    hi = np.searchsorted(ts, ends, "left")
    sw = cw[hi] - cw[lo]
    mean = np.full(len(starts), np.nan)
    ok = sw > 1e-9
    mean[ok] = (cwv[hi[ok]] - cwv[lo[ok]]) / sw[ok]
    return sw, mean


def _row_nanmean(a):
    ok = np.isfinite(a)
    return np.where(ok.any(1), np.where(ok, a, 0.0).sum(1) / np.maximum(1, ok.sum(1)), np.nan)


def _read_bits(m, avail, elig, min_votes, dead=None):
    """Per-bit repeat vote.  m (R,nb) pair margins, avail (R,nb) 1 / .5 / 0, elig (R,) bool.
    -> dict(bits, margin (nb), agree (nb), votes (nb)) or the failure name 'weak'."""
    R, nb = m.shape
    e = elig[:, None] & (avail > 0)
    if dead is not None:                  # symbols dropped for everybody are no evidence: neither for nor against
        e = e & ~dead
    thr = np.where(avail >= 1, VOTE_MARGIN, 0.67 * VOTE_MARGIN)
    against = np.where(avail >= 1, STRONG_AGAINST, 9.0)       # a half pair (one symbol missing) never vetoes a bit alone
    pos, neg = e & (m >= thr), e & (m <= -thr)
    spos, sneg = e & (m >= against), e & (m <= -against)
    n1, n0 = pos.sum(0), neg.sum(0)
    bits = (n1 > n0).astype(int)
    sup = np.maximum(n1, n0)
    opp_strong = np.where(bits > 0, sneg.sum(0), spos.sum(0))
    need = np.full(nb, min_votes)
    if dead is not None:                  # fewer live observations than min_votes: all of them must vote, strongly
        need = np.minimum(need, np.maximum(1, e.sum(0)))
        lone = need < min_votes
        if lone.any():
            vm = (np.abs(m) * np.where(bits[None] > 0, pos, neg)).max(0)
            if (vm[lone] < SINGLE_MARGIN).any():
                return "weak"
    if (sup < need).any() or (n1 == n0).any() or (opp_strong > 0).any():
        return "weak"
    agree_mask = np.where(bits[None] > 0, pos, neg)
    margin = (np.abs(m) * agree_mask).sum(0) / np.maximum(1, agree_mask.sum(0))
    if margin.min() < MIN_BIT_MARGIN:
        return "weak"
    other = np.where(bits[None] > 0, neg, pos).sum(0)
    return {"bits": bits, "margin": margin, "agree": sup / (sup + other), "votes": sup}


def decode_tracks(tracks, schedule, clock_offset_ms=0.0, frame_w=None, frame_h=None,
                  refine=True, min_range=5.0, min_conf=MIN_CONF, info=None, search_symbols=2.0,
                  slip_rescue=False):
    """Decode phone tracks into mapping rows (safe: abstain rather than guess).

    tracks: [{x, y, group (default 0), t0_ms (optional), samples: [[t_ms, brightness(, weight)], ...]}] with
    t_ms on the phone clock; server time = t_ms + clock_offset_ms.  weight 0..1 (0 invalid frame, 0.5
    gyro-only predicted, 1 image-locked; default 1).  A track of group g is only read in group g's slot;
    t0_ms (server epoch ms of repeat 0) lets a track come from a replayed pass of the group while the
    other tracks of that group come from the original pass (both are merged, see the duplicate rules).
    Returns rows {node, index, x, y, peak, width, height, confidence, track, global, ...} sorted by
    (node, index).  The clock offset is refined per slot from the sync pattern, by searching
    +-search_symbols symbols around the measured offset.
    slip_rescue: accept a track with one disc-slip repeat when two other repeats form a verified word.
    `info` (dict) receives refine_ms (per group), counters, per-track status and per-group counts.
    """
    sym = schedule["symbol_ms"]
    P = schedule["symbols_per_repeat"]
    R = schedule["repeats"]
    n = schedule["n"]
    B = schedule["bits"]
    G = int(schedule.get("groups", 1))
    min_votes = min(2, R)
    rep_off = np.arange(R)[:, None] * P * sym                        # (R,1)
    k = np.arange(P)[None, :]
    a_off, b_off = 0.2 * sym, 0.85 * sym                              # sampling window in a symbol

    def t0_of(g, tr):
        v = tr.get("t0_ms")
        try:
            return float(v) if v is not None and math.isfinite(float(v)) else None
        except (TypeError, ValueError):
            return None

    starts = {}

    def slot_starts(key):
        if key not in starts:
            g, t0 = key
            base = group_t0(schedule, g) if t0 is None else t0
            starts[key] = base + rep_off + k * sym
        return starts[key]

    prep, tgroup, tkey = [], [], []
    for tr in tracks:
        try:
            g = int(tr.get("group", 0) or 0)
        except (TypeError, ValueError):
            g = -1
        tgroup.append(g)
        key = (g, t0_of(g, tr))
        tkey.append(key)
        ts, vs, ws = parse_samples(tr.get("samples"))
        if not 0 <= g < G or ws.sum() < R * P // 2:
            prep.append(None)
            continue
        ts = ts + clock_offset_ms
        cw = np.concatenate([[0.0], np.cumsum(ws)])
        cwv = np.concatenate([[0.0], np.cumsum(ws * vs)])
        good = ws >= 0.5
        vv = vs[good] if good.sum() >= 8 else vs[ws > 0]
        lo, hi = np.percentile(vv, [3, 97]) if len(vv) else (0.0, 0.0)
        dt = float(np.median(np.diff(ts))) if len(ts) > 2 else 33.0
        exp_n = max(0.5, (b_off - a_off) / max(dt, 1.0))              # samples a symbol window should hold
        prep.append((ts, cw, cwv, hi - lo, exp_n))

    def sym_stats(p, key, delta, cols=None):
        """(S, F): weighted symbol means (NaN = abstain) and valid-weight fraction, (R, P) or (R, len(cols))."""
        ts, cw, cwv, _, exp_n = p
        st = slot_starts(key) + delta
        if cols is not None:
            st = st[:, cols]
        shp = st.shape
        sw, mean = _weighted_windows(ts, cw, cwv, st.ravel() + a_off, st.ravel() + b_off)
        need = max(0.3, min(MIN_SYM_WEIGHT, 0.5 * exp_n))
        mean = np.where(sw >= need, mean, np.nan)
        return mean.reshape(shp), np.clip(sw / exp_n, 0, 1).reshape(shp)

    # ---- clock refinement from the sync pattern, one offset per slot (group, replay start)
    keys = sorted({kk for p, kk in zip(prep, tkey) if p is not None}, key=lambda z: (z[0], z[1] is not None, z[1] or 0))
    refine_k = {}
    if refine:
        deltas = np.arange(-search_symbols * sym, search_symbols * sym + 1e-6, sym / 25.0)
        for key in keys:
            score = np.zeros(len(deltas))
            for p, kk in zip(prep, tkey):
                if p is None or kk != key or p[3] < min_range:
                    continue
                for di, d in enumerate(deltas):
                    S = sym_stats(p, key, d, cols=slice(0, 4))[0]
                    v = (S[:, 0] + S[:, 1] - S[:, 2] - S[:, 3]) / (2 * p[3])
                    score[di] += max(0.0, float(np.nanmean(v))) if np.isfinite(v).any() else 0.0
            if score.max() > 0:
                pk = int(np.argmax(score))      # centre of the contiguous plateau around the peak
                lo_i = pk
                while lo_i - 1 >= 0 and score[lo_i - 1] >= 0.93 * score.max():
                    lo_i -= 1
                hi_i = pk
                while hi_i + 1 < len(score) and score[hi_i + 1] >= 0.93 * score.max():
                    hi_i += 1
                refine_k[key] = float(0.5 * (deltas[lo_i] + deltas[hi_i]))
        found = [refine_k[kk] for kk in keys if kk in refine_k]
        med = float(np.median(found)) if found else 0.0
        for key in keys:
            refine_k.setdefault(key, med)
    refine_g = [refine_k.get((g, None), refine_k.get(next((kk for kk in refine_k if kk[0] == g), None), 0.0))
                if refine_k else 0.0 for g in range(G)]
    if refine and refine_k:
        med = float(np.median(list(refine_k.values())))
        refine_g = [refine_k.get((g, None), next((v for kk, v in refine_k.items() if kk[0] == g), med))
                    for g in range(G)]

    cands = {}
    stats = {"tracks": len(tracks), "no_signal": 0, "no_sync": 0, "weak": 0, "parity": 0, "range": 0,
             "dup": 0, "inconsistent": 0, "dup_conflict": 0}
    status = ["no_signal"] * len(tracks)
    per_group = [{"tracks": 0, "decoded": 0} for _ in range(G)]
    allc = []                                                       # every accepted decode (before duplicate rules)

    def verify(S, F, v, elig, mid_r, C):
        """Re-match the code template for word v.  -> per-repeat mismatch fraction, levels, sigma, wfrac."""
        E = code_row(v, B).astype(bool)[None].repeat(R, 0)
        fin = np.isfinite(S)
        L1 = np.full(R, np.nan)
        L0 = np.full(R, np.nan)
        for r in range(R):
            a, b = S[r][E[r] & fin[r]], S[r][~E[r] & fin[r]]
            if len(a):
                L1[r] = np.median(a)
            if len(b):
                L0[r] = np.median(b)
        on_l = np.nanmedian(L1[elig]) if np.isfinite(L1[elig]).any() else np.nan
        off_l = np.nanmedian(L0[elig]) if np.isfinite(L0[elig]).any() else np.nan
        L1 = np.where(np.isfinite(L1), L1, on_l)
        L0 = np.where(np.isfinite(L0), L0, off_l)
        lvl = np.where(E, L1[:, None], L0[:, None])
        dev = S - lvl
        bad = fin & (np.abs(dev) > BAD_SYMBOL * C)
        nf = np.maximum(1, fin.sum(1))
        err = np.where(fin.sum(1) >= 0.5 * P, bad.sum(1) / nf, 1.0)
        return err, L1, L0, dev, fin

    pre = {}
    for ti, (tr, p, g) in enumerate(zip(tracks, prep, tgroup)):
        if 0 <= g < G:
            per_group[g]["tracks"] += 1
        if p is None or p[3] < min_range:
            stats["no_signal"] += 1
            continue
        key = tkey[ti]
        S, F = sym_stats(p, key, refine_k.get(key, 0.0) if refine else 0.0)
        fin = np.isfinite(S)
        if fin.sum() < S.size * 0.5:
            stats["no_signal"] += 1
            continue
        lo, hi = np.percentile(S[fin], [5, 95])
        rng = hi - lo
        if rng < min_range:
            stats["no_signal"] += 1
            continue
        # per-repeat sync quality
        on_r, off_r = _row_nanmean(S[:, :2]), _row_nanmean(S[:, 2:4])
        mid_g = 0.5 * (lo + hi)
        q = np.where(np.isfinite(on_r) & np.isfinite(off_r) & (on_r > mid_g) & (off_r < mid_g),
                     np.clip((on_r - off_r) / rng, 0, 1), 0.0)
        sync_ok = q >= MIN_SYNC_Q                  # repeats whose sync pattern is intact (levels / contrast come from these)
        with np.errstate(all="ignore"):
            spread = np.array([np.ptp(S[r][fin[r]]) if fin[r].sum() >= 4 else 0.0 for r in range(R)])
        elig = np.ones(R, bool)                    # every repeat may vote: the template re-match below is the alignment check
        if sync_ok.sum() < 1 or (sync_ok.sum() < min_votes and q.sum() < 0.5):
            stats["no_sync"] += 1
            status[ti] = "no_sync"
            continue
        C = float(np.median((on_r - off_r)[sync_ok]))
        # a repeat with no signal at all (occluded) or mostly missing frames abstains: that is a gap, not a slip
        elig = (spread >= 0.35 * C) & (fin.sum(1) >= 0.5 * P)
        mid_r = np.where(sync_ok, 0.5 * (on_r + off_r), float(np.median((0.5 * (on_r + off_r))[sync_ok])))
        mid_r = np.where(np.isfinite(mid_r), mid_r, mid_g)
        # Manchester pair margins.  A pair with a single missing symbol is read against the mid level
        # (half the margin); one with both missing carries no vote.
        fa, fb = fin[:, 4::2], fin[:, 5::2]
        avail = np.where(fa & fb, 1.0, np.where(fa | fb, 0.5, 0.0))
        A = np.where(fa, S[:, 4::2], mid_r[:, None])
        Bm = np.where(fb, S[:, 5::2], mid_r[:, None])
        m = np.where(avail > 0, np.clip((A - Bm) / C, -1.5, 1.5), 0.0)
        pre[ti] = (S, F, rng, C, elig, m, avail, mid_r)

    # a pair that reads neutral on >= 8 % (and >= 3) of a slot's LEDs (the ones whose bit needed the dropped frame) was
    # dropped / coalesced on the strip for everybody: no evidence either way
    dead_of = {}
    for key in keys:
        ms = [pre[ti][5] for ti in pre if tkey[ti] == key]
        if len(ms) >= 6:
            neutral = np.abs(np.array(ms)) < 0.12
            dead_of[key] = (neutral.sum(0) >= 3) & (neutral.mean(0) >= 0.08)
    for ti, (S, F, rng, C, elig, m, avail, mid_r) in pre.items():
        tr, g, key = tracks[ti], tgroup[ti], tkey[ti]
        dead = dead_of.get(key)

        def attempt(el):
            rd = _read_bits(m, avail, el, min_votes, dead)
            if rd == "weak":
                return "weak", None
            bits = rd["bits"]
            if bits.sum() % 2:
                return "parity", rd
            v = 0
            for b in bits[:B]:
                v = (v << 1) | int(b)
            gi = (v - 1) * G + g
            if v < 1 or gi >= n or gi % G != g or (1 << B) <= v:      # id must map to an LED of this group
                return "range", rd
            err, L1, L0, dev, finv = verify(S, F, v, el, mid_r, C)
            good = el & (err <= GOOD_REPEAT)
            rd = dict(rd, v=v, gi=gi, err=err, good=good, L1=L1, L0=L0, dev=dev, finv=finv)
            return "ok", rd

        st_, rd = attempt(elig)
        used_rescue = False
        if st_ == "weak" and slip_rescue and elig.sum() > min_votes:
            res = []
            for r in np.nonzero(elig)[0]:
                el = elig.copy()
                el[r] = False
                s2, d2 = attempt(el)
                if s2 == "ok" and d2["good"].sum() >= min_votes and not (elig & (d2["err"] <= GOOD_REPEAT))[r]:
                    res.append(d2)
            if res and len({d["v"] for d in res}) == 1:
                st_, rd, used_rescue = "ok", res[0], True
        if st_ != "ok":
            stats[st_] += 1
            status[ti] = st_
            continue
        good = rd["good"]
        if good.sum() < min_votes:
            stats["inconsistent"] += 1
            status[ti] = "inconsistent"
            continue
        bad_elig = elig & ~good
        if bad_elig.any() and not (slip_rescue or used_rescue):
            stats["inconsistent"] += 1                          # a repeat with steps / drift: disc slipped
            status[ti] = "inconsistent"
            continue
        gl1 = rd["L1"][good]
        if np.isfinite(gl1).all() and gl1.min() > 0 and (gl1.max() - rd["L0"][good].min()) > 0 and \
                (gl1.max() - rd["L0"][good].mean()) / max(1e-6, gl1.min() - rd["L0"][good].mean()) > MAX_LEVEL_RATIO:
            stats["inconsistent"] += 1                          # level drift beyond blinking
            status[ti] = "inconsistent"
            continue
        # confidence 0..1: bit margins, repeat agreement, valid weight, contrast, good repeats
        marg = min(1.0, 0.5 * float(rd["margin"].mean()) + 0.5 * float(rd["margin"].min()))
        agree = float(rd["agree"].mean())
        gmask = good[:, None] & rd["finv"]
        wfrac = float(F[gmask].mean()) if gmask.any() else 0.0
        sig = max(0.5, 1.4826 * float(np.median(np.abs(rd["dev"][gmask])))) if gmask.any() else 99.0
        cq = float(np.clip(C / sig / 8.0, 0, 1))
        gf = float(good.sum()) / R
        conf = marg * (0.4 + 0.6 * agree) * (0.5 + 0.5 * wfrac) * (0.4 + 0.6 * cq) * (0.4 + 0.6 * gf)
        if bad_elig.any():
            conf *= 0.7
        allc.append({"gi": rd["gi"], "x": float(tr["x"]), "y": float(tr["y"]), "peak": float(rng),
                     "confidence": float(conf), "track": ti, "key": key, "margin": marg, "agree": agree,
                     "valid_frac": wfrac, "contrast": C, "good_repeats": int(good.sum())})

    # ---- spatial sanity: duplicates of one ID, and different IDs claiming one spot from different passes
    scale = max(float(frame_w or 0), float(frame_h or 0), 1.0) / 1920.0 if (frame_w or frame_h) else 1.0
    dup_px, spot_px = DUP_PX * max(0.25, scale), SAME_SPOT_PX * max(0.25, scale)
    dead = set()
    byid = collections.defaultdict(list)
    for c in allc:
        byid[c["gi"]].append(c)
    for gi, lst in byid.items():
        if len(lst) < 2:
            continue
        stats["dup"] += len(lst) - 1
        far = any(math.hypot(a["x"] - b["x"], a["y"] - b["y"]) > dup_px for a in lst for b in lst if a is not b)
        if far:
            stats["dup_conflict"] += len(lst)
            for c in lst:
                dead.add(c["track"])
                status[c["track"]] = "dup_conflict"
            continue
        best = max(lst, key=lambda c: (c["confidence"], c["peak"]))
        for c in lst:
            if c is not best:
                dead.add(c["track"])
                status[c["track"]] = "dup"
    alive = [c for c in allc if c["track"] not in dead]
    for i, a in enumerate(alive):
        for b in alive[i + 1:]:
            if a["gi"] != b["gi"] and a["key"] != b["key"] and a["gi"] % G == b["gi"] % G and \
                    math.hypot(a["x"] - b["x"], a["y"] - b["y"]) <= spot_px:
                for c in (a, b):
                    if c["track"] not in dead:
                        dead.add(c["track"])
                        stats["dup_conflict"] += 1
                        status[c["track"]] = "dup_conflict"
    for c in allc:
        if c["track"] not in dead:
            cands[c["gi"]] = c

    rows = []
    for gi in sorted(cands):
        c = cands[gi]
        node, idx = _global_to_node(schedule, gi)
        rows.append({"node": node, "index": idx, "x": c["x"], "y": c["y"],
                     "peak": c["peak"], "width": frame_w, "height": frame_h,
                     "confidence": c["confidence"], "track": c["track"], "global": gi,
                     "margin": c["margin"], "agree": c["agree"], "valid_frac": c["valid_frac"],
                     "good_repeats": c["good_repeats"]})
        status[c["track"]] = "ok"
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
                    wrong_id=stats["dup_conflict"] + stats["inconsistent"],
                    refine_ms_groups=[round(v, 1) for v in refine_g], track_status=status)
    return kept


def apply_gyro_weights(tracks, group_info, base_ms=None):
    """Copy of `tracks` whose samples carry w = 0.5 at the frames listed in group_info[g].gyro_only_t_ms
    (frames registered from the gyro pose only).  The listed times are phone-clock ms, the sample times of a
    compacted upload are relative to an unknown base: the shift that lines the list up with the samples is
    found from the group's first track (0 when they already agree); a frame matches within half a frame
    period.  Samples that already carry a weight keep the smaller one.  Tracks / groups without a list pass
    through unchanged.  base_ms (optional, payload["t_base_ms"]): the exact base the sample times were reduced
    by (list time - base_ms = sample time); without it the shift is inferred, which is ambiguous only for
    a perfectly periodic list."""
    gi = group_info if isinstance(group_info, list) else []
    lists = {}
    for g, d in enumerate(gi):
        if isinstance(d, dict) and d.get("gyro_only_t_ms"):
            try:
                lists[g] = np.sort(np.asarray(d["gyro_only_t_ms"], float))
            except (TypeError, ValueError):
                pass
    if not lists:
        return tracks
    shift, out = {}, []
    for tr in tracks:
        try:
            g = int(tr.get("group", 0) or 0)
        except (TypeError, ValueError):
            g = -1
        gt = lists.get(g)
        if gt is None or not len(gt):
            out.append(tr)
            continue
        ts, vs, ws = parse_samples(tr.get("samples"))
        if len(ts) < 3:
            out.append(tr)
            continue
        half = 0.5 * float(np.median(np.diff(ts)))
        if g not in shift and base_ms is not None:
            shift[g] = float(base_ms)
        if g not in shift:                                           # base between the two time axes
            best, bn = 0.0, None
            for c in np.concatenate([[0.0], gt[0] - ts]):
                j = np.searchsorted(ts, gt - c)
                near = np.minimum(np.abs(ts[np.clip(j, 0, len(ts) - 1)] - (gt - c)),
                                  np.abs(ts[np.clip(j - 1, 0, len(ts) - 1)] - (gt - c)))
                cost = float(np.minimum(near, half).mean())          # frame stamps jitter: only the true shift hits them
                if bn is None or cost < bn - 1e-9:                   # ties: the first candidate (0, then the earliest samples)
                    best, bn = float(c), cost
            shift[g] = best
        q = gt - shift[g]
        j = np.searchsorted(ts, q)
        hit = np.zeros(len(ts), bool)
        for jj in (j - 1, j):
            jj = np.clip(jj, 0, len(ts) - 1)
            ok = np.abs(ts[jj] - q) <= half
            hit[jj[ok]] = True
        ws = np.where(hit, np.minimum(ws, 0.5), ws)
        out.append(dict(tr, samples=np.column_stack([ts, vs, ws]).tolist()))
    return out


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
        thin = [dict(o, samples=[[int(round(s[0])), int(round(s[1]))] + ([round(float(s[2]), 2)] if len(s) > 2 and s[2] != 1 else [])
                                 for s in o["samples"][::stride]])
                for o in out]
        size = sum(len(json.dumps(o, separators=(",", ":"))) for o in thin)
        if size < 0.8 * DEBUG_MAX_BYTES or stride >= 64:
            return thin, stride
        stride += 1 if stride < 4 else stride // 2


def _debug_motion(motion, max_bytes):
    """Per-frame motion [{group, replay, used, fields, frames:[[t_ms, dx, dy, valid]]}] for the debug file,
    thinned (keeping every invalid frame) when it would exceed max_bytes."""
    if not isinstance(motion, list):
        return None
    out = []
    for m in motion:
        if not isinstance(m, dict):
            continue
        fr = [f for f in (m.get("frames") or []) if isinstance(f, (list, tuple)) and len(f) >= 4]
        out.append({"group": m.get("group"), "replay": bool(m.get("replay")), "used": bool(m.get("used")),
                    "fields": m.get("fields"), "frames": fr})
    stride = 1
    while sum(len(json.dumps(m["frames"], separators=(",", ":"))) for m in out) > max_bytes and stride < 16:
        stride += 1
        for m in out:
            m["frames"] = [f for i, f in enumerate(m["frames"]) if i % stride == 0 or not f[3]]
    return out


class BlinkSession:
    """start(view)/finish(payload)/cancel() glue around BlinkPlayer for the web API."""

    def __init__(self, nodes, lighter_factory, **player_kw):
        self.nodes = nodes
        self.player = BlinkPlayer(nodes, lighter_factory, **player_kw)
        self.view = None
        self.closed = False
        self.pending = None          # decoded rows not saved (too few found), for "keep anyway"
        self.session_id = uuid.uuid4().hex[:12]

    def send_log(self):
        d = self.player.send_log()
        d["session_id"] = self.session_id
        d["view"] = self.view
        return d

    def start(self, view):
        self.view = view
        register_session(self)
        sched = self.player.start()
        sched["session_id"] = self.session_id
        return sched

    def replay(self, group, session=None):
        """Play group `group`'s slot again (shaken phone).  `session` (optional) must match session_id."""
        if session is not None and str(session) != self.session_id:
            raise KeyError("unknown session")
        if self.closed:
            raise RuntimeError("scan already finished")
        return self.player.replay_group(group)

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
        sch = dict(self.player.schedule)
        ov = {}
        for k, v in (payload.get("group_t0_ms") or {}).items():       # replayed groups: their own start time
            try:
                g = int(k)
                if 0 <= g < sch.get("groups", 1):
                    ov[g] = float(v)
            except (TypeError, ValueError):
                pass
        if ov:
            sch["group_t0_override"] = ov
        import blinkdecode                            # imports this module
        rows = blinkdecode.decode(apply_gyro_weights(tracks, payload.get("group_info"), payload.get("t_base_ms")), sch,
                                  payload.get("clock_offset_ms", 0.0), fw, fh, info=info)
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
                 "client": payload.get("client"), "sample_stride": stride, "tracks": thin,
                 "replay_count": int(payload.get("replay_count") or 0), "replays": payload.get("replays") or [],
                 "registration_ms": payload.get("registration_ms"),
                 "motion": _debug_motion(payload.get("motion"), 0.15 * DEBUG_MAX_BYTES)}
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
