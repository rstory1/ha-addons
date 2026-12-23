"""Whole-pattern decoder for live blink scans (runs after the phone uploaded its brightness tracks).

blinkmap.decode_tracks reads a code bit by bit and drops an ID that shows up at two places.  On a real tree that
throws most bulbs away: the needles around a bulb light up with it, so one ID is seen at 3-6 spots.  Here
  1  every track is correlated with EVERY raw pattern of its slot (2^(B+1), real IDs and impossible ones)
  2  "sure" readings: strong match, clear of the runner-up, repeats agree, and a possible ID
  3  spots with the same ID are one bulb plus its glow: the brightest spot wins; a second, distant and equally
     bright spot (a mirror, a window) makes the ID ambiguous
  4  wire order: LED i hangs within reach of LEDs i-1, i+1, ...  It settles ambiguous spots and admits "weak"
     readings, and drops a sure one that hangs far from several near neighbours.  It never invents an ID.
Impossible patterns outnumber the real IDs, so random misreads mostly land on them: the share of sure
readings that do (info["impossible"]) is a built-in estimate of the wrong-ID rate.
"""
import collections
import math

import numpy as np

import blinkmap

RHO_SURE, MARGIN_SURE = 0.80, 0.055
RHO_WEAK, MARGIN_WEAK = 0.65, 0.015
REP_RHO = 0.60              # a repeat supports the word when it correlates at least this well with it
CLASH_RHO, CLASH_MARGIN = 0.80, 0.08      # a repeat this sure of ANOTHER word: the disc slid to another bulb
MIN_CONTRAST = 5.0
GLOW_FRAC = 0.030           # spots of one ID within this fraction of the long side are one bulb and its glow
RIVAL = 0.75                # a distant spot at least this bright (relative to the best) is a rival, not a reflection
REACH = 4                   # wire neighbours looked at on each side
MIN_CONF = 0.30


def _words(B, P):
    """(ids, valid parity, expected symbols) of all 2^(B+1) raw patterns."""
    w = np.arange(2 ** (B + 1))
    bits = (w[:, None] >> np.arange(B, -1, -1)) & 1
    E = np.zeros((len(w), P))
    E[:, :4] = blinkmap.SYNC
    E[:, 4::2], E[:, 5::2] = bits, 1 - bits
    return w >> 1, bits.sum(1) % 2 == 0, E


def _symbols(tr, starts, sym, offset):
    """(R, P) weighted mean brightness per symbol, NaN where the symbol has too few valid frames."""
    ts, vs, ws = blinkmap.parse_samples(tr.get("samples"))
    if len(ts) < 8:
        return None
    cw = np.concatenate([[0.0], np.cumsum(ws)])
    cwv = np.concatenate([[0.0], np.cumsum(ws * vs)])
    s = starts.ravel()
    sw, mean = blinkmap._weighted_windows(ts + offset, cw, cwv, s + 0.2 * sym, s + 0.85 * sym)
    return np.where(sw >= 0.5, mean, np.nan).reshape(starts.shape)


def _correlate(X, E):
    """(repeats, words) correlation of each repeat with each pattern; NaN rows = repeat not usable."""
    out = np.full((len(X), len(E)), np.nan)
    for r, x in enumerate(X):
        f = np.isfinite(x)
        if f.sum() < 0.6 * len(x):
            continue
        a, e = x[f] - x[f].mean(), E[:, f]
        e = e - e.mean(1, keepdims=True)
        na = np.linalg.norm(a)
        if na > 1e-6:
            out[r] = (e @ a) / (np.linalg.norm(e, axis=1) * na + 1e-9)
    return out


def read_tracks(tracks, schedule, clock_offset_ms, refine_ms):
    """One reading per track: {track, x, y, g, gi, possible, rho, margin, contrast, level} (level: sure/weak/None)."""
    sym, P, R = schedule["symbol_ms"], schedule["symbols_per_repeat"], schedule["repeats"]
    B, n, G = schedule["bits"], schedule["n"], int(schedule.get("groups", 1))
    ids, parity, E = _words(B, P)
    grid = np.arange(R * P).reshape(R, P) * sym
    out = []
    for ti, tr in enumerate(tracks):
        rd = {"track": ti, "level": None, "why": "no_signal", "possible": None}
        out.append(rd)
        try:
            g = int(tr.get("group", 0) or 0)
            t0 = float(tr["t0_ms"]) if tr.get("t0_ms") is not None else blinkmap.group_t0(schedule, g)
            rd.update(g=g, x=float(tr["x"]), y=float(tr["y"]))
        except (TypeError, ValueError):
            continue
        if not 0 <= g < G or not math.isfinite(t0):
            continue
        X = _symbols(tr, t0 + refine_ms[g] + grid, sym, clock_offset_ms)
        if X is None or not np.isfinite(X).any():
            continue
        lo, hi = np.nanpercentile(X, [10, 90])
        per = _correlate(X, E)
        ok = np.isfinite(per[:, 0])
        if hi - lo < MIN_CONTRAST or ok.sum() < min(2, R):
            continue
        per = per[ok]
        mean = per.mean(0)
        o = np.argsort(-mean)
        w = int(o[0])
        gi = (int(ids[w]) - 1) * G + g
        rho, margin = float(mean[w]), float(mean[w] - mean[o[1]])
        clash = False
        for p in per:
            q = np.argsort(-p)[:2]
            clash = clash or (q[0] != w and p[q[0]] >= CLASH_RHO and p[q[0]] - max(p[w], p[q[1]]) >= CLASH_MARGIN)
        support = int((per[:, w] >= REP_RHO).sum())
        rd.update(gi=gi, rho=rho, margin=margin, contrast=float(hi - lo), repeats=support,
                  possible=bool(parity[w] and ids[w] >= 1 and gi < n))
        if clash:
            rd["why"] = "inconsistent"
        elif support < min(2, R) or rho < RHO_WEAK or margin < MARGIN_WEAK:
            rd["why"] = "weak"
        elif not rd["possible"]:
            rd["why"] = "impossible"
            rd["level"] = "sure" if rho >= RHO_SURE and margin >= MARGIN_SURE else "weak"
        else:
            rd["why"] = "weak"
            rd["level"] = "sure" if rho >= RHO_SURE and margin >= MARGIN_SURE else "weak"
    return out


def _spots(readings, glow_px):
    """Group the readings of ONE ID into spots (bulb + glow), brightest first: [{x, y, strength, best, members}]."""
    left = sorted(readings, key=lambda r: (-r["contrast"] * r["rho"], r["track"]))
    out = []
    while left:
        top = left[0]
        near = [r for r in left if math.hypot(r["x"] - top["x"], r["y"] - top["y"]) <= glow_px]
        left = [r for r in left if r not in near]
        out.append({"x": top["x"], "y": top["y"], "strength": top["contrast"] * top["rho"], "best": top, "members": near})
    return out


class _Wire:
    """Where LED gi can hang, judged from placed LEDs of the same strand."""

    def __init__(self, schedule, placed, long_side):
        self.node = np.repeat(np.arange(len(schedule["nodes"])), [nd["count"] for nd in schedule["nodes"]])
        self.placed = placed
        step = [math.dist(placed[i], placed[i + 1]) for i in placed if i + 1 in placed and self.node[i] == self.node[i + 1]]
        # longest usual hop between neighbours; without enough pairs the wire says nothing
        self.hop = min(float(np.percentile(step, 80)) * 1.25, 0.08 * long_side) if len(step) >= 12 else None

    def votes(self, gi, x, y):
        """(for, against, for on both sides) of the placed neighbours up to REACH LEDs away."""
        yes, no, sides = 0, 0, set()
        if self.hop is None:
            return yes, no, False
        for k in range(1, REACH + 1):
            for j in (gi - k, gi + k):
                if j not in self.placed or self.node[j] != self.node[gi]:
                    continue
                d = math.hypot(x - self.placed[j][0], y - self.placed[j][1])
                if d <= self.hop * math.sqrt(k):          # a wound wire wanders, it does not run straight
                    yes += 1
                    sides.add(j > gi)
                elif d > 2.5 * self.hop * k:              # further than the wire is long
                    no += 1
        return yes, no, len(sides) == 2


def decode(tracks, schedule, clock_offset_ms=0.0, frame_w=None, frame_h=None, info=None):
    """Same rows / info as blinkmap.decode_tracks."""
    strict = {}
    strict_rows = blinkmap.decode_tracks(tracks, schedule, clock_offset_ms, frame_w, frame_h, info=strict)
    G = int(schedule.get("groups", 1))
    long_side = max(float(frame_w or 0), float(frame_h or 0)) or 1920.0
    rd = read_tracks(tracks, schedule, clock_offset_ms, strict["refine_ms_groups"])
    status = [r["why"] for r in rd]
    sure, weak = collections.defaultdict(list), collections.defaultdict(list)
    for r in rd:
        if r["level"] and r["possible"]:
            (sure if r["level"] == "sure" else weak)[r["gi"]].append(r)

    placed, unclear, chosen = {}, {}, {}
    for gi, rs in sure.items():
        sp = _spots(rs, GLOW_FRAC * long_side)
        if len(sp) > 1 and sp[1]["strength"] >= RIVAL * sp[0]["strength"]:
            unclear[gi] = [s for s in sp if s["strength"] >= RIVAL * sp[0]["strength"]]
        else:
            chosen[gi], placed[gi] = sp[0], (sp[0]["x"], sp[0]["y"])
    # a sure ID that several neighbours place elsewhere: drop it (judged against the full set, then removed together)
    wire = _Wire(schedule, dict(placed), long_side)
    off = [gi for gi, p in placed.items() if (lambda v: v[0] == 0 and v[1] >= 2)(wire.votes(gi, *p))]
    for gi in off:
        for r in chosen[gi]["members"]:
            status[r["track"]] = "off_wire"
        del placed[gi], chosen[gi]
    wire = _Wire(schedule, dict(placed), long_side)
    by_wire = 0
    for gi, sp in unclear.items():
        fit = [s for s in sp if wire.votes(gi, s["x"], s["y"])[0] >= 2]
        if len(fit) == 1:
            chosen[gi] = fit[0]
            by_wire += 1
        else:
            for s in sp:
                for r in s["members"]:
                    status[r["track"]] = "dup_conflict"
    for gi, rs in weak.items():
        if gi in sure:
            continue
        fit = [s for s in _spots(rs, GLOW_FRAC * long_side)
               if (lambda v: v[0] >= 2 and v[1] == 0 and v[2])(wire.votes(gi, s["x"], s["y"]))]
        if len(fit) == 1:
            chosen[gi] = fit[0]
            by_wire += 1

    rows, per_group = [], [{"tracks": 0, "decoded": 0} for _ in range(G)]
    for r in rd:
        if 0 <= r.get("g", -1) < G:
            per_group[r["g"]]["tracks"] += 1
        if r["level"] and r["possible"] and r["gi"] in chosen:
            status[r["track"]] = "dup"                    # glow or reflection of a bulb we have
    for gi in sorted(chosen):
        r = chosen[gi]["best"]
        node, idx = blinkmap._global_to_node(schedule, gi)
        conf = r["rho"] * min(1.0, 0.5 + r["margin"] / (2 * 0.12)) * (0.6 if r["level"] == "weak" else 1.0)
        status[r["track"]] = "ok"
        per_group[r["g"]]["decoded"] += 1
        rows.append({"node": node, "index": idx, "x": r["x"], "y": r["y"], "peak": r["contrast"],
                     "width": frame_w, "height": frame_h, "confidence": max(MIN_CONF, conf), "track": r["track"],
                     "global": gi, "margin": r["margin"], "agree": 1.0, "valid_frac": 1.0,
                     "good_repeats": r["repeats"], "by_wire": r["level"] == "weak" or gi in unclear})
    if info is not None:
        c = collections.Counter(status)
        info.update({k: strict.get(k) for k in ("refine_ms", "refine_ms_groups")})
        info.update(tracks=len(tracks), decoded=len(rows), track_status=status, groups=per_group,
                    **{k: c.get(k, 0) for k in ("no_signal", "weak", "inconsistent", "impossible", "off_wire",
                                                "dup", "dup_conflict")},
                    sure_readings=sum(len(v) for v in sure.values()),
                    sure_impossible=sum(r["level"] == "sure" and not r["possible"] for r in rd),
                    placed_by_wire=by_wire, strict_decoded=len(strict_rows))
    return rows
