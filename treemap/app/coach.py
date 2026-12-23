"""Scan coach: which side to scan (again) next, judged from all sides together.

facts() turns the saved scans into numbers, rules() gives the advice that needs no AI (missing sides, a strand
added after the scan, overexposure, movement), and advise() lets Claude look at the overlays with those facts.
Advice marked must=True comes from the rules and is never dropped, whatever Claude answers.
"""
import csv
import json

VIEW_ORDER = ("front", "right", "back", "left")
LOW_FRAC = 0.30             # one side of a tree shows about half of the lights
OVEREXPOSED = 0.35
SHAKY = 0.20
MAX_NEXT = 4


def _seen(path, threshold):
    """{(node, index): (x, y)} of the LEDs found in one captures/<view>.csv, and the frame size."""
    out, W, H = {}, 0.0, 0.0
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            try:
                W, H = float(r.get("width") or 0), float(r.get("height") or 0)
                if float(r["peak"]) >= threshold:
                    out[(r["node"], int(r["index"]))] = (float(r["x"]), float(r["y"]))
            except (KeyError, TypeError, ValueError):
                continue
    return out, W, H


def _blink_quality(dbg):
    """Overexposure, movement and rejected readings of a blink scan's debug file."""
    ok = [t for t in dbg.get("tracks") or [] if t.get("index") is not None]
    hot = 0
    for t in ok:
        v = sorted(s[1] for s in t.get("samples") or [] if len(s) > 1)
        hot += bool(v) and v[int(0.9 * (len(v) - 1))] >= 250
    shaky = [float((g.get("client") or {}).get("invalid_frac") or 0) for g in dbg.get("groups") or []]
    dec = dbg.get("decode") or {}
    return {"overexposed_fraction": round(hot / len(ok), 2) if ok else None,
            "frames_lost_to_movement": round(max(shaky), 2) if shaky else None,
            "spots_seen": dec.get("tracks"),
            "unreadable_spots": sum(int(dec.get(k) or 0) for k in ("weak", "inconsistent", "impossible", "no_signal"))}


def facts(captures_dir, nodes, threshold):
    """Everything known about the saved scans.  nodes = config nodes [{name, count}]."""
    total = sum(int(n["count"]) for n in nodes)
    views, seen = {}, {}
    for v in VIEW_ORDER:
        p = captures_dir / f"{v}.csv"
        if not p.exists():
            views[v] = {"scanned": False}
            continue
        # blink rows were verified by their code; the classic scan lists every LED with its brightness
        dbg, dp = None, captures_dir / f"blink_{v}_debug.json"
        try:
            if dp.exists() and dp.stat().st_mtime >= p.stat().st_mtime - 2:
                dbg = json.loads(dp.read_text())
        except (OSError, ValueError):
            dbg = None
        blink = bool(dbg and dbg.get("saved"))
        pts, W, H = _seen(p, 0.0 if blink else threshold)
        pts = {k: xy for k, xy in pts.items() if any(k[0] == n["name"] and k[1] < int(n["count"]) for n in nodes)}
        seen[v] = pts
        d = {"scanned": True, "found": len(pts), "found_fraction": round(len(pts) / max(1, total), 2),
             "found_per_strand": {n["name"]: sum(k[0] == n["name"] for k in pts) for n in nodes}}
        if pts:
            ys = [xy[1] for xy in pts.values()]
            lo, hi = min(ys), max(ys)
            band = [0, 0, 0]
            for y in ys:
                band[min(2, int(3 * (y - lo) / max(1e-6, hi - lo)))] += 1
            d["found_top_middle_bottom"] = band
            if H:
                d["lights_span_of_photo_height"] = [round(lo / H, 2), round(hi / H, 2)]
        if blink:
            d.update(_blink_quality(dbg))
        views[v] = d
    count = {}
    for pts in seen.values():
        for k in pts:
            count[k] = count.get(k, 0) + 1
    runs = []
    for n in nodes:
        name, c, i = n["name"], int(n["count"]), 0
        while i < c:
            j = i
            while j < c and (name, j) not in count:
                j += 1
            if j - i >= 3:                            # the sides that see the lights next to the gap can probably see it
                near = {v: sum((name, k) in pts for k in (i - 2, i - 1, j, j + 1)) for v, pts in seen.items()}
                runs.append({"strand": name, "from": i, "to": j - 1, "lights": j - i, "of_4_neighbours_seen_from": {v: k for v, k in near.items() if k}})
            i = max(j, i + 1)
    runs.sort(key=lambda r: -r["lights"])
    once = sum(c == 1 for c in count.values())
    return {"lights_total": total, "strands": [{"name": n["name"], "count": int(n["count"])} for n in nodes],
            "views": views, "seen_from_2_or_more_sides": len(count) - once, "seen_from_1_side": once,
            "never_seen": total - len(count), "longest_never_seen_runs": runs[:12]}


def rules(f):
    """[{view, why, how, must}] in the order to do them."""
    out, extra = [], []
    names = [s["name"] for s in f["strands"]]
    for v in VIEW_ORDER:
        d = f["views"][v]
        if not d["scanned"]:
            out.append({"view": v, "why": "This side has not been scanned yet.", "how": "", "must": True})
            continue
        gone = [n for n in names if d["found_per_strand"].get(n, 0) == 0]
        if gone and len(gone) < len(names):
            out.append({"view": v, "why": f"No lights of strand {', '.join(gone)} were found here. It was probably "
                        "scanned before that strand was added.", "how": "", "must": True})
            continue
        why, how = [], []
        if d["found_fraction"] < LOW_FRAC:
            why.append(f"Only {d['found']} of {f['lights_total']} lights were found.")
        if (d.get("overexposed_fraction") or 0) > OVEREXPOSED:
            why.append("Many lights are overexposed.")
            how.append("Step back a little, or turn on a dim lamp behind you so the phone lowers its exposure.")
        if (d.get("frames_lost_to_movement") or 0) > SHAKY:
            why.append("The phone moved a lot.")
            how.append("Hand-held is fine, but keep both hands on the phone and stay in one spot.")
        if why:
            low = d["found_fraction"] < LOW_FRAC
            (out if low else extra).append({"view": v, "why": " ".join(why), "how": " ".join(how), "must": low})
    out += extra
    if not out and f["never_seen"] > 0.15 * f["lights_total"]:
        votes = {}
        for r in f["longest_never_seen_runs"]:
            for v, k in r["of_4_neighbours_seen_from"].items():
                votes[v] = votes.get(v, 0) + r["lights"] * k
        if votes:
            v = max(votes, key=votes.get)
            out.append({"view": v, "why": f"{f['never_seen']} lights were not seen from any side, and most of their "
                        "neighbours show up here.", "how": "Stand a step to the left or right of last time.", "must": False})
    return out[:MAX_NEXT]


SYSTEM = """You coach someone who is mapping the lights on their Christmas tree with a phone. They scan the tree from four sides (front, right, back, left); every light blinks its own code and a program works out which light is where. Afterwards a solver builds a 3D map; it needs most lights to be seen from at least one side and ideally two neighbouring sides. One side can only show about half of the lights, so half is a good result.

You get computed facts about all sides, the advice simple rules already gave, and one overlay photo per scanned side (green dot = identified light, small orange ring = a spot that was not used; rings right next to a green dot are only its glow and are harmless). Trust the facts for counts. Use the photos for what numbers cannot show: part of the tree out of frame, a window, mirror or lamp, something blocking the view, an area of the tree that has branches but no dots, a tilted phone.

Decide what is worth doing next. Do not ask for a rescan that is unlikely to help. The brightness of the lights during a scan can not be changed. Never state light numbers or positions as facts unless they are in the given facts.

Reply with ONLY one JSON object, no prose:
{"ready": true | false, "summary": "one or two plain sentences", "next": [{"view": "front|right|back|left", "why": "short reason", "how": "one concrete thing to do differently"}], "tips": ["..."]}
"ready" = good enough to build the 3D map now. "next" = sides to scan again, most useful first, empty when none. Keep it short and free of jargon."""


def _text(v, n=300):
    return " ".join(str(v).split())[:n] if isinstance(v, (str, int, float)) else ""


def merge(must, reply):
    """Validated Claude reply + the rules' must-do items."""
    nxt = [dict(m) for m in must if m["must"]]
    items = reply.get("next")
    for it in items if isinstance(items, list) else []:
        v = _text(it.get("view")).lower() if isinstance(it, dict) else ""
        if v not in VIEW_ORDER:
            continue
        have = next((m for m in nxt if m["view"] == v), None)
        if have:
            have["how"] = have["how"] or _text(it.get("how"))
        else:
            nxt.append({"view": v, "why": _text(it.get("why")), "how": _text(it.get("how")), "must": False})
    tips = reply.get("tips")
    return {"ready": reply.get("ready") is True and not any(m["must"] for m in nxt),
            "summary": _text(reply.get("summary"), 600), "next": nxt[:MAX_NEXT],
            "tips": [t for t in map(_text, tips if isinstance(tips, list) else []) if t][:4], "source": "claude"}


def offline(f, note=""):
    """The advice without Claude."""
    nxt = rules(f)
    n = sum(d["scanned"] for d in f["views"].values())
    seen = f["lights_total"] - f["never_seen"]
    return {"ready": n == 4 and not any(m["must"] for m in nxt),
            "summary": f"{n} of 4 sides scanned. {seen} of {f['lights_total']} lights seen, "
                       f"{f['seen_from_2_or_more_sides']} of them from two or more sides.",
            "next": nxt, "tips": [], "source": "rules", "note": note}


def advise(f, photos, api_key, model):
    """photos: [(view, jpeg bytes)].  Raises llm.LLMError."""
    import base64
    import llm
    must = rules(f)
    content = []
    for v, jpg in photos:
        content.append({"type": "text", "text": f"Overlay of the {v} side:"})
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                    "data": base64.standard_b64encode(jpg).decode()}})
    content.append({"type": "text", "text": "Facts:\n" + json.dumps(f) + "\n\nAdvice from the rules:\n" + json.dumps(must)
                    + "\n\nWhat should I do next? Answer with the JSON object."})
    text = llm.call_claude(api_key, model, SYSTEM, [{"role": "user", "content": content}], effort="medium")
    try:
        obj = llm.extract_json(text)
        if not isinstance(obj, dict):
            raise ValueError
    except ValueError:
        raise llm.LLMError("Claude's advice could not be read.")
    return merge(must, obj)
