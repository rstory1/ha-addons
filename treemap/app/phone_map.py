"""Server side of phone-camera mapping (browser captures, server lights the LEDs).

Pure functions + PhoneMapSession; no FastAPI import. The browser (web/mapcam.js)
asks for step n, waits settle_ms, grabs frames, detects LEDs, and finally posts the
rows; finish() writes captures/<view>.csv exactly like map_tree.capture_view.
"""

import csv
import threading
import time
import uuid
from pathlib import Path

try:  # reuse map_tree constants; fall back so this module imports without OpenCV
    import map_tree
    PAR_COLORS = map_tree.PAR_COLORS
except Exception:  # pragma: no cover
    map_tree = None
    PAR_COLORS = [((255, 0, 0), 2), ((0, 255, 0), 1), ((0, 0, 255), 0)]

MASK_LEVEL = 110          # same as map_tree.tree_mask
KEEPALIVE_S = 0.5         # WLED realtime times out ~2 s after the last packet
CSV_HEADER = ["node", "index", "x", "y", "peak", "width", "height"]


def normalize_only(only, names, counts):
    """Resolve `only` to a sorted list of (node_idx, led_idx) within range.

    Items: int = flat index over all nodes in order (== LED index for one node);
    (node, index) with node a name or node position. Out-of-range items are dropped."""
    names = list(names)
    out = set()
    for it in only:
        if isinstance(it, (tuple, list)):
            nd, i = it
            if isinstance(nd, str) and nd in names:
                nd = names.index(nd)
            elif isinstance(nd, str) and nd.isdigit():
                nd = int(nd)
            i = int(i)
        else:
            nd, i = None, int(it)
            for k, c in enumerate(counts):
                if i < c:
                    nd = k
                    break
                i -= c
        if isinstance(nd, int) and 0 <= nd < len(counts) and 0 <= i < counts[nd]:
            out.add((nd, i))
    return sorted(out)


def plan_steps(count, parallel=3, only=None, names=None):
    """Step list for `count` LEDs (int) or per-node counts (list of ints).

    Step 0 = all off ("dark"), step 1 = all on ("mask"), then for each node the
    parallel R/G/B blocks of map_tree.parallel_pass: step s lights idx[s], idx[s+k],
    idx[s+2k] (k = ceil(n/3)) in pure red, green, blue.
    Each step: {step, kind, leds}; leds is "all_off", "all_on" or a list of
    {node, index, color}. parallel=1 lights one LED per step (white).
    only=[...] (touch-up subset; see normalize_only): dark, mask, then exactly one
    white LED per step, sequentially, ignoring `parallel`.
    """
    counts = [count] if isinstance(count, int) else list(count)
    steps = [{"step": 0, "kind": "dark", "leds": "all_off"},
             {"step": 1, "kind": "mask", "leds": "all_on", "level": MASK_LEVEL}]
    if only is not None:
        for ni, i in normalize_only(only, names or [], counts):
            steps.append({"step": len(steps), "kind": "par",
                          "leds": [{"node": ni, "index": i, "color": [255, 255, 255]}]})
        return steps
    p = max(1, min(3, int(parallel)))
    for ni, n in enumerate(counts):
        k = -(-n // p)
        for s in range(k):
            leds = []
            for j in range(p):
                i = s + j * k
                if i < n:
                    col = list(PAR_COLORS[j][0]) if p > 1 else [255, 255, 255]
                    leds.append({"node": ni, "index": i, "color": col})
            steps.append({"step": len(steps), "kind": "par", "leds": leds})
    return steps


class PhoneMapSession:
    def __init__(self, nodes, lighter_factory, settle_ms=250, parallel=3, only=None):
        self.nodes = nodes
        self.lighter_factory = lighter_factory
        self.settle_ms = int(settle_ms)
        self.only = None if only is None else list(only)
        self.steps = plan_steps([n["count"] for n in nodes], parallel, only=self.only,
                                names=[n["name"] for n in nodes])
        self.session_id = uuid.uuid4().hex[:12]
        self.view = None
        self.lighter = None
        self._state = ("off", None)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self.closed = False

    # ---- lighting -------------------------------------------------------
    def _apply(self):
        kind, arg = self._state
        L = self.lighter
        if L is None:
            return
        if kind == "off":
            L.all_off()
        elif kind == "all_on":
            L.all_on((arg,) * 3)
        else:  # leds: {node: {idx: rgb}}
            for ni in range(len(self.nodes)):
                leds = arg.get(ni)
                if leds:
                    L.light_many(ni, leds)
                    break
            else:
                L.all_off()

    def _keepalive(self):
        while not self._stop.wait(KEEPALIVE_S):
            with self._lock:
                if self.closed:
                    return
                try:
                    self._apply()
                except Exception as e:  # keep going; the next tick retries
                    print("phonemap keepalive:", e)

    def start(self, view):
        self.view = view
        self.lighter = self.lighter_factory()
        with self._lock:
            self._state = ("off", None)
            self._apply()
        self._stop.clear()
        self._thread = threading.Thread(target=self._keepalive, daemon=True)
        self._thread.start()
        leds_total = sum(len(s["leds"]) for s in self.steps if isinstance(s["leds"], list))
        return {"session_id": self.session_id, "steps_total": len(self.steps),
                "settle_ms": self.settle_ms, "leds_total": leds_total}

    def light_step(self, n):
        if not 0 <= n < len(self.steps):
            raise ValueError(f"step {n} out of range 0..{len(self.steps) - 1}")
        step = self.steps[n]
        leds = step["leds"]
        if leds == "all_off":
            state = ("off", None)
        elif leds == "all_on":
            state = ("all_on", step.get("level", MASK_LEVEL))
        else:
            d = {}
            for e in leds:
                d.setdefault(e["node"], {})[e["index"]] = tuple(e["color"])
            state = ("leds", d)
        with self._lock:
            if self.closed:
                raise RuntimeError("session closed")
            self._state = state
            self._apply()
        out = dict(step)
        if isinstance(leds, list):
            out["leds"] = [dict(e, name=self.nodes[e["node"]]["name"]) for e in leds]
        return out

    # ---- results --------------------------------------------------------
    def finish(self, view, rows, frame_w, frame_h, capture_dir,
               dark_png_bytes=None, overlay_png_bytes=None):
        """Write captures/<view>.csv (map_tree format). rows: dicts with node (name or
        index), index, x, y, peak. Returns {csv, rows}."""
        names = [n["name"] for n in self.nodes]
        if self.only is not None:  # touch-up: merge into the existing view csv
            fixed_rows = []
            for r in rows:
                node = r["node"]
                if isinstance(node, int) or (isinstance(node, str) and node.isdigit()
                                             and node not in names):
                    node = names[int(node)]
                fixed_rows.append(dict(r, node=node))
            res = merge_touchup(capture_dir, view, fixed_rows, frame_w, frame_h)
            self.cancel()
            return res
        norm = []
        for r in rows:
            node = r["node"]
            if isinstance(node, int) or (isinstance(node, str) and node.isdigit()
                                         and node not in names):
                node = names[int(node)]
            if node not in names:
                continue
            norm.append((node, int(r["index"]), int(round(float(r["x"]))),
                         int(round(float(r["y"]))), float(r.get("peak", 0.0))))
        norm.sort(key=lambda r: (names.index(r[0]), r[1]))
        out = Path(capture_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{view}.csv"
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(CSV_HEADER)
            for name, idx, x, y, peak in norm:
                w.writerow([name, idx, x, y, f"{peak:.1f}", int(frame_w), int(frame_h)])
        if dark_png_bytes:
            (out / f"{view}_dark.png").write_bytes(dark_png_bytes)
        if overlay_png_bytes:
            (out / f"{view}_overlay.png").write_bytes(overlay_png_bytes)
        self.cancel()
        return {"csv": str(path), "rows": len(norm)}

    def cancel(self):
        """Stop the keepalive thread, turn everything off, release the lighter."""
        self._stop.set()
        with self._lock:
            already = self.closed
            self.closed = True
        t = self._thread
        if t and t is not threading.current_thread():
            t.join(timeout=2)
        if not already and self.lighter is not None:
            try:
                self.lighter.close()
            except Exception as e:
                print("phonemap cleanup:", e)


def merge_touchup(capture_dir, view, new_rows, frame_w=None, frame_h=None):
    """Replace the rows for (node, index) pairs in new_rows inside captures/<view>.csv.

    new_rows: dicts with node (name), index, x, y, peak (pixels in the new frame of
    size frame_w x frame_h; rescaled if that differs from the file's frame). Rows not
    in the file are added; other rows are untouched; LEDs that were requested but not
    detected simply have no new row, so their old row stays. If the csv is missing it
    is created from new_rows. Returns {csv, rows, replaced, added}."""
    path = Path(capture_dir) / f"{view}.csv"
    old = []
    fw, fh = frame_w, frame_h
    sx = sy = 1.0
    if path.exists():
        with open(path, newline="") as f:
            old = list(csv.DictReader(f))
        if old:
            ow, oh = int(old[0]["width"]), int(old[0]["height"])
            sx = ow / fw if fw else 1.0
            sy = oh / fh if fh else 1.0
            fw, fh = ow, oh
    if not fw or not fh:
        raise ValueError("frame_w/frame_h required when no existing csv")
    new = {}
    for r in new_rows:
        new[(str(r["node"]), int(r["index"]))] = [
            str(r["node"]), int(r["index"]), int(round(float(r["x"]) * sx)),
            int(round(float(r["y"]) * sy)), f"{float(r.get('peak', 0.0)):.1f}", int(fw), int(fh)]
    out, seen, replaced, order = [], set(), 0, {}
    for r in old:
        k = (r["node"], int(r["index"]))
        order.setdefault(r["node"], len(order))
        if k in new:
            out.append(new[k])
            replaced += 1
        else:
            out.append([r["node"], int(r["index"]), r["x"], r["y"], r["peak"], r["width"], r["height"]])
        seen.add(k)
    added = 0
    for k, row in new.items():
        if k not in seen:
            order.setdefault(k[0], len(order))
            out.append(row)
            added += 1
    out.sort(key=lambda r: (order[r[0]], int(r[1])))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_HEADER)
        w.writerows(out)
    tmp.replace(path)
    return {"csv": str(path), "rows": len(out), "replaced": replaced, "added": added}
