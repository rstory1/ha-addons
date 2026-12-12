/* BlinkCam: blink-code mapping in the browser. Attaches window.BlinkCam. Vanilla JS.
 *
 *   await BlinkCam.open(videoEl, opts)      // uses MapCam.open when present (lens choice, max resolution, exposure/WB lock)
 *   BlinkCam.run({view, api, onProgress, overlayCanvas, signal, video?, keep?}) -> {found,total,saved,reason,ms,...}
 *   BlinkCam.close()
 *
 * api = {start(view)->schedule, time()->{t_ms}, finish(payload)->{found,total,saved,reason?}, cancel()}
 *   schedule = {t0_epoch_ms, t_start_epoch_ms, symbol_ms, symbols_per_repeat, repeats, bits, n, pilot_symbols,
 *               groups, slot_symbols}
 *   The LEDs are split into `groups` interleaved groups (LED i is in group i % groups) that play one after
 *   another.  Group g's slot starts at t_start + g*slot_symbols*symbol_ms: pilot (ON/OFF at symbol rate,
 *   pilot_symbols long), then `repeats` x code.  t0_epoch_ms = server epoch ms when repeat 0 of group 0 starts.
 *   The phone finds the candidates of each group from THAT group's pilot, so the blinkers it has to tell apart
 *   are sparse.  Candidates are found on a ~720 px downscaled copy, refined in the full-resolution frame
 *   (patch min/max over the end of the pilot) and sampled in small full-resolution discs (only the candidate
 *   patches are read per frame, not the whole frame).
 *   finish payload = {view, session, tracks:[{x,y,group,samples:[[t_ms,v],..]}], frame_w, frame_h, clock_offset_ms,
 *                     group_info:[{candidates,...}], client:{...}, frame_jpg_b64, dark_png_b64, overlay_png_b64, keep}
 *   t_ms = PHONE epoch ms (performance.timeOrigin + frame capture time);
 *   server time = t_ms + clock_offset_ms.  The server refines the offset with the sync pattern.
 * x,y are in full-resolution video pixels.
 */
(function (root) {
  'use strict';

  var DET_W = 720;             // detection width (activity map / candidate search)
  var TIME_ROUNDTRIPS = 8;
  var FPS_MIN = 24;            // sampling must keep up with this frame rate or we fall back
  var SKIP_SYM = 1.0;          // pilot: ignore the first symbol(s) (previous group's tail, latency)
  var FIND_SYM = 4.7;          // pilot: candidates are found from [SKIP_SYM, FIND_SYM) symbols
  var REFINE_SYM = 4.9;        // pilot: full-res refinement window starts here, ends 1.1 symbols before the code
  var LEAD_SYM = 1.0;          // sampling starts this long before the code (clock error / latency headroom)
  var TAIL_SYM = 1.0;          // keep sampling this long after a slot's last symbol

  // ------------------------------------------------------------------ pure helpers (unit-tested)
  /** RGBA -> luma Uint8 (w*h). */
  function toGray(rgba, n, out) {
    out = out || new Uint8Array(n);
    for (var i = 0, j = 0; i < n; i++, j += 4)
      out[i] = (rgba[j] * 77 + rgba[j + 1] * 150 + rgba[j + 2] * 29) >> 8;
    return out;
  }

  /** Per-pixel running min/max over frames -> activity = max - min. */
  function newActivity(w, h) {
    var n = w * h, mn = new Uint8Array(n).fill(255);
    return { w: w, h: h, min: mn, max: new Uint8Array(n), frames: 0 };
  }
  function addFrame(acc, gray) {
    var mn = acc.min, mx = acc.max, n = gray.length;
    for (var i = 0; i < n; i++) {
      var v = gray[i];
      if (v < mn[i]) mn[i] = v;
      if (v > mx[i]) mx[i] = v;
    }
    acc.frames++;
  }
  function activityImage(acc) {
    var n = acc.w * acc.h, a = new Float32Array(n);
    for (var i = 0; i < n; i++) a[i] = Math.max(0, acc.max[i] - acc.min[i]);
    return a;
  }

  /** 3x3 binomial blur (1 2 1) twice-separable, replicate border. */
  function boxBlur(a, w, h, r) {
    // separable box blur via running sums (O(n))
    var t = new Float32Array(w * h), o = new Float32Array(w * h), x, y, acc, k = 2 * r + 1;
    for (y = 0; y < h; y++) {
      var row = y * w; acc = 0;
      for (x = -r; x <= r; x++) acc += a[row + Math.min(w - 1, Math.max(0, x))];
      for (x = 0; x < w; x++) {
        t[row + x] = acc / k;
        acc += a[row + Math.min(w - 1, x + r + 1)] - a[row + Math.max(0, x - r)];
      }
    }
    for (x = 0; x < w; x++) {
      acc = 0;
      for (y = -r; y <= r; y++) acc += t[Math.min(h - 1, Math.max(0, y)) * w + x];
      for (y = 0; y < h; y++) {
        o[y * w + x] = acc / k;
        acc += t[Math.min(h - 1, y + r + 1) * w + x] - t[Math.max(0, y - r) * w + x];
      }
    }
    return o;
  }
  function blur3(src, w, h) {
    var tmp = new Float32Array(w * h), dst = new Float32Array(w * h), x, y, p;
    for (y = 0; y < h; y++) for (x = 0; x < w; x++) {
      p = y * w + x;
      tmp[p] = 0.25 * src[x > 0 ? p - 1 : p] + 0.5 * src[p] + 0.25 * src[x < w - 1 ? p + 1 : p];
    }
    for (y = 0; y < h; y++) for (x = 0; x < w; x++) {
      p = y * w + x;
      dst[p] = 0.25 * tmp[y > 0 ? p - w : p] + 0.5 * tmp[p] + 0.25 * tmp[y < h - 1 ? p + w : p];
    }
    return dst;
  }

  /** Quantile of values clipped to 0..255, resolution 1/8 (histogram, no sort). */
  function quantile(arr, q) {
    var hist = new Uint32Array(2048), n = arr.length, i;
    for (i = 0; i < n; i++) { var v = arr[i]; hist[v < 0 ? 0 : (v > 255 ? 2047 : (v * 8 + 0.5) | 0)]++; }
    var target = n * q, c = 0;
    for (i = 0; i < 2048; i++) { c += hist[i]; if (c >= target) return i / 8; }
    return 255;
  }

  function cross(o, a, b) { return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]); }
  function convexHull(pts) {
    pts = pts.slice().sort(function (a, b) { return a[0] - b[0] || a[1] - b[1]; });
    if (pts.length < 3) return pts;
    var lo = [], up = [], i;
    for (i = 0; i < pts.length; i++) {
      while (lo.length >= 2 && cross(lo[lo.length - 2], lo[lo.length - 1], pts[i]) <= 0) lo.pop();
      lo.push(pts[i]);
    }
    for (i = pts.length - 1; i >= 0; i--) {
      while (up.length >= 2 && cross(up[up.length - 2], up[up.length - 1], pts[i]) <= 0) up.pop();
      up.push(pts[i]);
    }
    lo.pop(); up.pop();
    return lo.concat(up);
  }
  function fillPolygon(poly, w, h) {
    var m = new Uint8Array(w * h), n = poly.length, y, i;
    for (y = 0; y < h; y++) {
      var xs = [], yc = y + 0.5;
      for (i = 0; i < n; i++) {
        var a = poly[i], b = poly[(i + 1) % n];
        if ((a[1] <= yc && b[1] > yc) || (b[1] <= yc && a[1] > yc))
          xs.push(a[0] + (yc - a[1]) * (b[0] - a[0]) / (b[1] - a[1]));
      }
      xs.sort(function (p, q) { return p - q; });
      for (i = 0; i + 1 < xs.length; i += 2) {
        var x0 = Math.max(0, Math.ceil(xs[i] - 0.5)), x1 = Math.min(w - 1, Math.floor(xs[i + 1] - 0.5));
        for (var x = x0; x <= x1; x++) m[y * w + x] = 1;
      }
    }
    return m;
  }

  /**
   * Candidate blobs from an activity image (max-min over ~1 s of the pilot).
   * Returns {cands:[{x,y,score}], mask, hull, thr} with x,y sub-pixel in detection pixels.
   * opts: minActivity (abs floor, default 10), maxCands, minDist (default 2), useMask (true).
   */
  function findCandidates(act, w, h, opts) {
    opts = opts || {};
    var n = w * h, s = blur3(act, w, h), i, x, y;
    // local-contrast activity: subtract a wide box-blurred background so glow halos and whole-frame
    // auto-exposure flicker don't push the threshold up to only-saturated-LEDs (seen on a real iPhone)
    if (opts.localContrast !== false) {
      var R = opts.bgRadius || Math.max(8, Math.round(0.02 * Math.max(w, h)));
      var bg = boxBlur(s, w, h, R), s2 = new Float32Array(n);
      for (i = 0; i < n; i++) s2[i] = Math.max(0, s[i] - bg[i]);
      s = s2;
    }
    // adaptive threshold: noise level of the activity map (median + robust sigma), not a fraction of the
    // brightest blob, so dim far LEDs are kept next to saturated near ones
    var floor = opts.minActivity == null ? 10 : opts.minActivity;
    var med = quantile(s, 0.5), dev = new Float32Array(n);
    for (i = 0; i < n; i++) dev[i] = Math.abs(s[i] - med);
    var sig = 1.4826 * quantile(dev, 0.5);
    var thr = Math.max(floor * 0.5, med + Math.max(4 * sig, 4), 4);
    // strict local maxima in a 5x5 neighbourhood (ties -> first in scan order)
    var peaks = [];
    for (y = 2; y < h - 2; y++) for (x = 2; x < w - 2; x++) {
      var p = y * w + x, v = s[p];
      if (v < thr) continue;
      var ok = true;
      for (var dy = -2; dy <= 2 && ok; dy++) for (var dx = -2; dx <= 2; dx++) {
        if (!dx && !dy) continue;
        var u = s[p + dy * w + dx];
        if (u > v || (u === v && (dy < 0 || (dy === 0 && dx < 0)))) { ok = false; break; }
      }
      if (ok) peaks.push([x, y, v]);
    }
    // tree mask: padded convex hull of the strongly active pixels (>= half of the median peak)
    var mask = null, hull = null;
    if (opts.useMask !== false && peaks.length >= 3) {
      var vs = peaks.map(function (q) { return q[2]; }).sort(function (a, b) { return a - b; });
      var ref = vs[Math.floor(vs.length * 0.1)], pts = peaks.filter(function (q) { return q[2] >= 0.3 * ref; })   // 10th percentile: dim far LEDs must not fall outside the hull of the bright near ones
        
        .map(function (q) { return [q[0], q[1]]; });
      var pad = Math.max(6, 0.03 * Math.max(w, h)), hh = convexHull(pts), pp = [];
      var dirs = [[1, 0], [0.7071, 0.7071], [0, 1], [-0.7071, 0.7071], [-1, 0], [-0.7071, -0.7071], [0, -1], [0.7071, -0.7071]];
      for (i = 0; i < hh.length; i++) for (var k = 0; k < 8; k++)
        pp.push([hh[i][0] + dirs[k][0] * pad, hh[i][1] + dirs[k][1] * pad]);
      if (pp.length >= 3) { hull = convexHull(pp); mask = fillPolygon(hull, w, h); }
    }
    // keep inside mask, strongest first, enforce min distance, cap count
    peaks.sort(function (a, b) { return b[2] - a[2]; });
    var minD2 = Math.pow(opts.minDist || 2, 2), maxC = opts.maxCands || 1000, out = [];
    for (i = 0; i < peaks.length && out.length < maxC; i++) {
      var q = peaks[i];
      if (mask && !mask[q[1] * w + q[0]]) continue;
      var near = false;
      for (var j = 0; j < out.length; j++) {
        var ddx = out[j].x - q[0], ddy = out[j].y - q[1];
        if (ddx * ddx + ddy * ddy < minD2) { near = true; break; }
      }
      if (near) continue;
      // centroid of the blurred activity above half the peak in a 5x5 window
      var sw = 0, sx = 0, sy = 0, half = med + 0.5 * (q[2] - med);
      for (var yy = q[1] - 2; yy <= q[1] + 2; yy++) for (var xx = q[0] - 2; xx <= q[0] + 2; xx++) {
        var t = s[yy * w + xx] - half;
        if (t > 0) { sw += t; sx += t * xx; sy += t * yy; }
      }
      out.push({ x: sw > 0 ? sx / sw : q[0], y: sw > 0 ? sy / sw : q[1], score: q[2] });
    }
    return { cands: out, mask: mask, hull: hull, thr: thr, med: med, sigma: sig };
  }

  /** Pixel offsets (dx,dy) of a filled disc of radius r. */
  function discOffsets(r) {
    var o = [];
    for (var dy = -r; dy <= r; dy++) for (var dx = -r; dx <= r; dx++)
      if (dx * dx + dy * dy <= r * r + 0.5) o.push([dx, dy]);
    return o;
  }
  /** Linear pixel indexes of the disc around each candidate (clamped inside the frame). */
  function discIndexes(cands, w, h, r) {
    var offs = discOffsets(r), res = [];
    cands.forEach(function (c) {
      var cx = Math.round(c.x), cy = Math.round(c.y), idx = [];
      offs.forEach(function (o) {
        var x = Math.min(w - 1, Math.max(0, cx + o[0])), y = Math.min(h - 1, Math.max(0, cy + o[1]));
        idx.push(y * w + x);
      });
      res.push(Int32Array.from(idx));
    });
    return res;
  }
  /** Mean brightness of each candidate disc in one gray frame, written into out (Float32Array). */
  function sampleDiscs(gray, discs, out) {
    for (var c = 0; c < discs.length; c++) {
      var d = discs[c], s = 0;
      for (var k = 0; k < d.length; k++) s += gray[d[k]];
      out[c] = s / d.length;
    }
    return out;
  }

  // ------------------------------------------------------------------ full-resolution refine + sampling
  /** Disc radius (full-res px) for sampling: 2 px at <= 1080p-ish, up to 3-4 px at 4K (PSF scales with resolution). */
  function discRadius(scale) { return Math.max(2, Math.min(4, Math.round(1.0 / Math.max(0.1, scale)))); }
  /** Half size of the refinement patch around a candidate (full-res px). */
  function refineRadius(scale) { return Math.max(4, Math.min(12, Math.round(2.0 / Math.max(0.1, scale)))); }

  /** Running min/max patches for each candidate: {r, size, min:[Uint8Array], max:[Uint8Array]}. */
  function newPatches(n, r) {
    var sz = (2 * r + 1) * (2 * r + 1), mn = [], mx = [];
    for (var i = 0; i < n; i++) { mn.push(new Uint8Array(sz).fill(255)); mx.push(new Uint8Array(sz)); }
    return { r: r, side: 2 * r + 1, min: mn, max: mx, frames: 0 };
  }
  /** Luma of an RGBA patch (side*side) into out (Uint8Array). */
  function patchGray(rgba, count, out) {
    for (var i = 0, j = 0; i < count; i++, j += 4) out[i] = (rgba[j] * 77 + rgba[j + 1] * 150 + rgba[j + 2] * 29) >> 8;
    return out;
  }
  /** Add one frame: readPatch(x, y, side) -> RGBA data for the square with top-left (x,y); fx,fy = full-res centres. */
  function addPatchFrame(P, fpos, readPatch) {
    var g = new Uint8Array(P.side * P.side);
    for (var c = 0; c < fpos.length; c++) {
      patchGray(readPatch(Math.round(fpos[c][0]) - P.r, Math.round(fpos[c][1]) - P.r, P.side), g.length, g);
      var mn = P.min[c], mx = P.max[c];
      for (var i = 0; i < g.length; i++) { var v = g[i]; if (v < mn[i]) mn[i] = v; if (v > mx[i]) mx[i] = v; }
    }
    P.frames++;
  }
  /** Sub-pixel full-res centre of the blinking blob in patch c (activity = max - min, blurred).
   *  Picks the peak closest to the patch centre among those >= 60 % of the strongest (a neighbour
   *  inside the patch must not steal the candidate).  Returns {x, y, peak, moved} in full-res px
   *  (cx,cy = integer patch centre) or null when the patch shows no activity. */
  function refineCentroid(P, c, cx, cy, minPeak) {
    var side = P.side, r = P.r, a = new Float32Array(side * side), i, x, y;
    for (i = 0; i < a.length; i++) a[i] = P.max[c][i] - P.min[c][i];
    var s = blur3(a, side, side), best = -1, bv = 0, top = 0;
    for (i = 0; i < s.length; i++) if (s[i] > top) top = s[i];
    if (top < (minPeak == null ? 5 : minPeak)) return null;
    var score = -1e9;
    for (y = 1; y < side - 1; y++) for (x = 1; x < side - 1; x++) {
      var p = y * side + x, v = s[p];
      if (v < 0.6 * top) continue;
      var ok = true;
      for (var dy = -1; dy <= 1 && ok; dy++) for (var dx = -1; dx <= 1; dx++) {
        if ((dx || dy) && s[p + dy * side + dx] > v) { ok = false; break; }
      }
      if (!ok) continue;
      var d2 = (x - r) * (x - r) + (y - r) * (y - r), sc = v - 0.5 * d2 * top / (r * r);
      if (sc > score) { score = sc; best = p; bv = v; }
    }
    if (best < 0) return null;
    var bx = best % side, by = (best / side) | 0, sw = 0, sx = 0, sy = 0, half = 0.5 * bv, rad = Math.max(2, Math.round(r / 2));
    for (y = Math.max(0, by - rad); y <= Math.min(side - 1, by + rad); y++)
      for (x = Math.max(0, bx - rad); x <= Math.min(side - 1, bx + rad); x++) {
        if ((x - bx) * (x - bx) + (y - by) * (y - by) > rad * rad + 0.5) continue;      // disc: keep a neighbour's tail out
        var t = s[y * side + x] - half;
        if (t > 0) { sw += t; sx += t * x; sy += t * y; }
      }
    var mx = sw > 0 ? sx / sw : bx, my = sw > 0 ? sy / sw : by;
    return { x: cx + mx - r, y: cy + my - r, peak: bv, moved: Math.hypot(mx - r, my - r) };
  }

  /** Mean luma of the disc (radius r) around each integer full-res centre.  readPatch as above. */
  function sampleFullRes(fpos, r, readPatch, out, disc) {
    var side = 2 * r + 1, g = new Uint8Array(side * side);
    disc = disc || discMask(r);
    for (var c = 0; c < fpos.length; c++) {
      patchGray(readPatch(Math.round(fpos[c][0]) - r, Math.round(fpos[c][1]) - r, side), g.length, g);
      var s = 0, k = 0;
      for (var i = 0; i < disc.length; i++) { s += g[disc[i]]; k++; }
      out[c] = s / k;
    }
    return out;
  }
  /** Indexes (into a (2r+1)^2 patch) of the filled disc of radius r. */
  function discMask(r) {
    var side = 2 * r + 1, o = [];
    for (var y = 0; y < side; y++) for (var x = 0; x < side; x++)
      if ((x - r) * (x - r) + (y - r) * (y - r) <= r * r + 0.5) o.push(y * side + x);
    return Int32Array.from(o);
  }

  // ------------------------------------------------------------------ motion compensation (hand-held phone)
  // Global similarity registration of every video frame against a reference frame, on a small (~288 px wide)
  // high-passed gray copy: coarse global translation search (1/4 scale, summed SAD over ~16 textured patches),
  // then per-patch sub-pixel SAD search (+-3 px) and a robust least-squares fit of (tx, ty, scale, roll).
  // The blinking LEDs are kept out of the registration: patches never cover candidate positions or very bright
  // pixels, and the fit throws away patches that disagree.  Cost ~1-2 ms/frame (see tests/test_blinkcam_motion.mjs).
  var REG_W = 288;             // registration image width
  var JUMP_FRAC = 0.02;        // frame-to-frame motion above this fraction of the frame width marks the frame invalid
  var DRIFT_FRAC = 0.08;       // drift away from a group's reference above this fraction of the width: invalid
  var REF_FRAMES = 6;          // detection frames whose minimum is the registration reference
  var BAD_FRAC = 0.25;         // more than this fraction of a group's frames invalid: replay the group

  /** Box-average downscale of a gray image (any size ratio <= 1). */
  function downscaleGray(src, sw, sh, dw, dh, out) {
    out = out || new Uint8Array(dw * dh);
    for (var y = 0; y < dh; y++) {
      var y0 = Math.floor(y * sh / dh), y1 = Math.max(y0 + 1, Math.floor((y + 1) * sh / dh));
      for (var x = 0; x < dw; x++) {
        var x0 = Math.floor(x * sw / dw), x1 = Math.max(x0 + 1, Math.floor((x + 1) * sw / dw)), s = 0;
        for (var yy = y0; yy < y1; yy++) { var row = yy * sw; for (var xx = x0; xx < x1; xx++) s += src[row + xx]; }
        out[y * dw + x] = (s / ((x1 - x0) * (y1 - y0)) + 0.5) | 0;
      }
    }
    return out;
  }
  /** out = g - boxmean_r(g) (a mean-free image: insensitive to exposure offset); no allocation. */
  function highPass(g, w, h, out, tmp, col, r) {
    var k = 2 * r + 1, x, y, acc, row;
    for (y = 0; y < h; y++) {
      row = y * w; acc = 0;
      for (x = -r; x <= r; x++) acc += g[row + (x < 0 ? 0 : (x >= w ? w - 1 : x))];
      for (x = 0; x < w; x++) {
        tmp[row + x] = acc;
        var xa = x + r + 1, xb = x - r;
        acc += g[row + (xa >= w ? w - 1 : xa)] - g[row + (xb < 0 ? 0 : xb)];
      }
    }
    var inv = 1 / (k * k);
    for (x = 0; x < w; x++) {
      acc = 0;
      for (y = -r; y <= r; y++) acc += tmp[(y < 0 ? 0 : (y >= h ? h - 1 : y)) * w + x];
      col[x] = acc;
    }
    for (y = 0; y < h; y++) {
      row = y * w;
      for (x = 0; x < w; x++) out[row + x] = g[row + x] - col[x] * inv;
      var ya = y + r + 1, yb = y - r, ra = (ya >= h ? h - 1 : ya) * w, rb = (yb < 0 ? 0 : yb) * w;
      for (x = 0; x < w; x++) col[x] += tmp[ra + x] - tmp[rb + x];
    }
  }

  /** Registrar for frames of rw x rh gray bytes.  setRef(gray) once; addMask(points) as candidates become known;
   *  estimate(gray) -> {ok, tx, ty, a, b, n, rms, ms} where (tx,ty) is the displacement of the image centre in
   *  registration pixels and the content at reference position p appears at p + [tx,ty] + [[a,-b],[b,a]] (p - centre). */
  function makeRegistrar(rw, rh, opts) {
    opts = opts || {};
    var Q = 2, PS = opts.patch || 20, CP = PS / Q, FR = opts.fineRadius || 2, MAXP = opts.maxPatches || 20, STEP = 2;
    var CR = opts.coarseRadius || 20, CT = opts.trackRadius || 6, CS = opts.seedRadius || 3, minRms = opts.minRms == null ? 2.0 : opts.minRms, MINP = opts.minPatches || 5;
    var cw = Math.floor(rw / Q), ch = Math.floor(rh / Q), np = rw * rh;
    var hpRef = new Float32Array(np), hpCur = new Float32Array(np), tmp = new Float32Array(np), col = new Float32Array(rw);
    var cRef = new Float32Array(cw * ch), cCur = new Float32Array(cw * ch), mask = new Uint8Array(np);
    var patches = [], hasRef = false, last = { tx: 0, ty: 0, a: 0, b: 0 }, nBad = 0, ccx = rw / 2, ccy = rh / 2;
    var maskPts = [], noiseSigma = 0;

    function down4(src, dst) {
      for (var y = 0; y < ch; y++) for (var x = 0; x < cw; x++) {
        var s = 0, p = y * Q * rw + x * Q;
        for (var j = 0; j < Q; j++) { var q = p + j * rw; for (var i = 0; i < Q; i++) s += src[q + i]; }
        dst[y * cw + x] = s / (Q * Q);
      }
    }
    function stamp(cx, cy, r) {
      var x0 = Math.max(0, Math.floor(cx - r)), x1 = Math.min(rw - 1, Math.ceil(cx + r));
      var y0 = Math.max(0, Math.floor(cy - r)), y1 = Math.min(rh - 1, Math.ceil(cy + r));
      for (var y = y0; y <= y1; y++) for (var x = x0; x <= x1; x++) mask[y * rw + x] = 1;
    }
    function buildMask() {
      mask.fill(0);
      var HI = opts.brightHp || 45, i;
      for (i = 0; i < np; i++) if (hpRef[i] > HI || hpRef[i] < -HI) stamp(i % rw, (i / rw) | 0, 3);   // very bright spots (LEDs ON in the reference)
      var mr = opts.maskR || 4;
      for (i = 0; i < maskPts.length; i++) stamp(maskPts[i][0], maskPts[i][1], mr);
    }
    function selectPatches() {
      buildMask();
      var W1 = rw + 1, E = new Float64Array(W1 * (rh + 1)), M = new Int32Array(W1 * (rh + 1)), x, y;
      for (y = 0; y < rh; y++) {
        var re = 0, rm = 0;
        for (x = 0; x < rw; x++) {
          var v = hpRef[y * rw + x];
          re += v * v; rm += mask[y * rw + x];
          E[(y + 1) * W1 + x + 1] = E[y * W1 + x + 1] + re;
          M[(y + 1) * W1 + x + 1] = M[y * W1 + x + 1] + rm;
        }
      }
      function box(A, x0, y0) { return A[(y0 + PS) * W1 + x0 + PS] - A[y0 * W1 + x0 + PS] - A[(y0 + PS) * W1 + x0] + A[y0 * W1 + x0]; }
      var gx = 4, gy = Math.max(3, Math.round(4 * rh / rw)), margin = 8, found = [];
      var cellW = (rw - 2 * margin) / gx, cellH = (rh - 2 * margin) / gy;
      function box3(x0, y0) { return E[(y0 + 3) * W1 + x0 + 3] - E[y0 * W1 + x0 + 3] - E[(y0 + 3) * W1 + x0] + E[y0 * W1 + x0]; }
      // a patch whose energy is one tiny spot (a blinking LED, a lit bulb) is no registration feature
      function spread(f) {
        var tot = box(E, f.x, f.y), mx = 0;
        for (var j = 0; j + 3 <= PS; j++) for (var i = 0; i + 3 <= PS; i++) { var v = box3(f.x + i, f.y + j); if (v > mx) mx = v; }
        return mx <= 0.6 * tot;
      }
      for (var cy = 0; cy < gy; cy++) for (var cx = 0; cx < gx; cx++) {
        var bx = Math.floor((margin + cx * cellW) / Q) * Q, by = Math.floor((margin + cy * cellH) / Q) * Q, top = [];     // patches sit on the 1/4-scale grid
        for (y = by; y + PS <= Math.min(rh - margin, by + cellH + PS - Q); y += Q) {
          for (x = bx; x + PS <= Math.min(rw - margin, bx + cellW + PS - Q); x += Q) {
            if (box(M, x, y) > 0.1 * PS * PS) continue;
            var en = box(E, x, y) / (PS * PS);
            if (Math.sqrt(en) < Math.max(minRms, 2.2 * noiseSigma)) continue;     // texture must stand out of the noise
            top.push({ x: x, y: y, en: en });
          }
        }
        top.sort(function (p, q) { return q.en - p.en; });
        for (var ti = 0; ti < Math.min(top.length, 6); ti++) if (spread(top[ti])) { found.push(top[ti]); break; }
      }
      found.sort(function (p, q) { return q.en - p.en; });
      patches = found.slice(0, MAXP).map(function (f) {
        var idx = [], rv = [], cidx = [], crv = [], i, j;
        for (j = 0; j < PS; j += STEP) for (i = 0; i < PS; i += STEP) {
          var p = (f.y + j) * rw + f.x + i;
          if (!mask[p]) { idx.push(p); rv.push(hpRef[p]); }
        }
        for (j = 0; j < CP; j++) for (i = 0; i < CP; i++) {
          var okc = true;
          for (var jj = 0; jj < Q && okc; jj++) for (var ii = 0; ii < Q; ii++) if (mask[(f.y + j * Q + jj) * rw + f.x + i * Q + ii]) { okc = false; break; }
          if (okc && ((i + j) & 1) === 0) { var cp = (f.y / Q + j) * cw + f.x / Q + i; cidx.push(cp); crv.push(cRef[cp]); }
        }
        return { x: f.x, y: f.y, u: f.x + PS / 2 - ccx, v: f.y + PS / 2 - ccy, idx: Int32Array.from(idx), rv: Float32Array.from(rv),
                 cidx: Int32Array.from(cidx), crv: Float32Array.from(crv), cx0: f.x / Q, cy0: f.y / Q };
      });
    }
    function setRef(gray) {
      highPass(gray, rw, rh, hpRef, tmp, col, 3); down4(hpRef, cRef);
      var ab = new Float32Array(np);
      for (var ai = 0; ai < np; ai++) ab[ai] = hpRef[ai] < 0 ? -hpRef[ai] : hpRef[ai];
      noiseSigma = quantile(ab, 0.25) / 0.3186;           // sensor noise level (the flat parts of the picture)
      hasRef = true; maskPts = []; last = { tx: 0, ty: 0, a: 0, b: 0 }; nBad = 0;
      selectPatches();
    }
    function addMask(pts) {            // pts [[x,y]] in registration px
      for (var i = 0; i < pts.length; i++) maskPts.push(pts[i]);
      if (hasRef) selectPatches();
    }
    function solve4(A, b) {            // Gaussian elimination, 4x4, partial pivot; null when singular
      var n = 4, i, j, k;
      for (i = 0; i < n; i++) {
        var p = i;
        for (j = i + 1; j < n; j++) if (Math.abs(A[j][i]) > Math.abs(A[p][i])) p = j;
        if (Math.abs(A[p][i]) < 1e-9) return null;
        var t = A[i]; A[i] = A[p]; A[p] = t; var tb = b[i]; b[i] = b[p]; b[p] = tb;
        for (j = i + 1; j < n; j++) {
          var f = A[j][i] / A[i][i];
          for (k = i; k < n; k++) A[j][k] -= f * A[i][k];
          b[j] -= f * b[i];
        }
      }
      var x = [0, 0, 0, 0];
      for (i = n - 1; i >= 0; i--) { var s = b[i]; for (j = i + 1; j < n; j++) s -= A[i][j] * x[j]; x[i] = s / A[i][i]; }
      return x;
    }
    /** least squares tx,ty,a,b from the points [{u,v,dx,dy}] (weights 1) */
    function fit(pts) {
      var A = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], b = [0, 0, 0, 0], i, r, c;
      for (i = 0; i < pts.length; i++) {
        var p = pts[i], rows = [[[1, 0, p.u, -p.v], p.dx], [[0, 1, p.v, p.u], p.dy]];
        for (var q = 0; q < 2; q++) { var row = rows[q][0], y = rows[q][1];
          for (r = 0; r < 4; r++) { for (c = 0; c < 4; c++) A[r][c] += row[r] * row[c]; b[r] += row[r] * y; } }
      }
      return solve4(A, b);
    }
    function estimate(gray, seed) {
      var t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
      var res = { ok: false, tx: last.tx, ty: last.ty, a: last.a, b: last.b, n: 0, rms: 0, ms: 0, patches: patches.length };
      if (!hasRef || patches.length < MINP) return res;
      highPass(gray, rw, rh, hpCur, tmp, col, 3); down4(hpCur, cCur);
      var i, k, j, p, ox, oy;
      // ---- coarse global translation (1/4 scale)
      var rad = nBad >= 1 ? Math.min(CR, (Math.min(cw, ch) >> 1) - CP) : (seed ? CS : CT);   // tracking: +-12 px around the last pose (+-4 around a gyro prediction); after a miss: +-40 px
      var sd = seed || last;
      var c0x = Math.round(sd.tx / Q), c0y = Math.round(sd.ty / Q), side = 2 * rad + 1;
      var cost = new Float32Array(side * side).fill(Infinity), bi = -1, bc = Infinity;
      for (oy = -rad; oy <= rad; oy++) for (ox = -rad; ox <= rad; ox++) {
        var OX = c0x + ox, OY = c0y + oy, sum = 0, cnt = 0, used = 0, off = OY * cw + OX;
        for (i = 0; i < patches.length; i++) {
          p = patches[i];
          if (p.cx0 + OX < 0 || p.cy0 + OY < 0 || p.cx0 + OX + CP > cw || p.cy0 + OY + CP > ch) continue;
          used++;
          for (k = 0; k < p.cidx.length; k++) { var d = p.crv[k] - cCur[p.cidx[k] + off]; sum += d < 0 ? -d : d; }
          cnt += p.cidx.length;
        }
        if (used < Math.max(MINP, 0.4 * patches.length) || !cnt) continue;
        var cs = sum / cnt;
        cost[(oy + rad) * side + ox + rad] = cs;
        if (cs < bc) { bc = cs; bi = (oy + rad) * side + ox + rad; }
      }
      if (bi < 0) { nBad++; res.ms = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0; return res; }
      var bxo = bi % side, byo = (bi / side) | 0;
      function para(m, c, pl) { var den = m - 2 * c + pl; return den > 1e-9 ? 0.5 * (m - pl) / den : 0; }
      var sx = 0, sy = 0;
      if (bxo > 0 && bxo < side - 1 && isFinite(cost[bi - 1]) && isFinite(cost[bi + 1])) sx = para(cost[bi - 1], cost[bi], cost[bi + 1]);
      if (byo > 0 && byo < side - 1 && isFinite(cost[bi - side]) && isFinite(cost[bi + side])) sy = para(cost[bi - side], cost[bi], cost[bi + side]);
      var g0x = (c0x + bxo - rad + sx) * Q, g0y = (c0y + byo - rad + sy) * Q;       // reg px
      // ---- fine per-patch search around the coarse estimate
      var ix = Math.round(g0x), iy = Math.round(g0y), fs = 2 * FR + 1, pts = [], sad = new Float32Array(fs * fs);
      for (i = 0; i < patches.length; i++) {
        p = patches[i];
        var tot = 0, nv = 0, best = Infinity, bk = -1;
        sad.fill(Infinity);
        for (oy = -FR; oy <= FR; oy++) for (ox = -FR; ox <= FR; ox++) {
          var X = ix + ox, Y = iy + oy;
          if (p.x + X < 0 || p.y + Y < 0 || p.x + X + PS > rw || p.y + Y + PS > rh) continue;
          var o2 = Y * rw + X, s2 = 0;
          for (k = 0; k < p.idx.length; k++) { var dd = p.rv[k] - hpCur[p.idx[k] + o2]; s2 += dd < 0 ? -dd : dd; }
          s2 /= p.idx.length;
          var si = (oy + FR) * fs + ox + FR;
          sad[si] = s2; tot += s2; nv++;
          if (s2 < best) { best = s2; bk = si; }
        }
        if (bk < 0 || nv < 0.6 * fs * fs) continue;
        var bx = bk % fs, by = (bk / fs) | 0;
        if (bx === 0 || by === 0 || bx === fs - 1 || by === fs - 1) continue;          // minimum at the window edge: unreliable
        if (best > 0.8 * tot / nv) continue;                                           // no distinct minimum (flat / repetitive)
        var fx = 0, fy = 0;
        if (isFinite(sad[bk - 1]) && isFinite(sad[bk + 1])) fx = para(sad[bk - 1], sad[bk], sad[bk + 1]);
        if (isFinite(sad[bk - fs]) && isFinite(sad[bk + fs])) fy = para(sad[bk - fs], sad[bk], sad[bk + fs]);
        pts.push({ u: p.u, v: p.v, dx: ix + bx - FR + fx, dy: iy + by - FR + fy });
      }
      // ---- robust similarity fit
      var inl = pts, sol = null, rms = 0;
      function residOf(q, s) { return Math.hypot(q.dx - (s[0] + s[2] * q.u - s[3] * q.v), q.dy - (s[1] + s[3] * q.u + s[2] * q.v)); }
      for (var it = 0; it < 3 && inl.length >= 4; it++) {
        sol = fit(inl);
        if (!sol) break;
        var resid = pts.map(function (q) { return residOf(q, sol); });
        var sorted = resid.slice().sort(function (a, b) { return a - b; });
        var th = Math.max(0.5, 2.5 * sorted[sorted.length >> 1]);
        var nxt = pts.filter(function (q, m) { return resid[m] <= th; });
        if (nxt.length === inl.length) break;
        inl = nxt;
      }
      if (inl.length >= 4) {
        sol = fit(inl);
        if (sol) rms = Math.sqrt(inl.reduce(function (s, q) { var r = residOf(q, sol); return s + r * r; }, 0) / inl.length);
      } else sol = null;
      res.n = inl.length; res.rms = rms;
      if (sol && inl.length >= MINP && inl.length >= 0.25 * patches.length && rms < 0.8 && Math.abs(sol[2]) < 0.05 && Math.abs(sol[3]) < 0.06) {
        res.ok = true; res.tx = sol[0]; res.ty = sol[1]; res.a = sol[2]; res.b = sol[3];
        last = { tx: res.tx, ty: res.ty, a: res.a, b: res.b }; nBad = 0;
      } else nBad++;
      res.ms = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
      return res;
    }
    return { setRef: setRef, addMask: addMask, estimate: estimate, hasRef: function () { return hasRef; },
             patchCount: function () { return patches.length; }, width: rw, height: rh,
             available: function () { return hasRef && patches.length >= MINP; } };
  }

  /** Full-resolution view of the registrar: wraps registration px -> video px, judges frames (jump / drift) and
   *  keeps a short history for the steadiness indicator.  update(regGray) -> m {ok, unknown, dx, dy (centre
   *  displacement, video px), a, b, jump, ms}; at(m, x, y) -> [dx, dy] at video position (x,y). */
  function makeMotion(reg, vw, vh, opts) {
    opts = opts || {};
    var G = opts.gyro || null;
    var k = reg.width / vw, prev = null, hist = [], msSum = 0, msMax = 0, nEst = 0, tries = 0, okSeen = 0, disabled = false;
    var cur = null, curLocked = false, prevT = null, gyroRun = 0;           // cur: pose of the previous frame (image lock or gyro)
    var gs = { frames: 0, only: 0, spikes: 0, seeded: 0 };
    function gyroOn() { try { return !!(G && G.status && G.status().active); } catch (_) { return false; } }
    var self = {
      reg: reg, vw: vw, vh: vh, ready: false, gyroOn: gyroOn,
      /** tPerf: frame time on the performance.now() clock (for the gyro); optional */
      update: function (gray, tPerf) {
        var pred = null, spike = false, seed = null, useG = tPerf != null && prevT != null && gyroOn();
        if (useG) {
          try { pred = G.predict(prevT, tPerf); spike = !!G.spike(prevT, tPerf); } catch (_) { pred = null; }
          gs.frames++;
          if (pred && cur && isFinite(pred.dx) && isFinite(pred.dy)) seed = { tx: (cur.dx + pred.dx) * k, ty: (cur.dy + pred.dy) * k };
        }
        if (seed) gs.seeded++;
        var e = reg.estimate(gray, seed), m;
        if (!disabled && reg.available()) {                    // a registrar that never locks (nothing steady to track) is switched off
          tries++; if (e.ok) okSeen++;
          if (tries >= 15 && !okSeen) disabled = true;
        }
        if (disabled || !reg.available()) { m = { ok: true, unknown: true, dx: 0, dy: 0, a: 0, b: 0, jump: 0, ms: e.ms }; curLocked = false; }
        else {
          m = { ok: e.ok, unknown: false, dx: e.tx / k, dy: e.ty / k, a: e.a, b: e.b, jump: 0, ms: e.ms, n: e.n, rms: e.rms };
          if (e.ok) {
            if (prev) m.jump = Math.hypot(m.dx - prev.dx, m.dy - prev.dy);
            // refine the gyro's field of view from the image registration (only between two image-locked frames)
            if (useG && pred && curLocked && cur) { try { G.calibrate(prevT, tPerf, m.dx - cur.dx, m.dy - cur.dy); } catch (_) { /* optional */ } }
            prev = m; cur = m; curLocked = true; gyroRun = 0;
          } else {
            // image lock lost: a gyro-only pose, but only while the gyro has agreed with the image (< 1 px) and is
            // confident, for a few frames at most; such frames are flagged (gyroOnly) and never count as image-locked
            var st = null; try { st = G && G.status ? G.status() : null; } catch (_) { st = null; }
            if (useG && pred && cur && st && st.agree_px != null && st.agree_px < 1 && pred.conf >= 0.7 && gyroRun < 4 && !spike) {
              gyroRun++; gs.only++;
              m = { ok: true, unknown: false, gyroOnly: true, dx: cur.dx + pred.dx, dy: cur.dy + pred.dy, a: cur.a,
                    b: cur.b + (pred.roll_deg || 0) * Math.PI / 180, jump: Math.hypot(pred.dx, pred.dy), ms: e.ms, n: 0 };
              cur = m; curLocked = false;
            } else { curLocked = false; gyroRun = 0; }
          }
        }
        if (spike) { m.spike = true; gs.spikes++; }
        if (tPerf != null) prevT = tPerf;
        msSum += m.ms; msMax = Math.max(msMax, m.ms); nEst++;
        return m;
      },
      at: function (m, x, y) {
        var u = x - vw / 2, v = y - vh / 2;
        return [m.dx + m.a * u - m.b * v, m.dy + m.b * u + m.a * v];
      },
      /** frame validity relative to a group's reference pose {dx,dy} (null: the global reference) */
      judge: function (m, ref, driftFrac) {
        if (m.spike) return false;                           // the gyro saw a jerk: invalid before the image says so
        if (m.unknown) return true;
        if (!m.ok) return false;
        var drift = ref ? Math.hypot(m.dx - ref.dx, m.dy - ref.dy) : Math.hypot(m.dx, m.dy);
        m.drift = drift;
        return m.jump <= JUMP_FRAC * vw && drift <= (driftFrac || DRIFT_FRAC) * vw;
      },
      disabled: function () { return disabled; },
      gyroStats: function () {
        var st = null; try { st = G && G.status ? G.status() : null; } catch (_) { st = null; }
        return { used: !!st && !!st.active, frames: gs.frames, seeded: gs.seeded, gyro_only_frames: gs.only, spike_frames: gs.spikes, status: st };
      },
      stats: function () { return { frames: nEst, mean_ms: nEst ? Math.round(msSum / nEst * 100) / 100 : 0, max_ms: Math.round(msMax * 100) / 100 }; }
    };
    return self;
  }
  /** Steadiness light from the recent frames: {state: green|amber|red|none, drift_px, jump_px}. */
  function steadiness(hist, vw) {
    if (!hist.length) return { state: 'none', drift_px: 0, jump_px: 0 };
    var last = hist[hist.length - 1], bad = 0, jmax = 0;
    for (var i = 0; i < hist.length; i++) { if (!hist[i].valid) bad++; jmax = Math.max(jmax, hist[i].jump); }
    if (last.unknown) return { state: 'none', drift_px: 0, jump_px: 0 };
    var state = bad > 0 ? 'red' : (jmax > 0.007 * vw || last.drift > 0.05 * vw ? 'amber' : 'green');
    return { state: state, drift_px: Math.round(last.drift * 10) / 10, jump_px: Math.round(jmax * 10) / 10 };
  }
  /** Add a frame to the activity map through the full similarity pose: reference pixel (x,y) is read from
   *  the frame at (x,y) + [dx,dy]*scale + [[a,-b],[b,a]] (x - w/2, y - h/2), bilinear (nearest when fast is set:
   *  half a pixel of rounding error would turn every static edge of the room into 'activity'). */
  function addFrameWarp(acc, gray, dx, dy, a, b, scale, fast) {
    var w = acc.w, h = acc.h, mn = acc.min, mx = acc.max, ox = dx * scale, oy = dy * scale, hw = w / 2, hh = h / 2;
    var w1 = w - 1, h1 = h - 1;
    for (var y = 0; y < h; y++) {
      var v = y - hh, bx = ox - b * v, by = oy + a * v + y, row = y * w;
      for (var x = 0; x < w; x++) {
        var u = x - hw, sx = x + bx + a * u, sy = by + b * u, g;
        if (sx < 0 || sy < 0 || sx >= w1 || sy >= h1) continue;
        if (fast) g = gray[((sy + 0.5) | 0) * w + ((sx + 0.5) | 0)];
        else {
          var ix = sx | 0, iy = sy | 0, fx = sx - ix, fy = sy - iy, p = iy * w + ix;
          g = (gray[p] * (1 - fx) + gray[p + 1] * fx) * (1 - fy) + (gray[p + w] * (1 - fx) + gray[p + w + 1] * fx) * fy;
          g = (g + 0.5) | 0;
        }
        if (g < mn[row + x]) mn[row + x] = g;
        if (g > mx[row + x]) mx[row + x] = g;
      }
    }
    acc.frames++;
  }
  /** Add a frame to the activity map reading gray at (x + sx, y + sy): the map stays in reference coordinates. */
  function addFrameShift(acc, gray, sx, sy) {
    var w = acc.w, h = acc.h, mn = acc.min, mx = acc.max;
    var x0 = Math.max(0, -sx), x1 = Math.min(w, w - sx), y0 = Math.max(0, -sy), y1 = Math.min(h, h - sy);
    for (var y = y0; y < y1; y++) {
      var o = y * w, s = (y + sy) * w + sx;
      for (var x = x0; x < x1; x++) {
        var v = gray[s + x];
        if (v < mn[o + x]) mn[o + x] = v;
        if (v > mx[o + x]) mx[o + x] = v;
      }
    }
    acc.frames++;
  }

  // ------------------------------------------------------------------ clock sync
  function epochNow() { return performance.timeOrigin + performance.now(); }

  /** Estimate server - phone epoch ms from a few round-trips (min-RTT sample wins). */
  async function syncClock(api, rounds) {
    var best = null, i;
    for (i = 0; i < (rounds || TIME_ROUNDTRIPS); i++) {
      var a = epochNow(), r = await api.time(), b = epochNow();
      var rtt = b - a, off = r.t_ms - (a + b) / 2;
      if (!best || rtt < best.rtt) best = { rtt: rtt, offset: off };
    }
    return best;
  }

  // ------------------------------------------------------------------ camera
  var state = { video: null };

  function open(videoEl, opts) {
    if (root.MapCam && root.MapCam.open)
      return root.MapCam.open(videoEl, opts).then(function (r) { state.video = videoEl; return r; });
    opts = opts || {};
    return navigator.mediaDevices.getUserMedia({
      audio: false, video: { facingMode: { ideal: opts.facingMode || 'environment' },
        width: { ideal: 3840 }, height: { ideal: 2160 }, frameRate: { ideal: 30 } }
    }).then(function (stream) {
      videoEl.setAttribute('playsinline', ''); videoEl.muted = true; videoEl.srcObject = stream;
      state.video = videoEl; state.stream = stream;
      return videoEl.play();
    }).then(function () { return { width: videoEl.videoWidth, height: videoEl.videoHeight, locked: {} }; });
  }
  function close() {
    if (root.MapCam && root.MapCam.close && !state.stream) root.MapCam.close();
    if (state.stream) state.stream.getTracks().forEach(function (t) { t.stop(); });
    state.stream = null; state.video = null;
  }

  function sleep(ms) { return new Promise(function (r) { setTimeout(r, ms); }); }
  function abortCheck(signal) {
    if (signal && signal.aborted) { var e = new Error('aborted'); e.name = 'AbortError'; throw e; }
  }

  /** Calls cb(frameEpochMs) for every new video frame until stop() is called. */
  function frameLoop(video, cb) {
    var stopped = false;
    function viaRvfc(now, meta) {
      if (stopped) return;
      var t = meta && meta.captureTime ? meta.captureTime : (meta && meta.expectedDisplayTime ? meta.expectedDisplayTime : now);
      cb(performance.timeOrigin + t);
      video.requestVideoFrameCallback(viaRvfc);
    }
    var lastMedia = -1;
    function viaRaf(now) {
      if (stopped) return;
      if (video.currentTime !== lastMedia) { lastMedia = video.currentTime; cb(performance.timeOrigin + now); }
      requestAnimationFrame(viaRaf);
    }
    if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(viaRvfc);
    else requestAnimationFrame(viaRaf);
    return function stop() { stopped = true; };
  }

  function drawOverlay(cv, vw, vh, cands, scale, hull, decodedLabel) {
    if (!cv) return;
    if (cv.width !== vw || cv.height !== vh) { cv.width = vw; cv.height = vh; }
    var g = cv.getContext('2d'), lw = Math.max(2, vw / 400);
    g.clearRect(0, 0, vw, vh);
    if (hull) {
      g.strokeStyle = 'rgba(255,200,0,0.8)'; g.lineWidth = lw; g.beginPath();
      hull.forEach(function (p, i) { var x = (p[0] + 0.5) / scale, y = (p[1] + 0.5) / scale; i ? g.lineTo(x, y) : g.moveTo(x, y); });
      g.closePath(); g.stroke();
    }
    g.fillStyle = '#40ff90';
    cands.forEach(function (c) { g.beginPath(); g.arc((c.x + 0.5) / scale, (c.y + 0.5) / scale, lw * 1.3, 0, 6.2832); g.fill(); });
  }

  /** Shrink an upload: sample times relative to the first sample (the base moves into the
   *  clock offset: server = t + offset), brightness as integers.  Returns {tracks, offset}. */
  function compactTracks(tracks, offset) {
    var base = Infinity, i, j;
    for (i = 0; i < tracks.length; i++) if (tracks[i].samples.length) base = Math.min(base, tracks[i].samples[0][0]);
    if (!isFinite(base)) base = 0;
    base = Math.floor(base);
    return { offset: offset + base, tracks: tracks.map(function (t) {
      var s = new Array(t.samples.length);
      for (j = 0; j < s.length; j++) s[j] = [Math.round(t.samples[j][0] - base), Math.round(t.samples[j][1])];
      return { x: Math.round(t.x * 10) / 10, y: Math.round(t.y * 10) / 10, group: t.group || 0, samples: s };
    }) };
  }

  // ------------------------------------------------------------------ images for the debug dump
  function scaledCanvas(src, sw, sh, maxLong, doc) {
    var k = Math.min(1, maxLong / Math.max(sw, sh)), c = doc.createElement('canvas');
    c.width = Math.max(1, Math.round(sw * k)); c.height = Math.max(1, Math.round(sh * k));
    c.getContext('2d').drawImage(src, 0, 0, c.width, c.height);
    return c;
  }
  function b64Of(canvas, type, q) {
    var u = canvas.toDataURL(type, q);
    return u.slice(u.indexOf(',') + 1);
  }

  // ------------------------------------------------------------------ run
  function nowMs() { return performance.now(); }
  function median(a) { var b = a.slice().sort(function (x, y) { return x - y; }); return b.length ? b[b.length >> 1] : 0; }

  /** Per-frame cost (ms) of the detection path and of the full-res candidate-patch path. */
  async function probeCost(video, dims, nCand, frames) {
    var det = [], full = [], i, k;
    var dc = document.createElement('canvas'); dc.width = dims.w; dc.height = dims.h;
    var dx = dc.getContext('2d', { willReadFrequently: true }), g = new Uint8Array(dims.w * dims.h);
    var fc = null, fx = null;
    if (dims.scale < 0.999) { fc = document.createElement('canvas'); fc.width = dims.vw; fc.height = dims.vh; fx = fc.getContext('2d', { willReadFrequently: true }); }
    var side = 2 * discRadius(dims.scale) + 1;
    for (i = 0; i < frames; i++) {
      await sleep(34);
      var t0 = nowMs();
      dx.drawImage(video, 0, 0, dims.w, dims.h); toGray(dx.getImageData(0, 0, dims.w, dims.h).data, g.length, g);
      det.push(nowMs() - t0);
      if (fx) {
        t0 = nowMs();
        fx.drawImage(video, 0, 0, dims.vw, dims.vh);
        for (k = 0; k < nCand; k++) fx.getImageData((k * 37) % Math.max(1, dims.vw - side), (k * 53) % Math.max(1, dims.vh - side), side, side);
        full.push(nowMs() - t0);
      }
    }
    return { det: median(det), full: fx ? median(full) : 0 };
  }

  async function run(o) {
    var video = o.video || state.video;
    if (!video) throw new Error('Call BlinkCam.open() first');
    var api = o.api, signal = o.signal, prog = o.onProgress || function () {}, t00 = nowMs();
    var doc = o.document || (typeof document !== 'undefined' ? document : root.document);
    var notes = [], stopLoop = null, rec = null;
    var dims = null, cv = null, cx = null, gray = null, fc = null, fx = null, fullRes = true;
    var useMotion = o.motion !== false, maxReplays = o.maxReplays == null ? 3 : o.maxReplays;
    var rc = null, rx = null, regBuf = null, rw = 0, rh = 0;

    function setup() {
      var vw = video.videoWidth, vh = video.videoHeight;
      var w = Math.min(DET_W, vw), h = Math.round(vh * w / vw);
      dims = { vw: vw, vh: vh, w: w, h: h, scale: w / vw, n: w * h };
      cv = doc.createElement('canvas'); cv.width = w; cv.height = h;
      cx = cv.getContext('2d', { willReadFrequently: true });
      gray = new Uint8Array(dims.n);
      fc = null; fx = null;
      if (dims.scale < 0.999) {
        fc = doc.createElement('canvas'); fc.width = vw; fc.height = vh;
        fx = fc.getContext('2d', { willReadFrequently: true });
      }
      rw = Math.min(REG_W, vw); rh = Math.round(vh * rw / vw);
      rc = doc.createElement('canvas'); rc.width = rw; rc.height = rh;
      rx = rc.getContext('2d', { willReadFrequently: true });
      regBuf = new Uint8Array(rw * rh);
    }
    setup();
    try {
      prog({ phase: 'sync', frac: 0 });
      var clk = await syncClock(api);
      abortCheck(signal);
      // can the phone keep >= FPS_MIN sampling at this resolution?  If not: 1080p, then detection-res sampling
      var budget = 1000 / FPS_MIN, cost = o.probe ? await o.probe(dims) : await probeCost(video, dims, 120, 10);
      var cost0 = cost, fellBack = null;
      if (Math.max(cost.det, cost.full) > budget && Math.max(dims.vw, dims.vh) > 1920 &&
          root.MapCam && root.MapCam.limitResolution) {
        await root.MapCam.limitResolution(1920, 1080);
        var was = dims.vw + 'x' + dims.vh;
        setup();
        cost = o.probe ? await o.probe(dims) : await probeCost(video, dims, 120, 10);
        fellBack = was + ' -> ' + dims.vw + 'x' + dims.vh;
        notes.push('Too slow at ' + was + ' (' + Math.round(Math.max(cost0.det, cost0.full)) + ' ms/frame); using ' + dims.vw + 'x' + dims.vh + ' instead.');
        prog({ phase: 'note', frac: 0, note: notes[notes.length - 1] });
      }
      if (cost.full > budget && fx) {
        fullRes = false;
        notes.push('Full-resolution sampling too slow (' + Math.round(cost.full) + ' ms/frame); sampling at the detection resolution.');
        prog({ phase: 'note', frac: 0, note: notes[notes.length - 1] });
      }
      var vw = dims.vw, vh = dims.vh, w = dims.w, h = dims.h, scale = dims.scale, n = dims.n, kReg = rw / vw;
      var useFull = fullRes && !!fx;
      var rDisc = useFull ? discRadius(scale) : 2, discM = discMask(rDisc), rRef = refineRadius(scale);
      function readFull(x, y, side) { return fx.getImageData(x, y, side, side).data; }

      // record the raw video (same stream/resolution as the scan) + frame timing; the upload runs after the scan
      try { if (o.record !== false && root.ScanRecorder) rec = root.ScanRecorder.begin(video, { view: o.view, mode: 'blink', extra: o.recordMeta }); } catch (_) { rec = null; }
      var sch = await api.start(o.view);
      var clockOffset = clk.offset;                    // server - phone, ms
      if (rec) rec.annotate({ session_id: sch.session_id || sch.session || null, schedule: sch, clock_offset_ms: clockOffset });
      var symMs = sch.symbol_ms, P = sch.symbols_per_repeat, R = sch.repeats, G = sch.groups || 1;
      var pilotSym = sch.pilot_symbols || 0, slotSym = sch.slot_symbols || (pilotSym + R * P);
      var tStart = (sch.t_start_epoch_ms != null ? sch.t_start_epoch_ms : sch.t0_epoch_ms - pilotSym * symMs) - clockOffset;
      var slotMs = slotSym * symMs;
      var m = sch.group_size || Math.ceil((sch.n || 300) / G);
      function newGroup(g, s0, serverT0) {
        return { g: g, s0: s0, t0: s0 + pilotSym * symMs, stage: 'wait', act: null, cands: null, fpos: null, patches: null,
                 tracks: null, buf: null, frames: 0, sampled: 0, refined: 0, hull: null, info: { candidates: 0 },
                 valid: 0, invalid: 0, jumps: 0, maxDrift: 0, poseRef: null, motLog: [], refT: null, serverT0: serverT0 || null };
      }
      var groups = [], best = [];
      for (var gg = 0; gg < G; gg++) { var st0 = newGroup(gg, tStart + gg * slotMs); groups.push(st0); best.push(st0); }
      var pass = { start: tStart, groups: groups, tEnd: tStart + G * slotMs + TAIL_SYM * symMs, first: true };
      var allStates = groups.slice();                  // every attempt, for the debug dump
      var hull0 = null;
      var snap = { dark: null, darkCv: null, frame: null, frameBright: -1 };
      var dark = { done: false };
      var frameCount = 0, lastT = 0, firstT = 0, doneFlag = false, safety = null, rejectPass = null;
      var refineEnd = pilotSym - 1.1, canRefine = useFull && (refineEnd - REFINE_SYM >= 1.2);
      var mmNew = null, refAcc = null, mo = null, regCached = false, hist = [], curSteady = { state: 'none', drift_px: 0, jump_px: 0 };
      var replays = [];

      var refRefT = 0, replayingGroup = null;
      var gy = null;                                   // optional gyro (window.Gyro, started by the Scan tap); image-only without it
      if (o.gyro !== false && root.Gyro && typeof root.Gyro.status === 'function') {
        gy = root.Gyro;
        try {
          var cc = root.MapCam && root.MapCam.current ? root.MapCam.current() : null;
          if (gy.setLens) gy.setLens((cc && (cc.kind || cc.label)) || o.lens || 'wide', vw, vh, vh >= vw);
        } catch (_) { /* optional */ }
      }
      function gyroActive() { try { return !!(gy && gy.status().active); } catch (_) { return false; } }
      function accumRef(rg, t) {
        var rmn = refAcc.min;
        for (var ri = 0; ri < rmn.length; ri++) if (rg[ri] < rmn[ri]) rmn[ri] = rg[ri];
        refAcc.k++; refAcc.ts += t;
      }
      function makeMo(rg, tNow) {
        var reg = makeRegistrar(rw, rh);
        reg.setRef(refAcc.min);
        mo = makeMotion(reg, vw, vh, { gyro: gy });
        refRefT = refAcc.ts / refAcc.k; refAcc = null;
        st0Note(reg);
        mmNew = mo.update(rg, tNow);
      }
      function st0Note(reg) {
        if (!reg.available()) notes.push('Motion compensation off: not enough steady detail in the picture (' + reg.patchCount() + ' usable patches).');
      }
      function getReg() {                              // small gray copy of the current frame (once per frame)
        if (!regCached) {
          rx.drawImage(video, 0, 0, rw, rh);
          toGray(rx.getImageData(0, 0, rw, rh).data, rw * rh, regBuf);
          regCached = true;
        }
        return regBuf;
      }
      function detGray() {
        cx.drawImage(video, 0, 0, w, h);
        toGray(cx.getImageData(0, 0, w, h).data, n, gray);
        return gray;
      }
      function collect() {                             // tracks + candidates of the chosen attempt of every group
        var tr = [], cc = [];
        best.forEach(function (st) { if (st.tracks) { tr.push.apply(tr, st.tracks); cc.push.apply(cc, st.fpos); } });
        return { tracks: tr, cands: cc };
      }
      function drawAll() {
        var cc = collect().cands;
        drawOverlay(o.overlayCanvas, vw, vh, cc.map(function (f) { return { x: f[0] * scale - 0.5, y: f[1] * scale - 0.5 }; }), scale, hull0);
      }
      function finishDetect(st) {
        var found = findCandidates(activityImage(st.act), w, h, { maxCands: Math.round(m * 3) + 10, minDist: 5 });
        st.hull = found.hull; st.found = found;
        st.cands = found.cands;
        st.fpos = st.cands.map(function (c) { return [(c.x + 0.5) / scale - 0.5, (c.y + 0.5) / scale - 0.5]; });
        st.info.candidates = st.cands.length; st.info.thr = Math.round(found.thr * 10) / 10;
        if (mo) {                                      // keep this group's LEDs (and glow) out of the registration
          mo.reg.addMask(st.fpos.map(function (f) { return [(f[0] + 0.5) * kReg - 0.5, (f[1] + 0.5) * kReg - 0.5]; }));
          st.info.reg_patches = mo.reg.patchCount();
        }
        if (canRefine) st.patches = newPatches(st.cands.length, rRef);
        st.stage = 'refine';
        if (st.g === 0 && !hull0) hull0 = found.hull;
        prog({ phase: 'candidates', frac: 0, group: st.g, candidates: st.cands.length });
      }
      function finishRefine(st) {
        if (st.patches) {
          for (var c = 0; c < st.fpos.length; c++) {
            var f = st.fpos[c], r = refineCentroid(st.patches, c, Math.round(f[0]), Math.round(f[1]), 5);
            if (r && r.moved <= rRef) { st.fpos[c] = [r.x, r.y]; st.refined++; }
          }
          st.info.refined = st.refined; st.patches = null;
        }
        st.tracks = st.fpos.map(function (f) {
          return { x: f[0], y: f[1], group: st.g, samples: [] };
        });
        st.rpos = st.fpos.map(function (f) { return [Math.round(f[0]), Math.round(f[1])]; });
        st.sp = st.fpos.map(function (f) { return [f[0], f[1]]; });
        st.buf = new Float32Array(st.cands.length);
        if (!useFull) st.dd = discIndexes(st.cands, w, h, 2);
        st.stage = 'sample';
        drawAll();
      }
      /** judge the frame for group st; logs it; returns validity */
      function judgeFrame(st, mm, t) {
        var v = mo ? mo.judge(mm, st.poseRef) : true;
        if (mo && mm.jump > JUMP_FRAC * vw) st.jumps++;
        if (mm && mm.gyroOnly && v) (st.gyroOnlyT = st.gyroOnlyT || []).push(Math.round(t));
        if (mm && mm.drift != null) st.maxDrift = Math.max(st.maxDrift, mm.drift);
        if (mo) st.motLog.push([Math.round(t - st.s0), Math.round(mm.dx * 10) / 10, Math.round(mm.dy * 10) / 10, v ? 1 : 0]);
        return v;
      }
      /** sample group st at time t.  mm: motion of this frame (null: no compensation), v: frame valid */
      function sampleGroup(st, t, mm, v) {
        if (!v) { st.invalid++; return; }
        var c, pos;
        if (mm && !mm.unknown) {
          var lim = useFull ? rDisc : 0;
          for (c = 0; c < st.fpos.length; c++) {
            var f = st.fpos[c], d = mo.at(mm, f[0], f[1]), q = st.sp[c];
            q[0] = Math.min(vw - 1 - lim, Math.max(lim, f[0] + d[0])); q[1] = Math.min(vh - 1 - lim, Math.max(lim, f[1] + d[1]));
          }
          pos = st.sp;
        } else pos = st.rpos;
        if (useFull) { fx.drawImage(video, 0, 0, vw, vh); sampleFullRes(pos, rDisc, readFull, st.buf, discM); }
        else {
          detGray();
          var dd = st.dd;
          if (pos === st.sp) dd = discIndexes(pos.map(function (q) { return { x: (q[0] + 0.5) * scale - 0.5, y: (q[1] + 0.5) * scale - 0.5 }; }), w, h, 2);
          sampleDiscs(gray, dd, st.buf);
        }
        var tr = Math.round(t * 10) / 10;
        for (c = 0; c < st.tracks.length; c++) st.tracks[c].samples.push([tr, Math.round(st.buf[c] * 10) / 10]);
        st.sampled++; st.valid++;
      }

      function playPass(ps) {
        pass = ps; doneFlag = false;
        var psSlots = ps.groups.length;
        return new Promise(function (resolve, reject) {
          rejectPass = reject;
          stopLoop = frameLoop(video, function (tPhone) {
            try {
              if (doneFlag) return;
              if (tPhone >= ps.tEnd) { doneFlag = true; resolve(); return; }
              frameCount++; lastT = tPhone; if (!firstT) firstT = tPhone;
              regCached = false;
              var gi = Math.floor((tPhone - ps.start) / slotMs);
              // before the first pilot: grab the dark reference frame (LEDs are off during the lead)
              if (gi < 0) {
                if (ps.first && !dark.done && tPhone > ps.start - 450 && tPhone < ps.start - 60) {
                  dark.done = true;
                  try { snap.darkCv = scaledCanvas(video, vw, vh, 1280, doc); snap.dark = b64Of(snap.darkCv, 'image/png'); } catch (_) { /* optional */ }
                }
                // the scan's motion reference: per-pixel minimum of the frames before the pilot (all LEDs off)
                if (useMotion && ps.first && !mo && tPhone > ps.start - 450) {
                  if (!refAcc) refAcc = { min: new Uint8Array(rw * rh).fill(255), k: 0, ts: 0 };
                  if (tPhone < ps.start - 60) accumRef(getReg(), tPhone);
                  else if (refAcc.k >= 3) makeMo(getReg(), tPhone - performance.timeOrigin);
                }
                return;
              }
              var needDet = false, needFull = false, cur = ps.groups[Math.min(gi, psSlots - 1)], prev = gi > 0 ? ps.groups[Math.min(gi - 1, psSlots - 1)] : null;
              var u = (tPhone - cur.s0) / symMs;
              if (gi >= psSlots) { cur = null; prev = ps.groups[psSlots - 1]; }
              // global motion of this frame relative to the scan's reference frame (once per frame)
              var mm = null;
              if (mo) {
                mm = mo.update(getReg(), tPhone - performance.timeOrigin);
              }
              // trailing samples of the previous slot
              if (prev && prev.stage === 'sample' && tPhone <= prev.t0 + R * P * symMs + TAIL_SYM * symMs) {
                var vp = mm ? judgeFrame(prev, mm, tPhone) : true;
                sampleGroup(prev, tPhone, mm, vp); needFull = true;
              } else if (prev && prev.stage === 'sample') prev.stage = 'done';
              if (!cur) return;
              if (cur.stage === 'wait' && u >= SKIP_SYM) {
                cur.stage = 'detect'; cur.act = newActivity(w, h);
                if (useMotion && !mo && !refAcc) refAcc = { min: new Uint8Array(rw * rh).fill(255), k: 0, ts: 0 };
                if (mo) {                                     // later groups / replays: same scan reference, own drift reference
                  cur.poseRef = mm && mm.ok ? { dx: mm.dx, dy: mm.dy } : { dx: 0, dy: 0 };
                  cur.refT = ps.first && cur.g === 0 ? refRefT : tPhone;
                }
              }
              if (refAcc && !mo && cur.stage === 'detect') {       // no lead frames (late start): take the first detection frames
                accumRef(getReg(), tPhone);
                if (refAcc.k >= REF_FRAMES) { makeMo(getReg(), tPhone - performance.timeOrigin); mm = mmNew; cur.poseRef = { dx: 0, dy: 0 }; cur.refT = refRefT; }
              }
              var vc = true;
              if (mo && cur.stage !== 'wait') {
                vc = judgeFrame(cur, mm, tPhone);
                hist.push({ valid: vc, jump: mm.jump || 0, drift: mm.drift || 0, unknown: !!mm.unknown });
                if (hist.length > 12) hist.shift();
                curSteady = steadiness(hist, vw);
              }
              if (cur.stage === 'detect') {
                if (u < FIND_SYM) {
                  var gd = detGray();
                  if (mo && !mm.unknown) {
                    if (vc) addFrameWarp(cur.act, gd, mm.dx, mm.dy, mm.a, mm.b, scale);
                    else cur.skipped = (cur.skipped || 0) + 1;
                  } else addFrame(cur.act, gd);
                  needDet = true; cur.frames++;
                  // pick the brightest early frame of group 0 as the "first full-res frame" for the debug dump
                  if (cur.g === 0 && u >= 1.2 && u < 3.4 && ps.first) {
                    var sum = 0, stp = 97; for (var q = 0; q < n; q += stp) sum += gray[q];
                    if (sum > snap.frameBright) { snap.frameBright = sum; try { snap.frame = b64Of(scaledCanvas(video, vw, vh, 1920, doc), 'image/jpeg', 0.85); } catch (_) { /* optional */ } }
                  }
                  prog({ phase: 'pilot', group: cur.g, groups: G, frac: Math.max(0, Math.min(1, (tPhone - tStart) / (G * slotMs))), steady: curSteady.state, drift_px: curSteady.drift_px, jump_px: curSteady.jump_px, gyro: gyroActive(), replaying_group: replayingGroup });
                  return;
                }
                finishDetect(cur);
              }
              if (cur.stage === 'refine') {
                if (u < refineEnd && u >= REFINE_SYM) {
                  if (cur.patches && vc) {
                    fx.drawImage(video, 0, 0, vw, vh);
                    var fp = cur.fpos;
                    if (mo && !mm.unknown) fp = cur.fpos.map(function (f) { var d = mo.at(mm, f[0], f[1]); return [Math.round(f[0]) + Math.round(d[0]), Math.round(f[1]) + Math.round(d[1])]; });
                    addPatchFrame(cur.patches, fp, readFull);
                  }
                  prog({ phase: 'refine', group: cur.g, groups: G, frac: (tPhone - tStart) / (G * slotMs), steady: curSteady.state, drift_px: curSteady.drift_px, jump_px: curSteady.jump_px, gyro: gyroActive(), replaying_group: replayingGroup });
                  return;
                }
                if (u >= refineEnd || !cur.patches) finishRefine(cur); else return;
              }
              if (cur.stage === 'sample') {
                if (tPhone >= cur.t0 - LEAD_SYM * symMs && !needFull) sampleGroup(cur, tPhone, mm, vc);
                prog({ phase: 'sampling', group: cur.g, groups: G, candidates: cur.cands.length, steady: curSteady.state, drift_px: curSteady.drift_px, jump_px: curSteady.jump_px, gyro: gyroActive(), replaying_group: replayingGroup,
                       frac: Math.max(0, Math.min(1, (tPhone - tStart) / (G * slotMs))) });
              }
            } catch (e) { reject(e); }
          });
          if (signal) signal.addEventListener('abort', function () {
            var e = new Error('aborted'); e.name = 'AbortError'; reject(e);
          }, { once: true });
          // safety net in case frames stop arriving
          safety = setTimeout(function () { if (!doneFlag) reject(new Error('camera frames stopped')); },
            (ps.tEnd - epochNow()) + 4000);
        }).then(function () { clearTimeout(safety); if (stopLoop) stopLoop(); stopLoop = null; },
                function (e) { clearTimeout(safety); throw e; });
      }

      await playPass(pass);
      // ---- groups that were shaken too much: play that group's slot again (once), keep the better attempt
      function badFrac(st) { var t = st.valid + st.invalid; return t ? st.invalid / t : 0; }
      if (mo && api.replay && maxReplays > 0) {
        var todo = best.filter(function (st) { return st.tracks && badFrac(st) > BAD_FRAC; })
          .sort(function (a, b) { return badFrac(b) - badFrac(a); }).slice(0, maxReplays).map(function (st) { return st.g; }).sort(function (a, b) { return a - b; });
        for (var ti = 0; ti < todo.length; ti++) {
          abortCheck(signal);
          var g = todo[ti], old = best[g];
          var note = 'Hold steadier — redoing group ' + (g + 1);
          notes.push(note);
          replayingGroup = g;
          prog({ phase: 'replay', group: g, groups: G, note: note, frac: 1, steady: curSteady.state, drift_px: curSteady.drift_px, jump_px: curSteady.jump_px, gyro: gyroActive(), replaying_group: replayingGroup });
          replayingGroup = g;
          var rs = await api.replay({ session: sch.session_id || sch.session || null, group: g });
          var rStart = (rs.t_start_epoch_ms != null ? rs.t_start_epoch_ms : rs.t0_epoch_ms - pilotSym * symMs) - clockOffset;
          var ns = newGroup(g, rStart, rs.t0_epoch_ms);
          allStates.push(ns);
          hist = [];
          await playPass({ start: rStart, groups: [ns], tEnd: rStart + slotMs + TAIL_SYM * symMs, first: false });
          var useNew = !!ns.tracks && (!old.tracks || badFrac(ns) <= badFrac(old));
          replays.push({ group: g, invalid_frac_before: Math.round(badFrac(old) * 1000) / 1000, invalid_frac_after: Math.round(badFrac(ns) * 1000) / 1000, used: useNew });
          if (useNew) best[g] = ns;
          replayingGroup = null;
          drawAll();
        }
      }
      var fps = (frameCount - 1) / Math.max(0.001, (lastT - firstT) / 1000);
      var col = collect(), tracks = col.tracks, allCands = col.cands;
      prog({ phase: 'upload', frac: 1, candidates: tracks.length });
      var pk = compactTracks(tracks, clockOffset);       // small upload: relative times, integer brightness
      var overlayB64 = null;
      try {                                              // dark frame brightened + candidate dots (server draws the labelled one)
        if (snap.darkCv) {
          var oc = doc.createElement('canvas'); oc.width = snap.darkCv.width; oc.height = snap.darkCv.height;
          var og = oc.getContext('2d'), ps2 = oc.width / vw;
          og.filter = 'brightness(1.5)'; og.drawImage(snap.darkCv, 0, 0); og.filter = 'none'; og.fillStyle = '#40ff90';
          allCands.forEach(function (f) { og.beginPath(); og.arc(f[0] * ps2, f[1] * ps2, 3, 0, 6.2832); og.fill(); });
          overlayB64 = b64Of(oc, 'image/png');
        }
      } catch (_) { /* optional */ }
      var t0Over = {}; best.forEach(function (st) { if (st.serverT0 != null) t0Over[st.g] = st.serverT0; });
      var regStats = mo ? mo.stats() : { frames: 0, mean_ms: 0, max_ms: 0 };
      var payload = { view: o.view, session: sch.session_id || sch.session || null,
        tracks: pk.tracks, frame_w: vw, frame_h: vh, clock_offset_ms: pk.offset,
        group_t0_ms: t0Over,
        group_info: best.map(function (g) {
          return Object.assign({ group: g.g, sampled_frames: g.sampled, pilot_frames: g.frames,
            valid_frames: g.valid, invalid_frames: g.invalid, invalid_frac: Math.round(badFrac(g) * 1000) / 1000,
            jump_frames: g.jumps, max_drift_px: Math.round(g.maxDrift * 10) / 10, ref_t_ms: g.refT != null ? Math.round(g.refT) : null,
            replayed: g.serverT0 != null, gyro_only_t_ms: g.gyroOnlyT || [] }, g.info);
        }),
        motion: allStates.filter(function (g) { return g.motLog.length; }).map(function (g) {
          return { group: g.g, replay: g.serverT0 != null, used: best[g.g] === g, fields: ['t_ms_from_slot', 'dx', 'dy', 'valid'], frames: g.motLog };
        }),
        replay_count: replays.length, replays: replays, registration_ms: regStats,
        gyro: mo ? mo.gyroStats() : { used: false },
        client: { width: vw, height: vh, det_w: w, det_h: h, scale: Math.round(scale * 1000) / 1000, full_res_sampling: useFull,
                  disc_r: rDisc, refine_r: useFull ? rRef : 0, fps: Math.round(fps * 10) / 10, notes: notes,
                  motion_comp: !!mo, reg_w: rw, reg_h: rh,
                  fell_back: fellBack, probe_ms: { det: Math.round(cost.det * 10) / 10, full: Math.round(cost.full * 10) / 10 },
                  camera: o.camera || (root.MapCam && root.MapCam.current ? root.MapCam.current() : null) },
        frame_jpg_b64: snap.frame, dark_png_b64: snap.dark, overlay_png_b64: overlayB64, keep: !!o.keep };
      var res = await api.finish(payload);
      prog({ phase: 'done', frac: 1, found: res && res.found, total: res && res.total });
      if (rec) {
        var dec = {}; if (res && typeof res === 'object') Object.keys(res).forEach(function (k) { var v = res[k]; if (v == null || typeof v !== 'object') dec[k] = v; });
        rec.end({ found: res && res.found, total: res && res.total, saved: !(res && res.saved === false), reason: res && res.reason,
                  candidates: tracks.length, fps: Math.round(fps * 10) / 10, replays: replays, notes: notes, decode: dec,
                  group_info: payload.group_info, client: payload.client, gyro: payload.gyro, registration_ms: payload.registration_ms });
        rec = null;
      }
      return { found: res && res.found, total: res && res.total, saved: !(res && res.saved === false),
               reason: res && res.reason, candidates: tracks.length, ms: Math.round(nowMs() - t00),
               notes: notes, width: vw, height: vh, fps: Math.round(fps * 10) / 10, replays: replays.length, payload: payload };
    } catch (e) {
      if (stopLoop) stopLoop();
      if (rec) { rec.end({ error: (e && e.message) || String(e), aborted: !!(e && e.name === 'AbortError') }); rec = null; }
      if (typeof safety !== 'undefined' && safety) clearTimeout(safety);
      try { await api.cancel(); } catch (_) { /* ignore */ }
      throw e;
    }
  }

  root.BlinkCam = {
    open: open, close: close, run: run,
    _internals: { toGray: toGray, newActivity: newActivity, addFrame: addFrame, activityImage: activityImage,
                  findCandidates: findCandidates, discIndexes: discIndexes, sampleDiscs: sampleDiscs,
                  syncClock: syncClock, blur3: blur3, frameLoop: frameLoop, epochNow: epochNow,
                  compactTracks: compactTracks, refineCentroid: refineCentroid, newPatches: newPatches,
                  addPatchFrame: addPatchFrame, sampleFullRes: sampleFullRes, discMask: discMask,
                  discRadius: discRadius, refineRadius: refineRadius, probeCost: probeCost,
                  downscaleGray: downscaleGray, highPass: highPass, makeRegistrar: makeRegistrar, makeMotion: makeMotion,
                  steadiness: steadiness, addFrameShift: addFrameShift, addFrameWarp: addFrameWarp, JUMP_FRAC: JUMP_FRAC, DRIFT_FRAC: DRIFT_FRAC, BAD_FRAC: BAD_FRAC }
  };
})(typeof window !== 'undefined' ? window : globalThis);
