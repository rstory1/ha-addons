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
    for (var i = 0; i < n; i++) a[i] = acc.max[i] - acc.min[i];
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
    var notes = [], stopLoop = null;
    var dims = null, cv = null, cx = null, gray = null, fc = null, fx = null, fullRes = true;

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
      var vw = dims.vw, vh = dims.vh, w = dims.w, h = dims.h, scale = dims.scale, n = dims.n;
      var useFull = fullRes && !!fx;
      var rDisc = useFull ? discRadius(scale) : 2, discM = discMask(rDisc), rRef = refineRadius(scale);
      var discsDet = null;                       // detection-res sampling (scale ~ 1 or fallback)
      function readFull(x, y, side) { return fx.getImageData(x, y, side, side).data; }

      var sch = await api.start(o.view);
      var clockOffset = clk.offset;                    // server - phone, ms
      var symMs = sch.symbol_ms, P = sch.symbols_per_repeat, R = sch.repeats, G = sch.groups || 1;
      var pilotSym = sch.pilot_symbols || 0, slotSym = sch.slot_symbols || (pilotSym + R * P);
      var tStart = (sch.t_start_epoch_ms != null ? sch.t_start_epoch_ms : sch.t0_epoch_ms - pilotSym * symMs) - clockOffset;
      var slotMs = slotSym * symMs, tEnd = tStart + G * slotMs + TAIL_SYM * symMs;
      var m = sch.group_size || Math.ceil((sch.n || 300) / G);
      var groups = [];
      for (var gg = 0; gg < G; gg++) {
        var s0 = tStart + gg * slotMs;
        groups.push({ g: gg, s0: s0, t0: s0 + pilotSym * symMs, stage: 'wait', act: null, cands: null, fpos: null, patches: null,
                      tracks: null, buf: null, frames: 0, sampled: 0, refined: 0, hull: null, info: { candidates: 0 } });
      }
      var tracks = [], allCands = [], hull0 = null;
      var snap = { dark: null, darkCv: null, frame: null, frameBright: -1 };
      var dark = { done: false };
      var frameCount = 0, lastT = 0, firstT = 0, doneFlag = false, safety = null;
      var refineEnd = pilotSym - 1.1, canRefine = useFull && (refineEnd - REFINE_SYM >= 1.2);

      function detGray() {
        cx.drawImage(video, 0, 0, w, h);
        toGray(cx.getImageData(0, 0, w, h).data, n, gray);
        return gray;
      }
      function finishDetect(st) {
        var found = findCandidates(activityImage(st.act), w, h, { maxCands: Math.round(m * 3) + 10, minDist: 5 });
        st.hull = found.hull; st.found = found;
        st.cands = found.cands;
        st.fpos = st.cands.map(function (c) { return [(c.x + 0.5) / scale - 0.5, (c.y + 0.5) / scale - 0.5]; });
        st.info.candidates = st.cands.length; st.info.thr = Math.round(found.thr * 10) / 10;
        if (canRefine) st.patches = newPatches(st.cands.length, rRef);
        st.stage = 'refine';
        if (st.g === 0) hull0 = found.hull;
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
        st.buf = new Float32Array(st.cands.length);
        if (!useFull) st.dd = discIndexes(st.cands, w, h, 2);
        st.stage = 'sample';
        tracks.push.apply(tracks, st.tracks);
        allCands.push.apply(allCands, st.fpos);
        drawOverlay(o.overlayCanvas, vw, vh, allCands.map(function (f) { return { x: f[0] * scale - 0.5, y: f[1] * scale - 0.5 }; }), scale, hull0);
      }
      function sampleGroup(st, t) {
        if (useFull) sampleFullRes(st.rpos, rDisc, readFull, st.buf, discM);
        else sampleDiscs(gray, st.dd, st.buf);
        var tr = Math.round(t * 10) / 10;
        for (var c = 0; c < st.tracks.length; c++) st.tracks[c].samples.push([tr, Math.round(st.buf[c] * 10) / 10]);
        st.sampled++;
      }

      var finished = new Promise(function (resolve, reject) {
        stopLoop = frameLoop(video, function (tPhone) {
          try {
            if (doneFlag) return;
            if (tPhone >= tEnd) { doneFlag = true; resolve(); return; }
            frameCount++; lastT = tPhone; if (!firstT) firstT = tPhone;
            var gi = Math.floor((tPhone - tStart) / slotMs);
            // before the first pilot: grab the dark reference frame (LEDs are off during the lead)
            if (gi < 0) {
              if (!dark.done && tPhone > tStart - 450 && tPhone < tStart - 60) {
                dark.done = true;
                try { snap.darkCv = scaledCanvas(video, vw, vh, 1280, doc); snap.dark = b64Of(snap.darkCv, 'image/png'); } catch (_) { /* optional */ }
              }
              return;
            }
            var needDet = false, needFull = false, cur = groups[Math.min(gi, G - 1)], prev = gi > 0 ? groups[Math.min(gi - 1, G - 1)] : null;
            var u = (tPhone - cur.s0) / symMs;
            if (gi >= G) { cur = null; prev = groups[G - 1]; }
            // trailing samples of the previous slot
            if (prev && prev.stage === 'sample' && tPhone <= prev.t0 + R * P * symMs + TAIL_SYM * symMs) {
              if (useFull) { fx.drawImage(video, 0, 0, vw, vh); } else detGray();
              sampleGroup(prev, tPhone); needFull = true;
            } else if (prev && prev.stage === 'sample') prev.stage = 'done';
            if (!cur) return;
            if (cur.stage === 'wait' && u >= SKIP_SYM) { cur.stage = 'detect'; cur.act = newActivity(w, h); }
            if (cur.stage === 'detect') {
              if (u < FIND_SYM) {
                addFrame(cur.act, detGray()); needDet = true; cur.frames++;
                // pick the brightest early frame of group 0 as the "first full-res frame" for the debug dump
                if (cur.g === 0 && u >= 1.2 && u < 3.4) {
                  var sum = 0, st = 97; for (var q = 0; q < n; q += st) sum += gray[q];
                  if (sum > snap.frameBright) { snap.frameBright = sum; try { snap.frame = b64Of(scaledCanvas(video, vw, vh, 1920, doc), 'image/jpeg', 0.85); } catch (_) { /* optional */ } }
                }
                prog({ phase: 'pilot', group: cur.g, groups: G, frac: Math.max(0, Math.min(1, (tPhone - tStart) / (G * slotMs))) });
                return;
              }
              finishDetect(cur);
            }
            if (cur.stage === 'refine') {
              if (u < refineEnd && u >= REFINE_SYM) {
                if (cur.patches) { fx.drawImage(video, 0, 0, vw, vh); addPatchFrame(cur.patches, cur.fpos, readFull); }
                prog({ phase: 'refine', group: cur.g, groups: G, frac: (tPhone - tStart) / (G * slotMs) });
                return;
              }
              if (u >= refineEnd || !cur.patches) finishRefine(cur); else return;
            }
            if (cur.stage === 'sample') {
              if (tPhone >= cur.t0 - LEAD_SYM * symMs && !needFull) {
                if (useFull) fx.drawImage(video, 0, 0, vw, vh); else detGray();
                sampleGroup(cur, tPhone);
              }
              prog({ phase: 'sampling', group: cur.g, groups: G, candidates: cur.cands.length,
                     frac: Math.max(0, Math.min(1, (tPhone - tStart) / (G * slotMs))) });
            }
          } catch (e) { reject(e); }
        });
        if (signal) signal.addEventListener('abort', function () {
          var e = new Error('aborted'); e.name = 'AbortError'; reject(e);
        }, { once: true });
        // safety net in case frames stop arriving
        safety = setTimeout(function () { if (!doneFlag) reject(new Error('camera frames stopped')); },
          (tEnd - epochNow()) + 4000);
      });
      await finished;
      clearTimeout(safety);
      stopLoop(); stopLoop = null;
      var fps = (frameCount - 1) / Math.max(0.001, (lastT - firstT) / 1000);
      prog({ phase: 'upload', frac: 1, candidates: tracks.length });
      var pk = compactTracks(tracks, clockOffset);       // small upload: relative times, integer brightness
      var overlayB64 = null;
      try {                                              // dark frame brightened + candidate dots (server draws the labelled one)
        if (snap.darkCv) {
          var oc = doc.createElement('canvas'); oc.width = snap.darkCv.width; oc.height = snap.darkCv.height;
          var og = oc.getContext('2d'), ps = oc.width / vw;
          og.filter = 'brightness(1.5)'; og.drawImage(snap.darkCv, 0, 0); og.filter = 'none'; og.fillStyle = '#40ff90';
          allCands.forEach(function (f) { og.beginPath(); og.arc(f[0] * ps, f[1] * ps, 3, 0, 6.2832); og.fill(); });
          overlayB64 = b64Of(oc, 'image/png');
        }
      } catch (_) { /* optional */ }
      var payload = { view: o.view, session: sch.session_id || sch.session || null,
        tracks: pk.tracks, frame_w: vw, frame_h: vh, clock_offset_ms: pk.offset,
        group_info: groups.map(function (g) { return Object.assign({ group: g.g, sampled_frames: g.sampled, pilot_frames: g.frames }, g.info); }),
        client: { width: vw, height: vh, det_w: w, det_h: h, scale: Math.round(scale * 1000) / 1000, full_res_sampling: useFull,
                  disc_r: rDisc, refine_r: useFull ? rRef : 0, fps: Math.round(fps * 10) / 10, notes: notes,
                  fell_back: fellBack, probe_ms: { det: Math.round(cost.det * 10) / 10, full: Math.round(cost.full * 10) / 10 },
                  camera: o.camera || (root.MapCam && root.MapCam.current ? root.MapCam.current() : null) },
        frame_jpg_b64: snap.frame, dark_png_b64: snap.dark, overlay_png_b64: overlayB64, keep: !!o.keep };
      var res = await api.finish(payload);
      prog({ phase: 'done', frac: 1, found: res && res.found, total: res && res.total });
      return { found: res && res.found, total: res && res.total, saved: !(res && res.saved === false),
               reason: res && res.reason, candidates: tracks.length, ms: Math.round(nowMs() - t00),
               notes: notes, width: vw, height: vh, fps: Math.round(fps * 10) / 10, payload: payload };
    } catch (e) {
      if (stopLoop) stopLoop();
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
                  discRadius: discRadius, refineRadius: refineRadius, probeCost: probeCost }
  };
})(typeof window !== 'undefined' ? window : globalThis);
