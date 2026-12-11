/* BlinkCam: blink-code mapping in the browser. Attaches window.BlinkCam. Vanilla JS.
 *
 *   await BlinkCam.open(videoEl, opts)      // uses MapCam.open when present (exposure/WB lock)
 *   BlinkCam.run({view, api, onProgress, overlayCanvas, signal, video?}) -> {found,total,ms}
 *   BlinkCam.close()
 *
 * api = {start(view)->schedule, time()->{t_ms}, finish(payload)->{found,total}, cancel()}
 *   schedule = {t0_epoch_ms, symbol_ms, symbols_per_repeat, repeats, bits, n, pilot_symbols}
 *            t0_epoch_ms = server epoch ms when code repeat 0 starts; the pilot (ON/OFF at
 *            symbol rate, pilot_symbols long) precedes it.
 *   finish payload = {view, session, tracks:[{x,y,samples:[[t_ms,v],..]}], frame_w, frame_h,
 *                     clock_offset_ms}
 *   t_ms = PHONE epoch ms (performance.timeOrigin + frame capture time);
 *   server time = t_ms + clock_offset_ms.  The server refines the offset with the sync pattern.
 * x,y are in full-resolution video pixels. Frames are processed at 640 px wide.
 */
(function (root) {
  'use strict';

  var DET_W = 640;
  var DISC_R = 2;              // sampling disc radius (detection px)
  var TIME_ROUNDTRIPS = 8;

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

  function quantile(arr, q) {
    var hist = new Uint32Array(256), n = arr.length, i;
    for (i = 0; i < n; i++) { var v = arr[i]; hist[v < 0 ? 0 : (v > 255 ? 255 : (v + 0.5) | 0)]++; }
    var target = n * q, c = 0;
    for (i = 0; i < 256; i++) { c += hist[i]; if (c >= target) return i; }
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
   * opts: minActivity (abs floor, default 12), maxCands, minDist (default 3), useMask (true).
   */
  function findCandidates(act, w, h, opts) {
    opts = opts || {};
    var n = w * h, s = blur3(act, w, h), i, x, y;
    var floor = opts.minActivity == null ? 12 : opts.minActivity;
    var med = quantile(s, 0.5), p999 = quantile(s, 0.999);
    var thr = Math.max(floor * 0.6, med + 0.22 * Math.max(0, p999 - med), 4);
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
      var ref = vs[vs.length >> 1], pts = peaks.filter(function (q) { return q[2] >= 0.3 * ref; })
        .map(function (q) { return [q[0], q[1]]; });
      var pad = Math.max(6, 0.03 * Math.max(w, h)), hh = convexHull(pts), pp = [];
      var dirs = [[1, 0], [0.7071, 0.7071], [0, 1], [-0.7071, 0.7071], [-1, 0], [-0.7071, -0.7071], [0, -1], [0.7071, -0.7071]];
      for (i = 0; i < hh.length; i++) for (var k = 0; k < 8; k++)
        pp.push([hh[i][0] + dirs[k][0] * pad, hh[i][1] + dirs[k][1] * pad]);
      if (pp.length >= 3) { hull = convexHull(pp); mask = fillPolygon(hull, w, h); }
    }
    // keep inside mask, strongest first, enforce min distance, cap count
    peaks.sort(function (a, b) { return b[2] - a[2]; });
    var minD2 = Math.pow(opts.minDist || 3, 2), maxC = opts.maxCands || 1000, out = [];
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
      var sw = 0, sx = 0, sy = 0, half = 0.5 * q[2];
      for (var yy = q[1] - 2; yy <= q[1] + 2; yy++) for (var xx = q[0] - 2; xx <= q[0] + 2; xx++) {
        var t = s[yy * w + xx] - half;
        if (t > 0) { sw += t; sx += t * xx; sy += t * yy; }
      }
      out.push({ x: sw > 0 ? sx / sw : q[0], y: sw > 0 ? sy / sw : q[1], score: q[2] });
    }
    return { cands: out, mask: mask, hull: hull, thr: thr };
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
        width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } }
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
      return { x: Math.round(t.x * 10) / 10, y: Math.round(t.y * 10) / 10, samples: s };
    }) };
  }

  // ------------------------------------------------------------------ run
  async function run(o) {
    var video = o.video || state.video;
    if (!video) throw new Error('Call BlinkCam.open() first');
    var api = o.api, signal = o.signal, prog = o.onProgress || function () {}, t00 = performance.now();
    var vw = video.videoWidth, vh = video.videoHeight;
    var w = Math.min(DET_W, vw), h = Math.round(vh * w / vw), scale = w / vw, n = w * h;
    var cv = document.createElement('canvas'); cv.width = w; cv.height = h;
    var cx = cv.getContext('2d', { willReadFrequently: true });
    var gray = new Uint8Array(n), stopLoop = null;
    try {
      prog({ phase: 'sync', frac: 0 });
      var clk = await syncClock(api);
      abortCheck(signal);
      var sch = await api.start(o.view);
      var clockOffset = clk.offset;                    // server - phone, ms
      var symMs = sch.symbol_ms, P = sch.symbols_per_repeat, R = sch.repeats;
      var pilotMs = (sch.pilot_symbols || 0) * symMs;
      var t0Phone = sch.t0_epoch_ms - clockOffset;     // phone epoch ms when code repeat 0 starts
      var tEndPhone = t0Phone + R * P * symMs + 0.4 * symMs;
      var actFrom = t0Phone - pilotMs + 0.15 * symMs * 2;   // skip first frames of the pilot
      var act = newActivity(w, h), cands = null, discs = null, buf = null;
      var tracks = null, hull = null, stage = 'wait';
      var finished = new Promise(function (resolve, reject) {
        stopLoop = frameLoop(video, function (tPhone) {
          try {
            if (stage === 'done' || tPhone < actFrom) return;
            cx.drawImage(video, 0, 0, w, h);
            toGray(cx.getImageData(0, 0, w, h).data, n, gray);
            if (stage === 'wait') stage = 'pilot';
            if (stage === 'pilot') {
              if (tPhone < t0Phone - 0.5 * symMs) {          // pilot window: collect activity
                addFrame(act, gray);
                prog({ phase: 'pilot', frac: Math.min(1, (tPhone - actFrom) / Math.max(1, t0Phone - actFrom)) });
                return;
              }
              // pilot over: find the blinking pixels, set up sampling
              var found = findCandidates(activityImage(act), w, h, { maxCands: Math.round((sch.n || 300) * 1.4) });
              cands = found.cands; hull = found.hull;
              discs = discIndexes(cands, w, h, DISC_R);
              buf = new Float32Array(cands.length);
              tracks = cands.map(function (c) {
                return { x: (c.x + 0.5) / scale - 0.5, y: (c.y + 0.5) / scale - 0.5, samples: [] };
              });
              drawOverlay(o.overlayCanvas, vw, vh, cands, scale, hull);
              stage = 'sample';
              prog({ phase: 'candidates', frac: 0, candidates: cands.length });
            }
            if (stage === 'sample') {
              sampleDiscs(gray, discs, buf);
              var tr = Math.round(tPhone * 10) / 10;
              for (var c = 0; c < tracks.length; c++) tracks[c].samples.push([tr, Math.round(buf[c] * 10) / 10]);
              if (tPhone >= tEndPhone) { stage = 'done'; resolve(); }
              else prog({ phase: 'sampling', frac: Math.min(1, (tPhone - t0Phone) / (tEndPhone - t0Phone)), candidates: cands.length });
            }
          } catch (e) { reject(e); }
        });
        if (signal) signal.addEventListener('abort', function () {
          var e = new Error('aborted'); e.name = 'AbortError'; reject(e);
        }, { once: true });
        // safety net in case frames stop arriving
        setTimeout(function () { if (stage !== 'done') reject(new Error('camera frames stopped')); },
          (sch.t0_epoch_ms - clockOffset - epochNow()) + R * P * symMs + 4000);
      });
      await finished;
      stopLoop(); stopLoop = null;
      prog({ phase: 'upload', frac: 1, candidates: cands.length });
      var pk = compactTracks(tracks, clockOffset);       // small upload: relative times, integer brightness
      var res = await api.finish({ view: o.view, session: sch.session_id || sch.session || null,
        tracks: pk.tracks, frame_w: vw, frame_h: vh, clock_offset_ms: pk.offset });
      prog({ phase: 'done', frac: 1, found: res && res.found, total: res && res.total });
      return { found: res && res.found, total: res && res.total, candidates: cands.length,
               ms: Math.round(performance.now() - t00) };
    } catch (e) {
      if (stopLoop) stopLoop();
      try { await api.cancel(); } catch (_) { /* ignore */ }
      throw e;
    }
  }

  root.BlinkCam = {
    open: open, close: close, run: run,
    _internals: { toGray: toGray, newActivity: newActivity, addFrame: addFrame, activityImage: activityImage,
                  findCandidates: findCandidates, discIndexes: discIndexes, sampleDiscs: sampleDiscs,
                  syncClock: syncClock, blur3: blur3, frameLoop: frameLoop, epochNow: epochNow,
                  compactTracks: compactTracks }
  };
})(typeof window !== 'undefined' ? window : globalThis);
