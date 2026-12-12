/* MapCam: map the LED tree with the phone camera in the browser (getUserMedia).
 * Attaches window.MapCam. No modules, no dependencies.
 *
 *   await MapCam.open(videoEl, {facingMode:'environment'})  -> {width,height,locked}
 *   MapCam.run({view, api, onProgress, overlayCanvas, signal}) -> {found,total,ms}
 *   MapCam.close()
 * api = {start(view), step(n), finish(payload), cancel()}  (promises)
 *   start -> {session_id, steps_total, settle_ms, leds_total?}
 *   step  -> {step, kind:'dark'|'mask'|'par', leds:'all_off'|'all_on'|[{node,index,color,name}]}
 *   finish payload -> {view, rows, frame_w, frame_h, dark_png_b64, overlay_png_b64}
 * Row coordinates are in FULL-resolution video pixels.
 */
(function (root) {
  'use strict';

  var DET_W = 640;          // detection width (frames are downscaled to this)
  var CROSSTALK = 0.7;      // same as map_tree.detect_rgb

  // ------------------------------------------------------------------ detection
  // Frames are "planar" Float32Array(3*n): R plane, G plane, B plane.

  function newPlanes(w, h) { return new Float32Array(3 * w * h); }

  /** acc += RGBA/divisor into planar buffer. */
  function accumulate(acc, rgba, n, scale) {
    for (var i = 0, j = 0; i < n; i++, j += 4) {
      acc[i] += rgba[j] * scale;
      acc[n + i] += rgba[j + 1] * scale;
      acc[2 * n + i] += rgba[j + 2] * scale;
    }
  }

  function averageFrames(frames, w, h) {
    var n = w * h, acc = newPlanes(w, h), s = 1 / frames.length;
    for (var f = 0; f < frames.length; f++) accumulate(acc, frames[f], n, s);
    return acc;
  }

  function kernel(sigma) {
    var r = Math.max(1, Math.ceil(sigma * 3)), k = new Float32Array(2 * r + 1), sum = 0, i;
    for (i = -r; i <= r; i++) { k[i + r] = Math.exp(-(i * i) / (2 * sigma * sigma)); sum += k[i + r]; }
    for (i = 0; i < k.length; i++) k[i] /= sum;
    return k;
  }

  /** Separable gaussian blur of one w*h plane (replicate borders). dst may equal nothing of src. */
  function blurPlane(src, so, dst, d0, w, h, sigma, tmp) {
    var k = kernel(sigma), r = (k.length - 1) >> 1, x, y, i, a;
    for (y = 0; y < h; y++) {
      var row = so + y * w;
      for (x = 0; x < w; x++) {
        a = 0;
        for (i = -r; i <= r; i++) {
          var xx = x + i; xx = xx < 0 ? 0 : (xx >= w ? w - 1 : xx);
          a += k[i + r] * src[row + xx];
        }
        tmp[y * w + x] = a;
      }
    }
    for (y = 0; y < h; y++) {
      for (x = 0; x < w; x++) {
        a = 0;
        for (i = -r; i <= r; i++) {
          var yy = y + i; yy = yy < 0 ? 0 : (yy >= h ? h - 1 : yy);
          a += k[i + r] * tmp[yy * w + x];
        }
        dst[d0 + y * w + x] = a;
      }
    }
  }

  function percentile(arr, p) {
    // histogram percentile over values clipped to 0..255 (fast, no sort)
    var hist = new Uint32Array(256), i, n = arr.length;
    for (i = 0; i < n; i++) { var v = arr[i]; hist[v < 0 ? 0 : (v > 255 ? 255 : (v + 0.5) | 0)]++; }
    var target = n * p / 100, c = 0;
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
   * Tree mask from dark and all-on planar frames (port of map_tree.mask_from_lit).
   * Returns {mask:Uint8Array(1=tree), hull:[[x,y]..], coverage} or null (search whole frame).
   * `scale` = detection px per full-res px (for the padding, which is 4 % of the frame, min 15 px full-res).
   */
  function buildMask(lit, dark, w, h, scale) {
    scale = scale || 1;
    var n = w * h, d = new Float32Array(n), tmp = new Float32Array(n), i;
    for (i = 0; i < n; i++) {
      var g = 0.299 * (lit[i] - dark[i]) + 0.587 * (lit[n + i] - dark[n + i]) + 0.114 * (lit[2 * n + i] - dark[2 * n + i]);
      d[i] = g > 0 ? g : 0;
    }
    var s = new Float32Array(n);
    blurPlane(d, 0, s, 0, w, h, Math.max(0.7, 1.0 * scale * 2), tmp);
    var thr = Math.max(25 * Math.min(1, scale * 2), 0.3 * percentile(s, 99.5));
    // threshold + 3x3 opening-ish speckle removal (needs >=3 lit neighbours of 8)
    var pts = [], rowMin = new Int32Array(h).fill(-1), rowMax = new Int32Array(h).fill(-1), cnt = 0, x, y;
    for (y = 1; y < h - 1; y++) for (x = 1; x < w - 1; x++) {
      var p = y * w + x;
      if (s[p] < thr) continue;
      var nb = (s[p - 1] >= thr) + (s[p + 1] >= thr) + (s[p - w] >= thr) + (s[p + w] >= thr) +
               (s[p - w - 1] >= thr) + (s[p - w + 1] >= thr) + (s[p + w - 1] >= thr) + (s[p + w + 1] >= thr);
      if (nb < 3) continue;
      cnt++;
      if (rowMin[y] < 0) rowMin[y] = x;
      rowMax[y] = x;
    }
    if (cnt < 50 * scale * scale + 10) return null;
    for (y = 0; y < h; y++) if (rowMin[y] >= 0) { pts.push([rowMin[y], y]); if (rowMax[y] !== rowMin[y]) pts.push([rowMax[y], y]); }
    var pad = Math.max(15, 0.04 * Math.max(w, h) / scale) * scale, hull = convexHull(pts), padded = [];
    var dirs = [[1, 0], [0.7071, 0.7071], [0, 1], [-0.7071, 0.7071], [-1, 0], [-0.7071, -0.7071], [0, -1], [0.7071, -0.7071]];
    if (hull.length < 3) hull = bboxPoly(pts);
    for (i = 0; i < hull.length; i++) for (var k = 0; k < 8; k++)
      padded.push([hull[i][0] + dirs[k][0] * pad, hull[i][1] + dirs[k][1] * pad]);
    var ph = convexHull(padded);
    var mask = fillPolygon(ph, w, h), sum = 0;
    for (i = 0; i < n; i++) sum += mask[i];
    if (sum / n > 0.9) return null;
    return { mask: mask, hull: ph, coverage: sum / n };
  }

  function bboxPoly(pts) {
    var x0 = 1e9, y0 = 1e9, x1 = -1, y1 = -1;
    pts.forEach(function (p) { x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]); y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]); });
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
  }

  /**
   * Port of map_tree.detect_rgb: one red, one green and one blue LED in one frame.
   * frame, dark: planar float frames. Returns [{x,y,peak}] (R,G,B order) in detection pixels,
   * with sub-pixel centroid. score = ch - crosstalk * max(other two), blurred diff.
   */
  function detectRgb(frame, dark, w, h, mask, opts) {
    opts = opts || {};
    var n = w * h, sigma = opts.sigma || 1.0, ct = opts.crosstalk == null ? CROSSTALK : opts.crosstalk;
    var d = new Float32Array(3 * n), tmp = new Float32Array(n), i, c;
    for (i = 0; i < 3 * n; i++) { var v = frame[i] - dark[i]; d[i] = v > 0 ? v : 0; }
    var b = new Float32Array(3 * n);
    for (c = 0; c < 3; c++) blurPlane(d, c * n, b, c * n, w, h, sigma, tmp);
    var out = [], score = tmp;
    for (c = 0; c < 3; c++) {
      var o1 = ((c + 1) % 3) * n, o2 = ((c + 2) % 3) * n, oc = c * n, best = 0, bi = -1;
      for (i = 0; i < n; i++) {
        var s = 0;
        if (!mask || mask[i]) {
          var m = b[o1 + i] > b[o2 + i] ? b[o1 + i] : b[o2 + i];
          s = b[oc + i] - ct * m;
        }
        score[i] = s;
        if (s > best) { best = s; bi = i; }
      }
      if (bi < 0) { out.push({ x: 0, y: 0, peak: 0 }); continue; }
      var px = bi % w, py = (bi / w) | 0, half = 0.5 * best, sw = 0, sx = 0, sy = 0;
      for (var yy = Math.max(0, py - 3); yy <= Math.min(h - 1, py + 3); yy++)
        for (var xx = Math.max(0, px - 3); xx <= Math.min(w - 1, px + 3); xx++) {
          var q = score[yy * w + xx] - half;
          if (q > 0) { sw += q; sx += q * xx; sy += q * yy; }
        }
      out.push({ x: sw > 0 ? sx / sw : px, y: sw > 0 ? sy / sw : py, peak: best });
    }
    return out;
  }

  // ------------------------------------------------------------------ camera
  var state = { stream: null, video: null, track: null };

  function sleep(ms) { return new Promise(function (r) { setTimeout(r, ms); }); }

  function nextFrame(video) {
    return new Promise(function (res) {
      if (video.requestVideoFrameCallback) {
        var done = false, t = setTimeout(function () { if (!done) { done = true; res(); } }, 120);
        video.requestVideoFrameCallback(function () { if (!done) { done = true; clearTimeout(t); res(); } });
      } else setTimeout(res, 34);
    });
  }

  function lockCamera(track) {
    var locked = {}, caps = track.getCapabilities ? track.getCapabilities() : {};
    var st = track.getSettings ? track.getSettings() : {};
    function has(list, v) { return list && list.indexOf(v) >= 0; }
    var jobs = [];
    if (has(caps.exposureMode, 'manual')) {
      var e = { exposureMode: 'manual' };
      if (st.exposureTime) e.exposureTime = st.exposureTime;
      if (st.iso) e.iso = st.iso;
      jobs.push(['exposure', 'manual', e]);
    } else if (has(caps.exposureMode, 'none')) jobs.push(['exposure', 'none', { exposureMode: 'none' }]);
    if (has(caps.whiteBalanceMode, 'manual')) {
      var wb = { whiteBalanceMode: 'manual' };
      if (st.colorTemperature) wb.colorTemperature = st.colorTemperature;
      jobs.push(['whiteBalance', 'manual', wb]);
    } else if (has(caps.whiteBalanceMode, 'none')) jobs.push(['whiteBalance', 'none', { whiteBalanceMode: 'none' }]);
    if (has(caps.focusMode, 'manual')) {
      var f = { focusMode: 'manual' };
      if (st.focusDistance) f.focusDistance = st.focusDistance;
      jobs.push(['focus', 'manual', f]);
    } else if (has(caps.focusMode, 'single-shot')) jobs.push(['focus', 'single-shot', { focusMode: 'single-shot' }]);
    return jobs.reduce(function (p, j) {
      return p.then(function () {
        return track.applyConstraints({ advanced: [j[2]] }).then(
          function () { locked[j[0]] = j[1]; }, function () { /* unsupported on this device */ });
      });
    }, Promise.resolve()).then(function () { return locked; });
  }

  // ------------------------------------------------------------------ lenses + resolution
  var LENS_KEY = 'treemap.lens';
  var QUALITY_4K = [3840, 2160], QUALITY_1080 = [1920, 1080];

  /** Friendly kind of a camera label.  iPhone Safari: "Back Camera" (wide 1x), "Back Ultra Wide Camera",
   *  "Back Telephoto Camera", "Back Dual Wide Camera"/"Back Dual Camera"/"Back Triple Camera" (virtual:
   *  they switch lenses by zoom, which would break a scan), "Front Camera". */
  function classifyCamera(label) {
    var l = String(label || '').toLowerCase();
    if (/lidar|depth|truedepth|desk view|infrared|\bir\b/.test(l)) return { kind: 'skip', name: label };
    if (/front|user|facetime/.test(l)) return { kind: 'front', name: 'Front' };
    if (/dual|triple|quad/.test(l)) return { kind: 'virtual', name: 'Auto (' + String(label).replace(/^back\s+/i, '').replace(/\s*camera$/i, '') + ', switches lenses)' };
    if (/ultra/.test(l)) return { kind: 'ultra', name: 'Ultra Wide (0.5x)' };
    if (/tele/.test(l)) return { kind: 'tele', name: 'Telephoto' };
    if (/back|rear|environment|wide/.test(l)) return { kind: 'wide', name: 'Wide (1x)' };
    return { kind: 'other', name: label || 'Camera' };
  }

  /** videoinput devices -> [{deviceId,label,kind,name}] (depth / lidar cameras dropped); labels need permission. */
  function listCameras() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return Promise.resolve([]);
    return navigator.mediaDevices.enumerateDevices().then(function (devs) {
      var out = [];
      devs.forEach(function (d) {
        if (d.kind !== 'videoinput') return;
        var c = classifyCamera(d.label);
        if (c.kind === 'skip') return;
        out.push({ deviceId: d.deviceId, label: d.label || '', kind: c.kind, name: c.name });
      });
      return out;
    });
  }

  /** Which camera to open: the remembered one if still present, else the plain main wide back camera
   *  (never a virtual dual/triple camera: it switches lenses mid-scan), else any non-virtual back lens,
   *  else a virtual one, else the first. */
  function pickDefault(cams, savedId) {
    if (!cams || !cams.length) return null;
    var i;
    if (savedId) for (i = 0; i < cams.length; i++) if (cams[i].deviceId === savedId && cams[i].kind !== 'virtual') return cams[i];
    var order = ['wide', 'other', 'ultra', 'tele', 'virtual', 'front'];
    for (var k = 0; k < order.length; k++) {
      var hit = cams.filter(function (c) { return c.kind === order[k]; });
      if (hit.length) {
        if (order[k] === 'wide') {
          var exact = hit.filter(function (c) { return /^back camera$/i.test(c.label.trim()); });
          if (exact.length) return exact[0];
        }
        return hit[0];
      }
    }
    return cams[0];
  }

  function savedLens() { try { return localStorage.getItem(LENS_KEY) || null; } catch (e) { return null; } }
  function saveLens(id) { try { if (id) localStorage.setItem(LENS_KEY, id); else localStorage.removeItem(LENS_KEY); } catch (e) { /* private mode */ } }

  /** Largest [w,h] (landscape) a track supports, capped at maxLong; 4K if available, else 1080p. */
  function targetResolution(caps, maxLong) {
    var cw = caps && caps.width && caps.width.max, ch = caps && caps.height && caps.height.max;
    var long = Math.max(cw || 0, ch || 0), short = Math.min(cw || 0, ch || 0), t;
    if (!long) t = QUALITY_4K.slice();                   // capabilities unknown: ask for 4K, take what comes
    else if (long >= 3840 && short >= 2160) t = QUALITY_4K.slice();
    else if (long >= 1920 && short >= 1080) t = QUALITY_1080.slice();
    else t = [long, short];
    if (maxLong && t[0] > maxLong) t = maxLong <= 1920 ? QUALITY_1080.slice() : [maxLong, Math.round(maxLong * 9 / 16)];
    return t;
  }

  /** Apply constraints, with the long side on the video's own orientation (portrait phones report 2160x3840). */
  function applyRes(track, videoEl, wh) {
    var portrait = videoEl && videoEl.videoHeight > videoEl.videoWidth, W = portrait ? wh[1] : wh[0], H = portrait ? wh[0] : wh[1];
    return track.applyConstraints({ width: { ideal: W }, height: { ideal: H }, frameRate: { ideal: 30 } });
  }
  function waitSize(videoEl, was, ms) {
    return new Promise(function (res) {
      var t0 = Date.now();
      (function poll() {
        if ((videoEl.videoWidth && videoEl.videoWidth + 'x' + videoEl.videoHeight !== was) || Date.now() - t0 > ms) return res();
        setTimeout(poll, 60);
      })();
    });
  }

  function gum(videoConstraints) {
    return navigator.mediaDevices.getUserMedia({ audio: false, video: videoConstraints });
  }
  function baseVideo(opts) {
    var big = opts.maxLong && opts.maxLong <= 1920 ? QUALITY_1080 : QUALITY_4K;
    return { width: { ideal: opts.width || big[0] }, height: { ideal: opts.height || big[1] }, frameRate: { ideal: 30 } };
  }

  var current = null;      // {deviceId,label,kind,name,width,height,desc,cameras}

  function open(videoEl, opts) {
    opts = opts || {};
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia)
      return Promise.reject(new Error('Camera needs HTTPS (or localhost): getUserMedia is unavailable on this page.'));
    close();
    var wanted = opts.deviceId || savedLens(), cams = [];
    function withDevice(id) { var v = baseVideo(opts); v.deviceId = { exact: id }; return v; }
    function envVideo() { var v = baseVideo(opts); v.facingMode = { ideal: opts.facingMode || 'environment' }; return v; }
    function trackId(stream) { var t = stream.getVideoTracks()[0], st = t && t.getSettings ? t.getSettings() : {}; return st.deviceId || null; }
    function stopStream(stream) { stream.getTracks().forEach(function (t) { t.stop(); }); }

    var first = wanted ? gum(withDevice(wanted)).catch(function () { wanted = null; return gum(envVideo()); }) : gum(envVideo());
    return first.then(function (stream) {
      return listCameras().then(function (list) {            // labels are only filled in after permission
        cams = list;
        var want = opts.deviceId || (wanted && cams.some(function (c) { return c.deviceId === wanted; }) ? wanted : null);
        var pick = pickDefault(cams, want), cur = trackId(stream);
        if (pick && pick.deviceId && pick.deviceId !== cur) {
          // not on the lens we want (auto-picked virtual/default or user choice): reopen on it
          return gum(withDevice(pick.deviceId)).then(function (s2) { stopStream(stream); return s2; },
            function () { return stream; });
        }
        return stream;
      });
    }).then(function (stream) {
      videoEl.setAttribute('playsinline', ''); videoEl.playsInline = true; videoEl.muted = true;
      videoEl.srcObject = stream;
      state.stream = stream; state.video = videoEl; state.track = stream.getVideoTracks()[0];
      return videoEl.play().catch(function () {});
    }).then(function () {
      return new Promise(function (res) {
        if (videoEl.videoWidth) return res();
        videoEl.addEventListener('loadedmetadata', function () { res(); }, { once: true });
      });
    }).then(function () {
      // max resolution this lens supports (4K, else 1080p); fall back gracefully
      var tr = state.track, caps = tr.getCapabilities ? tr.getCapabilities() : {};
      var want = targetResolution(caps, opts.maxLong), was = videoEl.videoWidth + 'x' + videoEl.videoHeight;
      var have = Math.max(videoEl.videoWidth, videoEl.videoHeight);
      if (have >= want[0] || !tr.applyConstraints) return;
      return applyRes(tr, videoEl, want).then(function () { return waitSize(videoEl, was, 1500); }, function () {
        if (want[0] > 1920) return applyRes(tr, videoEl, QUALITY_1080).then(function () { return waitSize(videoEl, was, 1500); }, function () {});
      });
    }).then(function () { return listCameras().then(function (l) { if (l.length) cams = l; }); })   // labels certain now
      .then(function () { return sleep(opts.warmupMs == null ? 700 : opts.warmupMs); })  // let auto-exposure settle
      .then(function () { return opts.lock === false ? {} : lockCamera(state.track); })
      .then(function (locked) {
        var st = state.track.getSettings ? state.track.getSettings() : {}, id = st.deviceId || null;
        var cam = cams.filter(function (c) { return c.deviceId === id; })[0] || { deviceId: id, label: st.label || '', kind: 'other', name: 'Camera' };
        if (opts.deviceId) saveLens(opts.deviceId);
        var W = videoEl.videoWidth, H = videoEl.videoHeight;
        current = { deviceId: id, label: cam.label, kind: cam.kind, name: cam.name, width: W, height: H, cameras: cams,
                    desc: W + '×' + H + ' · ' + cam.name };
        return { width: W, height: H, locked: locked, deviceId: id, label: cam.label, kind: cam.kind, name: cam.name,
                 cameras: cams, desc: current.desc };
      });
  }

  /** Cap the resolution (e.g. 1920 -> 1080p) on the open camera without reopening it.  Resolves {width,height}. */
  function limitResolution(maxLong) {
    var tr = state.track, v = state.video;
    if (!tr || !v) return Promise.reject(new Error('Camera is not open'));
    var was = v.videoWidth + 'x' + v.videoHeight, want = maxLong <= 1920 ? QUALITY_1080 : [maxLong, Math.round(maxLong * 9 / 16)];
    return applyRes(tr, v, want).catch(function () {}).then(function () { return waitSize(v, was, 1500); }).then(function () {
      if (current) { current.width = v.videoWidth; current.height = v.videoHeight; current.desc = v.videoWidth + '×' + v.videoHeight + ' · ' + current.name; }
      return { width: v.videoWidth, height: v.videoHeight };
    });
  }

  function close() {
    current = null;
    if (state.stream) state.stream.getTracks().forEach(function (t) { t.stop(); });
    if (state.video) state.video.srcObject = null;
    state.stream = state.video = state.track = null;
  }

  // ------------------------------------------------------------------ run
  function b64(canvas) {
    var u = canvas.toDataURL('image/png'); return u.slice(u.indexOf(',') + 1);
  }

  function aborted(signal) { if (signal && signal.aborted) { var e = new Error('aborted'); e.name = 'AbortError'; throw e; } }

  function drawOverlay(cv, vw, vh, hits, hull, scale) {
    if (!cv) return;
    if (cv.width !== vw || cv.height !== vh) { cv.width = vw; cv.height = vh; }
    var g = cv.getContext('2d'), lw = Math.max(2, vw / 400);
    g.clearRect(0, 0, vw, vh);
    if (hull) {
      g.strokeStyle = 'rgba(255,200,0,0.8)'; g.lineWidth = lw; g.beginPath();
      hull.forEach(function (p, i) { var x = (p[0] + 0.5) / scale, y = (p[1] + 0.5) / scale; i ? g.lineTo(x, y) : g.moveTo(x, y); });
      g.closePath(); g.stroke();
    }
    var cols = ['#ff4040', '#40ff40', '#4090ff'];
    hits.forEach(function (hh) { g.fillStyle = cols[hh.ch]; g.beginPath(); g.arc(hh.x, hh.y, lw * 1.6, 0, 6.2832); g.fill(); });
  }

  async function run(o) {
    var video = state.video;
    if (!video) throw new Error('Call MapCam.open() first');
    var api = o.api, signal = o.signal, threshold = o.threshold == null ? 40 : o.threshold, t0 = performance.now();
    var vw = video.videoWidth, vh = video.videoHeight;
    var w = Math.min(DET_W, vw), h = Math.round(vh * w / vw), scale = w / vw, n = w * h;
    var cv = document.createElement('canvas'); cv.width = w; cv.height = h;
    var cx = cv.getContext('2d', { willReadFrequently: true });
    var hr = document.createElement('canvas'); hr.width = vw; hr.height = vh;
    var sigma = Math.max(0.8, 2.0 * scale), rows = [], hits = [], found = 0;

    async function grab(frames) {
      var list = [];
      for (var k = 0; k < frames; k++) {
        await nextFrame(video);
        cx.drawImage(video, 0, 0, w, h);
        list.push(new Uint8ClampedArray(cx.getImageData(0, 0, w, h).data));
      }
      return averageFrames(list, w, h);
    }

    var info = await api.start(o.view);
    var settle = info.settle_ms, total = info.steps_total, ledsTotal = info.leds_total || 0;
    var rec = null, stepLog = [];
    try { if (o.record !== false && root.ScanRecorder) rec = root.ScanRecorder.begin(video, { view: o.view, mode: 'classic', extra: o.recordMeta }); } catch (_) { rec = null; }
    if (rec) rec.annotate({ session_id: info.session_id || null, schedule: { info: info, steps: stepLog } });
    var dark = null, mask = null, hull = null, prog = o.onProgress || function () {};
    try {
      var cur = await api.step(0), nextP, settleP = sleep(settle);
      for (var s = 0; s < total; s++) {
        aborted(signal);
        await settleP;
        var tGrab = performance.now();
        var fr = await grab(2);
        stepLog.push({ n: s, kind: cur.kind, grab_start_perf_ms: Math.round(tGrab * 10) / 10, grab_end_perf_ms: Math.round(performance.now() * 10) / 10,
                       leds: cur.leds ? cur.leds.map(function (l) { return l.index != null ? l.index : l.node; }) : undefined });
        if (s + 1 < total) {  // light the next step; its settle timer runs while we crunch this one
          nextP = api.step(s + 1);
          settleP = nextP.then(function () { return sleep(settle); });
        }
        if (cur.kind === 'dark') {
          dark = fr;
          hr.getContext('2d').drawImage(video, 0, 0, vw, vh);
        } else if (cur.kind === 'mask') {
          var m = buildMask(fr, dark, w, h, scale);
          mask = m ? m.mask : null; hull = m ? m.hull : null;
        } else {
          var det = detectRgb(fr, dark, w, h, mask, { sigma: sigma });
          cur.leds.forEach(function (led, j) {
            var d = det[j], x = (d.x + 0.5) / scale - 0.5, y = (d.y + 0.5) / scale - 0.5;
            rows.push({ node: led.name != null ? led.name : led.node, index: led.index,
                        x: Math.round(x), y: Math.round(y), peak: d.peak, width: vw, height: vh });
            if (d.peak >= threshold) { found++; hits.push({ x: x, y: y, ch: j }); }
          });
          drawOverlay(o.overlayCanvas, vw, vh, hits, hull, scale);
        }
        prog({ step: s + 1, steps: total, kind: cur.kind, found: found, total: ledsTotal || rows.length, ms: performance.now() - t0 });
        if (s + 1 < total) { cur = await nextP; }
      }
      // PNGs (capped at 1280 px wide; overlay uses the same scale)
      var pw = Math.min(1280, vw), ps = pw / vw, ph = Math.round(vh * ps);
      var dk = document.createElement('canvas'); dk.width = pw; dk.height = ph;
      dk.getContext('2d').drawImage(hr, 0, 0, pw, ph);
      var ov = document.createElement('canvas'); ov.width = pw; ov.height = ph;
      var og = ov.getContext('2d'); og.filter = 'brightness(1.5)'; og.drawImage(hr, 0, 0, pw, ph); og.filter = 'none';
      hits.forEach(function (p) { og.fillStyle = ['#ff4040', '#40ff40', '#4090ff'][p.ch]; og.beginPath(); og.arc(p.x * ps, p.y * ps, 4, 0, 6.2832); og.fill(); });
      await api.finish({ view: o.view, rows: rows, frame_w: vw, frame_h: vh,
                         dark_png_b64: b64(dk), overlay_png_b64: b64(ov) });
    } catch (e) {
      if (rec) { rec.end({ error: (e && e.message) || String(e), aborted: !!(e && e.name === 'AbortError'), found: found }); rec = null; }
      try { await api.cancel(); } catch (_) { /* ignore */ }
      throw e;
    }
    if (rec) rec.end({ found: found, total: rows.length, leds_total: ledsTotal, threshold: threshold, peaks: rows.map(function (r) { return r.peak; }) });
    return { found: found, total: rows.length, ms: Math.round(performance.now() - t0) };
  }

  root.MapCam = {
    open: open, close: close, run: run, listCameras: listCameras, classifyCamera: classifyCamera,
    pickDefault: pickDefault, targetResolution: targetResolution, limitResolution: limitResolution,
    savedLens: savedLens, saveLens: saveLens, current: function () { return current; },
    _internals: { averageFrames: averageFrames, blurPlane: blurPlane, buildMask: buildMask,
                  detectRgb: detectRgb, convexHull: convexHull }
  };
})(typeof window !== 'undefined' ? window : globalThis);
