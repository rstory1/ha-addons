"use strict";
/* Tree3D: dependency-free 3D glow view of the mapped tree.
   Tree3D.mount(canvas, {getCoords, getFrame}) ; Tree3D.setPaused(bool) ; Tree3D.destroy()
   getCoords() -> Promise<{points:[{x,y,z,...}]}>   (the /api/coords JSON; a bare array also works)
   getFrame()  -> Promise<{seq, n, rgb | rgb_b64: base64 of n*3 bytes}>
   Paint view helpers: Tree3D.pick(clientX, clientY) -> bulb index (row of the coords list) or -1,
   Tree3D.setInput(false) turns the built-in drag/pinch off, Tree3D.rotate(dyaw, dpitch) turns the view,
   Tree3D.hold(true) stops the idle auto-spin. */
(function () {
  const FRAME_MS = 1000 / 15, RESUME_MS = 4000, SPRITE_PX = 64, MAX_SPRITES = 3000;
  let S = null; // single active instance

  function makeSprite(r, g, b) {
    const c = document.createElement("canvas");
    c.width = c.height = SPRITE_PX;
    const x = c.getContext("2d"), h = SPRITE_PX / 2;
    const gr = x.createRadialGradient(h, h, 0, h, h, h);
    gr.addColorStop(0, `rgba(${Math.min(255, r + 70)},${Math.min(255, g + 70)},${Math.min(255, b + 70)},1)`);
    gr.addColorStop(0.18, `rgba(${r},${g},${b},0.95)`);
    gr.addColorStop(0.45, `rgba(${r},${g},${b},0.35)`);
    gr.addColorStop(1, `rgba(${r},${g},${b},0)`);
    x.fillStyle = gr;
    x.fillRect(0, 0, SPRITE_PX, SPRITE_PX);
    return c;
  }

  function mount(canvas, opts) {
    if (S) destroy();
    const ctx = canvas.getContext("2d");
    const st = {
      canvas, ctx, opts, pts: null, n: 0, colors: null, seq: -1,
      yaw: 0.6, pitch: 0.18, zoom: 1, dragging: false, lastInput: -1e9,
      paused: false, visible: true, raf: 0, polling: false, lastPoll: 0, lastDraw: 0,
      sprites: new Map(), w: 0, h: 0, dpr: 1, ptrs: new Map(), pinch0: 0, zoom0: 1,
      msg: "Loading...", dead: false, order: null, sx: null, sy: null, sd: null, ss: null,
    };
    S = st;

    // --- coords ---
    const load = () => Promise.resolve(opts.getCoords()).then((j) => {
      if (st.dead) return;
      const arr = Array.isArray(j) ? j : (j && j.points) || [];
      const n = arr.length;
      const X = new Float32Array(n), Y = new Float32Array(n), Z = new Float32Array(n), ok = new Uint8Array(n);
      let sx = 0, sy = 0, k = 0, zmin = Infinity, zmax = -Infinity;
      for (let i = 0; i < n; i++) {
        const p = arr[i], x = +p.x, y = +p.y, z = +p.z;
        if (!isFinite(x) || !isFinite(y) || !isFinite(z) || p.x == null || p.y == null || p.z == null) continue;
        X[i] = x; Y[i] = y; Z[i] = z; ok[i] = 1; k++;
        sx += x; sy += y; zmin = Math.min(zmin, z); zmax = Math.max(zmax, z);
      }
      if (k < 2) { st.pts = null; st.msg = "Tree not mapped yet - run Solve first."; return; }
      const cx = sx / k, cy = sy / k, zc = (zmin + zmax) / 2, half = Math.max((zmax - zmin) / 2, 1e-6);
      let rmax = 0;
      for (let i = 0; i < n; i++) if (ok[i]) {
        X[i] = (X[i] - cx) / half; Y[i] = (Y[i] - cy) / half; Z[i] = (Z[i] - zc) / half;
        rmax = Math.max(rmax, Math.hypot(X[i], Y[i]));
      }
      st.pts = { X, Y, Z, ok }; st.n = n; st.rmax = Math.max(rmax, 0.2);
      st.sx = new Float32Array(n); st.sy = new Float32Array(n); st.sd = new Float32Array(n); st.ss = new Float32Array(n);
      st.order = new Uint32Array(n);
      st.msg = "";
    }).catch((e) => { st.pts = null; st.msg = "Tree not mapped yet - run Solve first."; });
    st.loadP = load();

    // --- frames ---
    const decode = (b64, n) => {
      const bin = atob(b64), m = Math.min(bin.length, n * 3), a = new Uint8Array(n * 3);
      for (let i = 0; i < m; i++) a[i] = bin.charCodeAt(i);
      return a;
    };
    const poll = () => {
      if (st.dead || st.polling || st.paused || !st.visible || document.hidden) return;
      st.polling = true;
      Promise.resolve(opts.getFrame()).then((f) => {
        if (st.dead || !f) return;
        const b64 = f.rgb != null ? f.rgb : f.rgb_b64;
        if (!b64 || !f.n) { st.colors = null; return; }
        if (f.seq === st.seq) return;
        st.seq = f.seq;
        st.colors = decode(b64, f.n);
      }).catch(() => { /* keep last frame */ }).finally(() => { st.polling = false; });
    };
    st.pollTimer = setInterval(poll, FRAME_MS);

    // --- resize ---
    const resize = () => {
      const r = canvas.getBoundingClientRect();
      st.dpr = Math.min(window.devicePixelRatio || 1, 3);
      st.w = Math.max(1, r.width); st.h = Math.max(1, r.height);
      canvas.width = Math.round(st.w * st.dpr); canvas.height = Math.round(st.h * st.dpr);
    };
    resize();
    st.ro = new ResizeObserver(resize); st.ro.observe(canvas);
    st.io = new IntersectionObserver((e) => { st.visible = e[e.length - 1].isIntersecting; }, { threshold: 0.01 });
    st.io.observe(canvas);
    st.onVis = () => { if (!document.hidden) poll(); };
    document.addEventListener("visibilitychange", st.onVis);

    // --- input ---
    canvas.style.touchAction = "none";
    const touch = () => { st.lastInput = performance.now(); };
    st.onDown = (e) => {
      if (st.inputOff) return;
      canvas.setPointerCapture && canvas.setPointerCapture(e.pointerId);
      st.ptrs.set(e.pointerId, [e.clientX, e.clientY]); st.dragging = true; touch();
      if (st.ptrs.size === 2) { st.pinch0 = pdist(); st.zoom0 = st.zoom; }
    };
    const pdist = () => { const v = [...st.ptrs.values()]; return Math.hypot(v[0][0] - v[1][0], v[0][1] - v[1][1]) || 1; };
    st.onMove = (e) => {
      if (st.inputOff) return;
      const p = st.ptrs.get(e.pointerId); if (!p) return;
      const dx = e.clientX - p[0], dy = e.clientY - p[1];
      p[0] = e.clientX; p[1] = e.clientY; touch();
      if (st.ptrs.size >= 2) { st.zoom = clamp(st.zoom0 * pdist() / st.pinch0, 0.5, 4); }
      else { st.yaw += dx * 0.008; st.pitch = clamp(st.pitch + dy * 0.006, -0.5, 1.1); }
    };
    st.onUp = (e) => {
      if (st.inputOff) return;
      st.ptrs.delete(e.pointerId); touch();
      if (st.ptrs.size === 0) st.dragging = false;
      else if (st.ptrs.size === 1) { /* continue as drag */ }
    };
    st.onWheel = (e) => { e.preventDefault(); if (st.inputOff) return; touch(); st.zoom = clamp(st.zoom * Math.exp(-e.deltaY * 0.0015), 0.5, 4); };
    canvas.addEventListener("pointerdown", st.onDown);
    canvas.addEventListener("pointermove", st.onMove);
    canvas.addEventListener("pointerup", st.onUp);
    canvas.addEventListener("pointercancel", st.onUp);
    canvas.addEventListener("wheel", st.onWheel, { passive: false });

    st.raf = requestAnimationFrame(function loop(now) {
      if (st.dead) return;
      st.raf = requestAnimationFrame(loop);
      if (!st.visible || document.hidden) return;
      const dt = Math.min(0.1, (now - (st.lastDraw || now)) / 1000); st.lastDraw = now;
      if (!st.dragging && !st.hold && now - st.lastInput > RESUME_MS) st.yaw += dt * 0.25;
      draw(st);
    });
    poll();
    return st;
  }

  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

  function sprite(st, r, g, b) {
    // quantise to 4 bits per channel (bucket centre) to bound the cache
    const q = (v) => (v >> 4) * 17;
    r = q(r); g = q(g); b = q(b);
    const key = (r << 16) | (g << 8) | b;
    let s = st.sprites.get(key);
    if (!s) {
      if (st.sprites.size > MAX_SPRITES) st.sprites.clear();
      s = makeSprite(r, g, b); st.sprites.set(key, s);
    }
    return s;
  }

  function draw(st) {
    const { ctx, w, h, dpr } = st;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.globalCompositeOperation = "source-over";
    const bg = ctx.createLinearGradient(0, 0, 0, h);
    bg.addColorStop(0, "#05060d"); bg.addColorStop(1, "#0b0a14");
    ctx.fillStyle = bg; ctx.fillRect(0, 0, w, h);

    if (!st.pts) {
      ctx.fillStyle = "#8a90a8"; ctx.font = "15px system-ui, sans-serif"; ctx.textAlign = "center";
      ctx.fillText(st.msg || "Loading...", w / 2, h / 2);
      return;
    }
    const { X, Y, Z, ok } = st.pts, n = st.n;
    const cy = Math.cos(st.yaw), sy = Math.sin(st.yaw), cp = Math.cos(st.pitch), sp = Math.sin(st.pitch);
    const cam = 4.2;                                   // camera distance (tree height = 2 units)
    const fit = Math.min(h * 0.70, w * 0.58 / Math.max(st.rmax, 0.3)) * st.zoom;
    const f = fit * cam * 0.62, ox = w / 2, oy = h / 2 + h * 0.02;

    const proj = (x, y, z) => {
      const x1 = x * cy - y * sy, y1 = x * sy + y * cy;       // yaw about vertical (z)
      const depth = y1 * cp + z * sp;                         // toward/away from camera
      const up = z * cp - y1 * sp;
      const k = f / (cam + depth);
      return [ox + x1 * k, oy - up * k, depth, k];
    };

    ctx.globalCompositeOperation = "lighter";
    // ground glow
    const g0 = proj(0, 0, -1.02), gr = Math.max(st.rmax, 0.5) * g0[3] * 1.6;
    ctx.save(); ctx.translate(g0[0], g0[1]); ctx.scale(1, Math.max(0.15, Math.abs(sp) + 0.12));
    const gg = ctx.createRadialGradient(0, 0, 0, 0, 0, gr);
    gg.addColorStop(0, "rgba(255,170,80,0.16)"); gg.addColorStop(1, "rgba(255,170,80,0)");
    ctx.fillStyle = gg; ctx.beginPath(); ctx.arc(0, 0, gr, 0, 6.2832); ctx.fill(); ctx.restore();

    // faint cone silhouette
    ctx.globalCompositeOperation = "source-over";
    const top = proj(0, 0, 1.05), R = Math.max(st.rmax, 0.3) * 1.05, SEG = 28;
    ctx.beginPath(); ctx.moveTo(top[0], top[1]);
    const ring = [];
    for (let i = 0; i <= SEG; i++) { const a = i / SEG * 6.2832; ring.push(proj(R * Math.cos(a), R * Math.sin(a), -1)); }
    // visible hull edges: leftmost / rightmost ring points
    let lo = 0, hi = 0;
    for (let i = 0; i <= SEG; i++) { if (ring[i][0] < ring[lo][0]) lo = i; if (ring[i][0] > ring[hi][0]) hi = i; }
    ctx.lineTo(ring[lo][0], ring[lo][1]);
    for (let i = 0; i <= SEG; i++) ctx.lineTo(ring[i][0], ring[i][1]);
    ctx.lineTo(ring[hi][0], ring[hi][1]); ctx.closePath();
    const cg = ctx.createLinearGradient(0, top[1], 0, ring[0][1]);
    cg.addColorStop(0, "rgba(40,90,60,0.00)"); cg.addColorStop(1, "rgba(40,90,60,0.10)");
    ctx.fillStyle = cg; ctx.fill();
    ctx.strokeStyle = "rgba(120,160,140,0.07)"; ctx.lineWidth = 1; ctx.stroke();
    const tr = proj(0, 0, -1), trb = proj(0, 0, -1.0);
    ctx.fillStyle = "rgba(90,60,40,0.35)"; ctx.fillRect(tr[0] - 3 * tr[3] / 40, trb[1], 6 * tr[3] / 40, 8);

    // project bulbs + depth sort (far first)
    const { sx, sy: sY, sd, ss, order } = st;
    let m = 0;
    for (let i = 0; i < n; i++) {
      if (!ok[i]) continue;
      const p = proj(X[i], Y[i], Z[i]);
      sx[i] = p[0]; sY[i] = p[1]; sd[i] = p[2]; ss[i] = p[3];
      order[m++] = i;
    }
    const ord = Array.prototype.slice.call(order, 0, m).sort((a, b) => sd[b] - sd[a]);
    st.ord = ord; st.baseSize = Math.max(5, fit * 0.03);
    const col = st.colors, base = Math.max(5, fit * 0.03);
    ctx.globalCompositeOperation = "lighter";
    for (let j = 0; j < m; j++) {
      const i = ord[j], k = ss[i] / (f / cam);          // ~1 at centre depth
      const dsz = base * k;
      let r = 0, g = 0, b = 0;
      if (col && i * 3 + 2 < col.length) { r = col[i * 3]; g = col[i * 3 + 1]; b = col[i * 3 + 2]; }
      const lum = Math.max(r, g, b);
      const fade = clamp(1.15 - (sd[i] + 1) * 0.28, 0.45, 1.1);   // far side dimmer
      if (lum < 8) {                                    // unlit bulb: tiny dim dot
        ctx.globalAlpha = 0.35 * fade; ctx.fillStyle = "#6b7088";
        ctx.beginPath(); ctx.arc(sx[i], sY[i], Math.max(0.8, dsz * 0.06), 0, 6.2832); ctx.fill();
        continue;
      }
      // brighten dim colours so low-brightness frames still read, keep hue
      const gain = lum < 120 ? 120 / lum : 1;
      const s = sprite(st, Math.min(255, r * gain), Math.min(255, g * gain), Math.min(255, b * gain));
      const sz = dsz * (0.8 + 0.7 * lum / 255) * 2;
      ctx.globalAlpha = clamp((0.35 + 0.65 * lum / 255) * fade, 0, 1);
      ctx.drawImage(s, sx[i] - sz / 2, sY[i] - sz / 2, sz, sz);
    }
    ctx.globalAlpha = 1; ctx.globalCompositeOperation = "source-over";
  }

  /* Nearest-to-the-viewer bulb under a screen point (client coords), -1 if none within reach. */
  function pick(clientX, clientY) {
    const st = S; if (!st || !st.pts || !st.ord) return -1;
    const r = st.canvas.getBoundingClientRect(), px = clientX - r.left, py = clientY - r.top;
    const reach = Math.max(14, (st.baseSize || 8) * 1.6);
    const { sx, sy, sd } = st;
    let best = -1, bestScore = Infinity;
    const ord = st.ord;
    for (let j = ord.length - 1; j >= 0; j--) {          // nearest bulbs are last
      const i = ord[j], d = Math.hypot(sx[i] - px, sy[i] - py);
      if (d > reach) continue;
      const score = d + sd[i] * reach * 0.9;             // prefer the front side of the tree
      if (score < bestScore) { bestScore = score; best = i; }
    }
    return best;
  }
  function setInput(on) { if (S) S.inputOff = !on; }
  function rotate(dyaw, dpitch) {
    const st = S; if (!st) return;
    st.yaw += dyaw || 0; st.pitch = clamp(st.pitch + (dpitch || 0), -0.5, 1.1);
    st.lastInput = performance.now();
  }
  function hold(on) { if (S) S.hold = !!on; }
  function setPaused(p) { if (S) { S.paused = !!p; if (!p) S.seq = -1; } }

  function destroy() {
    const st = S; if (!st) return;
    st.dead = true; cancelAnimationFrame(st.raf); clearInterval(st.pollTimer);
    st.ro.disconnect(); st.io.disconnect();
    document.removeEventListener("visibilitychange", st.onVis);
    const c = st.canvas;
    c.removeEventListener("pointerdown", st.onDown); c.removeEventListener("pointermove", st.onMove);
    c.removeEventListener("pointerup", st.onUp); c.removeEventListener("pointercancel", st.onUp);
    c.removeEventListener("wheel", st.onWheel);
    S = null;
  }

  window.Tree3D = { mount, setPaused, destroy, pick, setInput, rotate, hold };
})();
