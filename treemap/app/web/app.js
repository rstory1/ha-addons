"use strict";
/* Tree controller UI. All URLs are RELATIVE (api/..., static/..., stream.mjpg) so it works behind HA ingress. */
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const asList = (r, key) => Array.isArray(r) ? r : ((r && r[key]) || []);

/* ---------------- api + errors ---------------- */
class ApiError extends Error { constructor(msg, status) { super(msg); this.status = status; } }
async function api(path, method = "GET", body) {
  const opt = { method, headers: {} };
  if (body !== undefined) { opt.headers["Content-Type"] = "application/json"; opt.body = JSON.stringify(body); }
  let r;
  try { r = await fetch(path, opt); } catch (e) { throw new ApiError("Can't reach the tree controller.", 0); }
  let data = null;
  try { data = await r.json(); } catch (e) { /* empty body */ }
  if (!r.ok) {
    let d = data && data.detail;
    if (d && typeof d !== "string") d = Array.isArray(d) ? d.map((x) => x.msg || JSON.stringify(x)).join("; ") : JSON.stringify(d);
    throw new ApiError(d || `Request failed (HTTP ${r.status})`, r.status);
  }
  return data;
}
function friendly(e) {
  if (e && e.name === "NotAllowedError") return "Camera permission was denied. Allow it in your browser settings and try again.";
  if (e && e.name === "NotFoundError") return "No camera found on this device.";
  const s = e && e.status;
  if (s === 409) return "Busy: finishing a scan";
  if (s === 0) return "Can't reach the tree controller. Check Wi-Fi and try again.";
  if (s >= 500 && s !== 502) return "The controller hit a problem: " + (e.message || "unknown error");
  return (e && e.message) || "Something went wrong.";
}
function toast(msg, kind) {
  const t = document.createElement("div");
  t.className = "toast " + (kind || "");
  t.textContent = msg;
  const box = $("toasts");
  while (box.children.length > 2) box.firstChild.remove();
  box.appendChild(t);
  setTimeout(() => t.remove(), kind === "err" ? 5500 : 3000);
}
const run = async (fn) => { try { return await fn(); } catch (e) { toast(friendly(e), "err"); return undefined; } };
const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };

/* ---------------- sheets ---------------- */
let sheetResolve = null;
function openSheet(html) {
  $("sheet").innerHTML = html; $("sheet").hidden = false; $("sheetBg").hidden = false;
  return $("sheet");
}
function closeSheet(val) {
  $("sheet").hidden = true; $("sheetBg").hidden = true; $("sheet").innerHTML = "";
  if (sheetResolve) { const r = sheetResolve; sheetResolve = null; r(val); }
}
$("sheetBg").onclick = () => closeSheet(null);
function sheetPromise(html, setup) {
  return new Promise((res) => { sheetResolve = res; const sh = openSheet(html); setup && setup(sh); });
}
const askText = (title, def, ok = "Save") => sheetPromise(
  `<h2>${esc(title)}</h2><input id="shIn" type="text" maxlength="60" value="${esc(def || "")}" autocapitalize="sentences">
   <div class="row" style="margin-top:12px"><button id="shNo" type="button">Cancel</button><button id="shOk" class="primary" type="button">${esc(ok)}</button></div>`,
  (sh) => {
    const inp = sh.querySelector("#shIn");
    sh.querySelector("#shNo").onclick = () => closeSheet(null);
    sh.querySelector("#shOk").onclick = () => closeSheet(inp.value.trim() || null);
    inp.onkeydown = (e) => { if (e.key === "Enter") closeSheet(inp.value.trim() || null); };
    setTimeout(() => inp.focus(), 50);
  });
const askConfirm = (title, msg, ok = "Delete", danger = true) => sheetPromise(
  `<h2>${esc(title)}</h2><p class="muted">${esc(msg)}</p>
   <div class="row"><button id="shNo" type="button">Cancel</button><button id="shOk" class="${danger ? "danger" : "primary"}" type="button">${esc(ok)}</button></div>`,
  (sh) => { sh.querySelector("#shNo").onclick = () => closeSheet(false); sh.querySelector("#shOk").onclick = () => closeSheet(true); }
).then((v) => !!v);

/* ---------------- tabs ---------------- */
let currentTab = "play", S = null, ST = null, cfg = null;
let lib = { presets: [], playlists: [] };
document.querySelectorAll("#tabs button").forEach((b) => b.onclick = () => selectTab(b.dataset.tab));
function selectTab(name) {
  let ready;                                        // settings: resolves once the form is filled in
  currentTab = name;
  document.querySelectorAll("#tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.id === "tab-" + name));
  window.scrollTo(0, 0);
  syncResources();
  if (name === "play") { mountTree($("tree3d")); loadLib(); }
  if (name === "schedule") loadSchedules();
  if (name === "map") { renderWizard(); pollStatus(); }
  if (name === "settings") { ready = loadConfig(); if (window.Wave3) window.Wave3.loadReactions(); if (typeof loadRecordings === "function" && $("advanced").open) loadRecordings(); }
  return ready;
}
function mountTree(canvas) {
  if (!window.Tree3D || !canvas) return;
  window.Tree3D.mount(canvas, { getCoords: () => api("api/coords"), getFrame: () => api("api/frame") });
}

/* ======================================================================
   PLAY
   ====================================================================== */
const CLASSIC = new Set(["classic-warm-white", "warm-twinkle", "multicolor-classic", "red-green-alternating", "forest-gradient",
  "gold-shimmer", "icy-blue", "candy-cane-slow", "blue-white-twinkle", "warm-breathe", "solid-red", "solid-green", "solid-blue", "solid-white"]);
function groupOf(p) {
  if (!p.builtin) return "My scenes";
  const g = p.group || p.category;
  if (g) return /classic/i.test(g) ? "Classic" : /anim/i.test(g) ? "Animated" : g;
  return CLASSIC.has(p.id) ? "Classic" : "Animated";
}
async function loadLib() {
  try {
    const r = await api("api/presets");
    lib = { presets: asList(r, "presets"), playlists: (r && r.playlists) || [] };
  } catch (e) { return; }
  renderLib();
  fillDefaultSelect();
}
function pressable(el, onTap, onLong) {
  let t = null, fired = false, sx = 0, sy = 0;
  const cancel = () => clearTimeout(t);
  el.addEventListener("pointerdown", (e) => {
    fired = false; sx = e.clientX; sy = e.clientY;
    t = setTimeout(() => { fired = true; if (navigator.vibrate) navigator.vibrate(15); onLong(); }, 500);
  });
  el.addEventListener("pointermove", (e) => { if (Math.hypot(e.clientX - sx, e.clientY - sy) > 10) cancel(); });
  ["pointerup", "pointercancel", "pointerleave"].forEach((ev) => el.addEventListener(ev, cancel));
  el.addEventListener("click", (e) => { if (fired) { fired = false; e.preventDefault(); return; } onTap(); });
  el.addEventListener("contextmenu", (e) => { e.preventDefault(); if (!fired) { fired = true; cancel(); onLong(); } });
}
function presetCard(p) {
  const b = document.createElement("button");
  b.type = "button"; b.className = "pcard"; b.dataset.id = p.id;
  b.innerHTML = `<span class="em">${esc(p.icon || (p.kind === "scene" ? "🎬" : "✨"))}</span><span class="nm">${esc(p.name)}</span>${p.favorite ? '<span class="st">★</span>' : ""}`;
  pressable(b, () => playPreset(p), () => presetMenu(p));
  return b;
}
function renderLib() {
  const favs = lib.presets.filter((p) => p.favorite);
  $("favWrap").hidden = !favs.length;
  $("favRow").replaceChildren(...favs.map(presetCard));
  const order = ["Classic", "Animated", "3D", "My scenes"], by = {};
  lib.presets.forEach((p) => { (by[groupOf(p)] = by[groupOf(p)] || []).push(p); });
  const names = order.filter((g) => by[g]).concat(Object.keys(by).filter((g) => !order.includes(g)));
  const frag = document.createDocumentFragment();
  names.forEach((g) => {
    const h = document.createElement("h3"); h.textContent = g; frag.appendChild(h);
    const grid = document.createElement("div"); grid.className = "pgrid";
    by[g].forEach((p) => grid.appendChild(presetCard(p)));
    frag.appendChild(grid);
  });
  $("presetGroups").replaceChildren(frag);
  renderPlaylists();
  markActive();
}
function markActive() {
  const cur = S && S.current, pl = S && S.playlist;
  document.querySelectorAll(".pcard").forEach((b) => b.classList.toggle("on", !!(S && S.power && cur && cur.kind === "preset" && cur.id === b.dataset.id)));
  document.querySelectorAll(".plcard").forEach((b) => b.classList.toggle("on", !!(pl && pl.playlist_id === b.dataset.id)));
  document.querySelectorAll(".plcard .plplay").forEach((b) => {
    const on = !!(pl && pl.playlist_id === b.closest(".plcard").dataset.id);
    b.textContent = on ? "Stop" : "Play";
  });
}
async function playPreset(p) {
  await run(async () => {
    applyState(await api(`api/presets/${encodeURIComponent(p.id)}/play`, "POST"));
  });
}
function presetMenu(p) {
  sheetPromise(`<h2>${esc(p.icon || "")} ${esc(p.name)}</h2>
    <div class="row"><button id="mPlay" class="primary" type="button">Play</button>
    <button id="mFav" type="button">${p.favorite ? "Remove ★" : "Add ★ favorite"}</button></div>
    ${p.builtin ? "" : '<button id="mDel" class="danger full" type="button">Delete</button>'}
    <button id="mNo" class="full" type="button">Close</button>`, (sh) => {
    sh.querySelector("#mNo").onclick = () => closeSheet(null);
    sh.querySelector("#mPlay").onclick = () => { closeSheet(null); playPreset(p); };
    sh.querySelector("#mFav").onclick = () => { closeSheet(null); run(async () => { await api(`api/presets/${encodeURIComponent(p.id)}/favorite`, "POST", { favorite: !p.favorite }); await loadLib(); }); };
    const d = sh.querySelector("#mDel");
    if (d) d.onclick = async () => {
      closeSheet(null);
      if (!(await askConfirm("Delete preset?", `"${p.name}" will be removed.`))) return;
      run(async () => { await api(`api/presets/${encodeURIComponent(p.id)}`, "DELETE"); toast("Deleted", "ok"); await loadLib(); });
    };
  });
}
$("saveCurrent").onclick = async () => {
  const name = await askText("Save current as preset", S && S.current && S.current.name !== "--" ? S.current.name : "");
  if (!name) return;
  run(async () => { await api("api/presets", "POST", { from_current: true, name }); toast(`Saved "${name}"`, "ok"); await loadLib(); });
};

/* playlists */
function renderPlaylists() {
  const row = $("plRow"); row.replaceChildren();
  lib.playlists.forEach((pl) => {
    const d = document.createElement("div");
    d.className = "plcard"; d.dataset.id = pl.id;
    d.innerHTML = `<b>${esc(pl.name)}</b><span class="muted">${(pl.items || []).length} presets${pl.shuffle ? " · shuffle" : ""}${pl.random_seconds ? " · " + fmtRandom(pl.random_seconds) : ""}</span>
      <div class="row"><button class="small primary plplay" type="button">Play</button><button class="small secondary pled" type="button">Edit</button></div>`;
    d.querySelector(".plplay").onclick = () => run(async () => {
      const running = S && S.playlist && S.playlist.playlist_id === pl.id;
      applyState(await api(running ? "api/playlists/stop" : `api/playlists/${encodeURIComponent(pl.id)}/play`, "POST"));
    });
    d.querySelector(".pled").onclick = () => playlistEditor(pl);
    row.appendChild(d);
  });
  const n = document.createElement("button");
  n.type = "button"; n.className = "plcard plnew"; n.textContent = "+ New";
  n.onclick = () => playlistEditor(null);
  row.appendChild(n);
  markActive();
}
function fmtMin(s) { const m = s / 60; return Number.isInteger(m) ? String(m) : m.toFixed(1); }
function fmtRandom(r) { return `${fmtMin(r[0])}–${fmtMin(r[1])} min`; }
function playlistEditor(pl) {
  const rnd = pl && pl.random_seconds ? pl.random_seconds : null;
  const items = (pl && pl.items ? pl.items : []).map((i) => ({ preset_id: i.preset_id, seconds: i.seconds }));
  if (!items.length && lib.presets[0]) items.push({ preset_id: lib.presets[0].id, seconds: 60 });
  const opts = (sel) => lib.presets.map((p) => `<option value="${esc(p.id)}"${p.id === sel ? " selected" : ""}>${esc((p.icon || "") + " " + p.name)}</option>`).join("");
  const sh = openSheet(`<h2>${pl ? "Edit playlist" : "New playlist"}</h2>
    <label>Name<input id="plName" type="text" maxlength="60" value="${esc(pl ? pl.name : "")}" placeholder="Evening mix"></label>
    <div id="plItems"></div>
    <button id="plAdd" class="secondary full" type="button">+ Add preset</button>
    <label class="check"><input id="plShuf" type="checkbox"${pl && pl.shuffle ? " checked" : ""}> Shuffle</label>
    <label class="check"><input id="plRnd" type="checkbox"${rnd ? " checked" : ""}> Random length</label>
    <div id="plRndBox" class="row"${rnd ? "" : " hidden"}>
      <label>Min (minutes)<input id="plMin" type="number" min="0.2" max="1440" step="any" inputmode="decimal" value="${rnd ? fmtMin(rnd[0]) : 10}"></label>
      <label>Max (minutes)<input id="plMax" type="number" min="0.2" max="1440" step="any" inputmode="decimal" value="${rnd ? fmtMin(rnd[1]) : 30}"></label>
    </div>
    <div class="row"><button id="plNo" type="button">Cancel</button><button id="plOk" class="primary" type="button">Save</button></div>
    ${pl ? '<button id="plDel" class="danger full" type="button">Delete playlist</button>' : ""}`);
  sheetResolve = null;
  const rndOn = () => sh.querySelector("#plRnd").checked;
  const draw = () => {
    sh.querySelector("#plRndBox").hidden = !rndOn();
    sh.querySelector("#plItems").innerHTML = items.map((it, i) => `<div class="itemrow">
      <select data-i="${i}" class="ps">${opts(it.preset_id)}</select>
      <input data-i="${i}" class="pt"${rndOn() ? " hidden" : ""} type="number" min="1" inputmode="numeric" value="${esc(Math.round(it.seconds))}" aria-label="Seconds">
      <button data-i="${i}" class="rmi danger" type="button" aria-label="Remove">&times;</button></div>`).join("")
      + (rndOn() ? '<p class="muted" style="margin:0 0 8px">Each preset plays a random length</p>'
        : '<p class="muted" style="margin:0 0 8px">Seconds each preset plays</p>');
    sh.querySelectorAll(".ps").forEach((e) => e.onchange = () => { items[+e.dataset.i].preset_id = e.value; });
    sh.querySelectorAll(".pt").forEach((e) => e.oninput = () => { items[+e.dataset.i].seconds = Math.max(1, +e.value || 1); });
    sh.querySelectorAll(".rmi").forEach((e) => e.onclick = () => { items.splice(+e.dataset.i, 1); draw(); });
  };
  draw();
  sh.querySelector("#plRnd").onchange = draw;
  sh.querySelector("#plAdd").onclick = () => { items.push({ preset_id: (lib.presets[0] || {}).id, seconds: 60 }); draw(); };
  sh.querySelector("#plNo").onclick = () => closeSheet(null);
  sh.querySelector("#plOk").onclick = () => run(async () => {
    const name = sh.querySelector("#plName").value.trim();
    if (!name) { toast("Give the playlist a name."); return; }
    if (!items.length) { toast("Add at least one preset."); return; }
    let random_seconds = null;
    if (rndOn()) {
      const lo = Math.round(+sh.querySelector("#plMin").value * 60), hi = Math.round(+sh.querySelector("#plMax").value * 60);
      if (!(lo >= 10 && lo <= hi && hi <= 86400)) { toast("Random length: min at least 10 s, max at least min, up to 24 h."); return; }
      random_seconds = [lo, hi];
    }
    const body = { name, items, shuffle: sh.querySelector("#plShuf").checked, random_seconds };
    if (pl) await api(`api/playlists/${encodeURIComponent(pl.id)}`, "PUT", body); else await api("api/playlists", "POST", body);
    closeSheet(null); toast("Playlist saved", "ok"); await loadLib();
  });
  const d = sh.querySelector("#plDel");
  if (d) d.onclick = async () => {
    closeSheet(null);
    if (!(await askConfirm("Delete playlist?", `"${pl.name}" will be removed.`))) return;
    run(async () => { await api(`api/playlists/${encodeURIComponent(pl.id)}`, "DELETE"); await loadLib(); });
  };
}

/* state + power + sliders */
let lastEdit = 0;
function applyState(st) { if (st && typeof st === "object" && "power" in st) { S = st; renderPlay(); } else pollState(); }
function renderPlay() {
  if (!S) return;
  const pb = $("powerBtn");
  pb.classList.toggle("on", !!S.power); pb.setAttribute("aria-pressed", String(!!S.power));
  $("powerTxt").textContent = S.power ? "On" : "Off";
  const editing = Date.now() - lastEdit < 1500;
  if (!editing && document.activeElement !== $("s-bright") && S.brightness != null) $("s-bright").value = S.brightness;
  if (!editing && document.activeElement !== $("s-speed") && S.speed != null) $("s-speed").value = S.speed;
  $("o-bright").textContent = Math.round(+$("s-bright").value * 100) + "%";
  $("o-speed").textContent = (+$("s-speed").value).toFixed(2) + "x";
  const pc = $("previewChip"); pc.setAttribute("aria-pressed", String(!!S.preview_only));
  $("mqttDot").className = "mdot " + (S.mqtt === "connected" ? "connected" : S.mqtt === "error" ? "error" : "");
  $("mqttDot").title = "Home Assistant link: " + (S.mqtt || "off");
  let now = "Nothing playing";
  if (S.playlist) {
    const pl = lib.playlists.find((x) => x.id === S.playlist.playlist_id), pr = lib.presets.find((x) => x.id === S.playlist.preset_id);
    now = `${pl ? pl.name : "Playlist"}${pr ? ": " + pr.name : ""}`;
  } else if (S.current && S.current.name) now = S.current.name;
  if (!S.power) now += " (off)";
  $("nowText").textContent = now;
  if (window.Wave3) window.Wave3.onState(S);
  $("mqttStatus").textContent = "MQTT: " + ({ connected: "connected", off: "off", error: "error - check broker settings" }[S.mqtt] || S.mqtt || "off");
  renderNext();
  markActive();
}
$("powerBtn").onclick = () => run(async () => {
  const on = !(S && S.power);
  if (S) { S.power = on; renderPlay(); }
  applyState(await api("api/power", "POST", { on }));
});
const sendParams = debounce(() => run(async () => {
  await api("api/effects/params", "POST", { brightness: +$("s-bright").value, speed: +$("s-speed").value });
}), 120);
["s-bright", "s-speed"].forEach((id) => $(id).oninput = () => {
  lastEdit = Date.now();
  $("o-bright").textContent = Math.round(+$("s-bright").value * 100) + "%";
  $("o-speed").textContent = (+$("s-speed").value).toFixed(2) + "x";
  sendParams();
});
$("previewChip").onclick = () => run(async () => applyState(await api("api/preview_only", "POST", { on: !(S && S.preview_only) })));
const handBack = () => run(async () => { applyState(await api("api/handback", "POST")); toast("Handed back to WLED", "ok"); });
$("handback").onclick = handBack; $("handback2").onclick = handBack;

/* scene prompt */
const SCENE_SUGGESTIONS = ["Classic warm twinkle", "Candy cane spiral", "Snowfall", "Fireplace glow"];
let sceneBusy = false, lastScene = null;
SCENE_SUGGESTIONS.forEach((t) => {
  const b = document.createElement("button");
  b.className = "chip"; b.type = "button"; b.textContent = t;
  b.onclick = () => { $("scenePrompt").value = t; };
  $("sceneChips").appendChild(b);
});
function showScene(r) {
  if (!r || !r.recipe) { $("sceneInfo").innerHTML = ""; $("sceneSavePreset").hidden = true; return; }
  lastScene = r.recipe;
  $("sceneInfo").innerHTML = `<div class="sceneinfo"><b>${esc(r.recipe.name)}</b><div class="muted">${esc(r.recipe.description || "")}</div>`
    + (r.note ? `<p class="warn">${esc(r.note)}</p>` : "") + (r.warnings || []).map((w) => `<p class="warn">${esc(w)}</p>`).join("") + "</div>";
  $("sceneJson").value = JSON.stringify(r.recipe, null, 2);
  $("sceneSavePreset").hidden = false;
}
/* ornaments: found once by Claude in the scan photos; lighting them up needs no further request */
const ornScene = (name, layer) => ({ name, layers: [{ type: "solid", color: "warm", opacity: 0.12 }, Object.assign({ type: "ornaments", blend: "over" }, layer)] });
async function playOrnaments(recipe) {
  setSceneBusy(true, "Applying...");
  try { showScene(await api("api/scene/apply", "POST", { recipe })); pollState(); }
  catch (e) { toast(friendly(e), "err"); }
  finally { setSceneBusy(false); }
}
function paintOrnaments(r) {
  const list = asList(r, "ornaments"), chip = (box, text, fn, rgb) => {
    const b = document.createElement("button");
    b.className = "chip"; b.type = "button"; b.textContent = text;
    if (rgb) b.style.borderColor = `rgb(${rgb.map(Number).join(",")})`;
    b.onclick = fn; $(box).appendChild(b); return b;
  };
  $("ornPlay").innerHTML = ""; $("ornList").innerHTML = "";
  $("ornHelp").textContent = list.length ? "Tap one to light it up; press and hold to remove it. You can also name them in a scene, like \"fire around the football\"."
    : "Claude looks at your scan photos and finds your ornaments, so scenes can light them up. Your scan photos are sent to Claude.";
  $("ornFind").textContent = list.length ? "Find them again" : "Find my ornaments";
  if (list.length) {
    chip("ornPlay", "All in their own color", () => playOrnaments(ornScene("Ornament glow", { names: "all", lights: 6 })));
    chip("ornPlay", "Ornament tour", () => playOrnaments(ornScene("Ornament tour", { names: "all", lights: 12, motion: "tour", period_s: 3 })));
    chip("ornPlay", "Twinkle", () => playOrnaments(ornScene("Ornament twinkle", { names: "all", lights: 6, motion: "twinkle", period_s: 4 })));
  }
  list.forEach((o) => {
    let held = false, timer = null;
    const b = chip("ornList", o.name, () => { if (held) { held = false; return; } playOrnaments(ornScene(o.name, { names: [o.name], lights: 10 })); }, o.color);
    const stop = () => clearTimeout(timer);
    b.onpointerdown = () => { held = false; timer = setTimeout(async () => {
      held = true;
      if (await askConfirm("Remove this ornament?", `"${o.name}" will no longer be used in new scenes.`)) run(async () => paintOrnaments(await api("api/ornaments/remove", "POST", { name: o.name })));
      held = false;
    }, 600); };
    b.onpointerup = stop; b.onpointerleave = stop; b.onpointercancel = stop; b.oncontextmenu = (e) => e.preventDefault();
  });
  $("ornPics").hidden = !(r.pictures || []).length || !list.length;
  $("ornPicList").innerHTML = (r.pictures || []).map((v) => `<p class="muted">${esc(v)}</p><img loading="lazy" src="api/ornaments/${encodeURIComponent(v)}.jpg?t=${Date.now()}" alt="Ornaments on the ${esc(v)} side" style="width:100%;border-radius:8px">`).join("");
}
$("ornFind").onclick = async () => {
  $("ornFind").disabled = true;
  $("ornState").innerHTML = '<span class="spin"></span>Claude is looking for your ornaments. This can take a minute or two...';
  try { const r = await api("api/ornaments/find", "POST"); paintOrnaments(r); $("ornState").textContent = `Found ${r.ornaments.length} ornaments.`; }
  catch (e) { $("ornState").innerHTML = `<span class="bad">${esc(friendly(e))}</span>`; }
  finally { $("ornFind").disabled = false; }
};
api("api/ornaments").then(paintOrnaments).catch(() => { $("ornBox").hidden = true; });
function setSceneBusy(on, msg) {
  sceneBusy = on;
  ["sceneCreate", "sceneRefine", "sceneApply"].forEach((id) => $(id).disabled = on);
  $("sceneState").innerHTML = on ? `<span class="spin"></span>${esc(msg)}` : "";
}
async function generateScene(refine) {
  const prompt = $("scenePrompt").value.trim();
  if (!prompt) { toast("Describe the scene first."); return; }
  setSceneBusy(true, refine ? "Asking Claude to tweak the scene (up to a minute)..." : "Asking Claude (up to a minute)...");
  try { showScene(await api("api/scene/generate", "POST", { prompt, refine })); pollState(); }
  catch (e) { toast(friendly(e), "err"); }
  finally { setSceneBusy(false); }
}
$("sceneCreate").onclick = () => generateScene(false);
$("sceneRefine").onclick = () => generateScene(true);
$("sceneApply").onclick = async () => {
  let recipe;
  try { recipe = JSON.parse($("sceneJson").value); } catch (e) { toast("Scene JSON is not valid: " + e.message, "err"); return; }
  setSceneBusy(true, "Applying...");
  try { showScene(await api("api/scene/apply", "POST", { recipe })); pollState(); }
  catch (e) { toast(friendly(e), "err"); }
  finally { setSceneBusy(false); }
};
$("sceneSavePreset").onclick = async () => {
  const name = await askText("Save scene as preset", (lastScene && lastScene.name) || "");
  if (!name) return;
  run(async () => { await api("api/presets", "POST", { from_current: true, name }); toast(`Saved "${name}"`, "ok"); await loadLib(); });
};
$("oldScenes").ontoggle = () => { if ($("oldScenes").open) loadSavedScenes(); };
async function loadSavedScenes() {
  let r;
  try { r = await api("api/scenes"); } catch (e) { return; }
  const box = $("sceneList"), list = asList(r, "scenes");
  box.innerHTML = list.length ? "" : '<p class="muted">No older saved scenes.</p>';
  list.forEach((s) => {
    const d = document.createElement("div");
    d.className = "saved";
    d.innerHTML = `<div class="nm">${esc(s.name)}</div><button class="small secondary ld" type="button">Load</button><button class="small danger dl" type="button">Delete</button>`;
    d.querySelector(".ld").onclick = () => run(async () => {
      const res = await api("api/scenes/load", "POST", { name: s.name });
      $("scenePrompt").value = s.prompt || ""; showScene(res); pollState();
    });
    d.querySelector(".dl").onclick = async () => {
      if (!(await askConfirm("Delete saved scene?", `"${s.name}" will be removed.`))) return;
      run(async () => { await api("api/scenes/" + encodeURIComponent(s.name), "DELETE"); loadSavedScenes(); });
    };
    box.appendChild(d);
  });
}

/* ======================================================================
   SCHEDULE
   ====================================================================== */
let schedules = [];
const DAYN = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
function fmtClock(hhmm) {
  const [h, m] = String(hhmm || "00:00").split(":").map(Number), ap = h >= 12 ? "PM" : "AM";
  return `${((h + 11) % 12) + 1}:${String(m).padStart(2, "0")} ${ap}`;
}
function trigText(t) {
  if (!t) return "";
  const off = t.offset_min || 0;
  if (t.type === "time") return fmtClock(t.time);
  const base = t.type;
  if (!off) return base;
  return `${Math.abs(off)} min ${off < 0 ? "before" : "after"} ${base}`;
}
function daysText(d) {
  const s = [...(d || [])].sort().join(",");
  return s === "0,1,2,3,4,5,6" ? "Every day" : s === "0,1,2,3,4" ? "Weekdays" : s === "5,6" ? "Weekends" : (d || []).map((i) => DAYN[i]).join(" ");
}
function targetName(t) {
  if (!t) return "";
  if (t.playlist_id) { const p = lib.playlists.find((x) => x.id === t.playlist_id); return p ? p.name : "playlist"; }
  const p = lib.presets.find((x) => x.id === t.preset_id); return p ? p.name : t.preset_id;
}
function fmtWhen(v) {
  let d = typeof v === "number" ? new Date(v < 1e12 ? v * 1000 : v) : new Date(v);
  if (isNaN(d)) return String(v);
  const now = new Date(), day0 = (x) => new Date(x.getFullYear(), x.getMonth(), x.getDate()).getTime();
  const diff = Math.round((day0(d) - day0(now)) / 864e5);
  const t = d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  return (diff === 0 ? "today" : diff === 1 ? "tomorrow" : d.toLocaleDateString([], { weekday: "long" })) + " at " + t;
}
function renderNext() {
  const ev = S && S.next_event;
  $("nextText").textContent = ev ? `${ev.action === "off" ? "Off" : "On"} ${fmtWhen(ev.time)}${ev.schedule_name ? " (" + ev.schedule_name + ")" : ""}` : "Nothing scheduled";
}
async function loadSchedules() {
  if (!lib.presets.length) await loadLib();
  try { schedules = asList(await api("api/schedules"), "schedules"); } catch (e) { toast(friendly(e), "err"); return; }
  const box = $("schedList");
  if (!schedules.length) { box.innerHTML = '<div class="card muted">No schedules yet. Add one to turn the tree on at sunset, for example.</div>'; return; }
  box.replaceChildren(...schedules.map((s) => {
    const d = document.createElement("div");
    d.className = "card sched" + (s.enabled === false ? " off" : "");
    d.innerHTML = `<div class="tx" role="button" tabindex="0"><b>${esc(s.name)}</b>
      <small>${esc(daysText(s.days))} · On ${esc(trigText(s.on))}${s.off ? " · Off " + esc(trigText(s.off)) : ""}</small>
      <small>${esc(targetName(s.target))}</small></div>
      <button class="sw" role="switch" aria-checked="${s.enabled !== false}" aria-label="Enabled" type="button"></button>`;
    d.querySelector(".tx").onclick = () => scheduleEditor(s);
    d.querySelector(".sw").onclick = () => run(async () => {
      await api(`api/schedules/${encodeURIComponent(s.id)}`, "PUT", { enabled: s.enabled === false }); await loadSchedules(); pollState();
    });
    return d;
  }));
}
$("schedAdd").onclick = () => scheduleEditor(null);
function scheduleEditor(s) {
  const e = s || { name: "", days: [0, 1, 2, 3, 4, 5, 6], enabled: true, on: { type: "sunset", offset_min: 0, time: "17:00" }, off: { type: "time", time: "23:00", offset_min: 0 }, target: { preset_id: (lib.presets[0] || {}).id } };
  const on = { type: "sunset", time: "17:00", offset_min: 0, ...e.on }, off = e.off ? { type: "time", time: "23:00", offset_min: 0, ...e.off } : { type: "none", time: "23:00", offset_min: 0 };
  const days = new Set(e.days);
  const tsel = e.target && e.target.playlist_id ? "pl:" + e.target.playlist_id : "pr:" + (e.target && e.target.preset_id);
  const hasB = e.brightness != null;
  const sh = openSheet(`<h2>${s ? "Edit schedule" : "New schedule"}</h2>
    <label>Name<input id="sName" type="text" maxlength="60" value="${esc(e.name)}" placeholder="Evenings"></label>
    <div class="dayrow" id="sDays">${DAYN.map((n, i) => `<button type="button" data-d="${i}" class="${days.has(i) ? "on" : ""}" aria-label="${n}">${n[0]}</button>`).join("")}</div>
    <div class="grid2"><label>Turn on<select id="onType"><option value="time">At time</option><option value="sunset">Sunset</option><option value="sunrise">Sunrise</option></select></label>
      <label id="onTimeL">Time<input id="onTime" type="time" value="${esc(on.time)}"></label>
      <label id="onOffL">Offset (min, - = before)<input id="onOff" type="number" inputmode="numeric" value="${esc(on.offset_min || 0)}"></label></div>
    <div class="grid2"><label>Turn off<select id="offType"><option value="time">At time</option><option value="sunrise">Sunrise</option><option value="none">Don't turn off</option></select></label>
      <label id="offTimeL">Time<input id="offTime" type="time" value="${esc(off.time)}"></label>
      <label id="offOffL">Offset (min)<input id="offOff" type="number" inputmode="numeric" value="${esc(off.offset_min || 0)}"></label></div>
    <label>What to play<select id="sTarget">
      <optgroup label="Presets">${lib.presets.map((p) => `<option value="pr:${esc(p.id)}">${esc((p.icon || "") + " " + p.name)}</option>`).join("")}</optgroup>
      <optgroup label="Playlists">${lib.playlists.map((p) => `<option value="pl:${esc(p.id)}">${esc(p.name)}</option>`).join("")}</optgroup></select></label>
    <label class="check"><input id="sBrOn" type="checkbox"${hasB ? " checked" : ""}> Set brightness</label>
    <input id="sBr" type="range" min="0.05" max="1" step="0.01" value="${hasB ? e.brightness : 0.6}"${hasB ? "" : " disabled"}>
    <p class="muted">Home Assistant automations also work.</p>
    <div class="row"><button id="sNo" type="button">Cancel</button><button id="sOk" class="primary" type="button">Save</button></div>
    ${s ? '<button id="sDel" class="danger full" type="button">Delete schedule</button>' : ""}`);
  sheetResolve = null;
  sh.querySelector("#onType").value = on.type; sh.querySelector("#offType").value = off.type === "sunset" ? "time" : off.type;
  sh.querySelector("#sTarget").value = tsel;
  const vis = () => {
    const ot = sh.querySelector("#onType").value, ft = sh.querySelector("#offType").value;
    sh.querySelector("#onTimeL").style.display = ot === "time" ? "" : "none";
    sh.querySelector("#onOffL").style.display = ot === "time" ? "none" : "";
    sh.querySelector("#offTimeL").style.display = ft === "time" ? "" : "none";
    sh.querySelector("#offOffL").style.display = ft === "sunrise" ? "" : "none";
    sh.querySelector("#sBr").disabled = !sh.querySelector("#sBrOn").checked;
  };
  ["onType", "offType", "sBrOn"].forEach((id) => sh.querySelector("#" + id).onchange = vis);
  vis();
  sh.querySelectorAll("#sDays button").forEach((b) => b.onclick = () => { const d = +b.dataset.d; days.has(d) ? days.delete(d) : days.add(d); b.classList.toggle("on", days.has(d)); });
  sh.querySelector("#sNo").onclick = () => closeSheet(null);
  sh.querySelector("#sOk").onclick = () => run(async () => {
    const name = sh.querySelector("#sName").value.trim();
    if (!name) { toast("Give the schedule a name."); return; }
    if (!days.size) { toast("Pick at least one day."); return; }
    const trig = (type, time, offset) => type === "time" ? { type, time: time || "00:00", offset_min: 0 } : { type, offset_min: parseInt(offset, 10) || 0 };
    const ot = sh.querySelector("#onType").value, ft = sh.querySelector("#offType").value;
    const [kind, id] = [sh.querySelector("#sTarget").value.slice(0, 2), sh.querySelector("#sTarget").value.slice(3)];
    const body = { name, enabled: e.enabled !== false, days: [...days].sort(), on: trig(ot, sh.querySelector("#onTime").value, sh.querySelector("#onOff").value),
      off: ft === "none" ? null : trig(ft, sh.querySelector("#offTime").value, sh.querySelector("#offOff").value),
      target: kind === "pl" ? { playlist_id: id } : { preset_id: id } };
    if (sh.querySelector("#sBrOn").checked) body.brightness = +sh.querySelector("#sBr").value;
    if (s) await api(`api/schedules/${encodeURIComponent(s.id)}`, "PUT", body); else await api("api/schedules", "POST", body);
    closeSheet(null); toast("Schedule saved", "ok"); await loadSchedules(); pollState();
  });
  const d = sh.querySelector("#sDel");
  if (d) d.onclick = async () => {
    closeSheet(null);
    if (!(await askConfirm("Delete schedule?", `"${s.name}" will be removed.`))) return;
    run(async () => { await api(`api/schedules/${encodeURIComponent(s.id)}`, "DELETE"); await loadSchedules(); pollState(); });
  };
}

/* ======================================================================
   MAP WIZARD
   ====================================================================== */
const VIEWS = ["front", "right", "back", "left"];
const HINTS = {
  front: "Position 1 (reference). Stand at the 'front', tape a mark on the floor, camera at trunk height. This side defines +x to the right.",
  right: "Position 2. Walk counter-clockwise (seen from above) a quarter turn to the next tape mark. Same distance and height, aimed at the trunk.",
  back: "Position 3. Another quarter turn counter-clockwise: directly opposite the front. Same distance and height.",
  left: "Position 4. Last quarter turn counter-clockwise. Then build the 3D tree.",
};
const STEPS = ["Lights", "Camera", "Scan", "Build", "Done"];
let wiz = { step: 1, mode: "blink", view: "front" };
try { Object.assign(wiz, JSON.parse(localStorage.getItem("treemap.wiz") || "{}")); } catch (e) { /* ignore */ }
let wizInit = false, camOn = false, scanning = false, abortCtl = null, solved = false;
const saveWiz = () => { try { localStorage.setItem("treemap.wiz", JSON.stringify(wiz)); } catch (e) { /* private mode */ } };
const isMapped = () => !!((S && S.mapped) || (ST && ST.has_coords));

function renderWizard() {
  if (!wizInit && S && ST) {
    wizInit = true;
    if (!localStorage.getItem("treemap.wiz") && isMapped()) wiz.step = 5;   // already mapped: show the finished screen
  }
  if (CAM_MODES.includes(wiz.mode) && !window.isSecureContext) { wiz.mode = null; wizPhoneTried = true; }
  document.querySelectorAll("#tab-map .step").forEach((el) => el.hidden = el.id !== "step-" + wiz.step);
  $("dots").innerHTML = STEPS.map((n, i) => `<li class="${i + 1 < wiz.step ? "done" : i + 1 === wiz.step ? "cur" : ""}"><button type="button" data-s="${i + 1}"${i + 1 > wiz.step ? " disabled" : ""}><i></i>${n}</button></li>`).join("");
  $("dots").querySelectorAll("button").forEach((b) => b.onclick = () => gotoStep(+b.dataset.s));
  // step 2
  const classic = wiz.mode === "phone" || wiz.mode === "droidcam";
  $("chBlink").classList.toggle("sel", wiz.mode === "blink");
  $("chWalk").classList.toggle("sel", wiz.mode === "walk");
  $("chClassic").classList.toggle("sel", classic || classicOpen);
  $("classicBox").hidden = !(classic || classicOpen);
  $("chPhone").classList.toggle("sel", wiz.mode === "phone");
  $("chDroid").classList.toggle("sel", wiz.mode === "droidcam");
  $("httpsNote").hidden = window.isSecureContext || !wizPhoneTried;
  $("droidBox").hidden = wiz.mode !== "droidcam";
  $("step2Next").disabled = !wiz.mode;
  // step 3
  renderViewPick();
  const ph = CAM_MODES.includes(wiz.mode), walk = wiz.mode === "walk";
  $("phoneBox").hidden = !ph; $("droidView").hidden = ph;
  $("viewCard").hidden = walk; $("walkCard").hidden = !walk;
  $("btnScan").hidden = walk; $("btnWalk").hidden = !walk || walking; $("btnWalkFinish").hidden = !walking;
  $("btnCam").hidden = !ph || camOn; $("btnPreview").hidden = ph;
  $("aiCleanCard").hidden = $("buildCard").hidden = walk;
  $("walkBuilt").hidden = !walk;
  if (window.Wave3) window.Wave3.onWizard();
  renderStatusParts();
  syncResources();
  if (wiz.step === 5) mountDone();
  saveWiz();
}
let wizPhoneTried = false, classicOpen = false, walking = false;
const CAM_MODES = ["phone", "blink", "walk"];       // modes that use this phone's camera
function gotoStep(n) {
  if (scanning) return;
  wiz.step = n; renderWizard();
  if (n === 4 && !$("solveThr").value && cfg) $("solveThr").value = cfg.threshold;
  window.scrollTo(0, 0);
}
document.querySelectorAll("#tab-map [data-go]").forEach((b) => b.onclick = () => gotoStep(+b.dataset.go));
$("goPlay").onclick = () => selectTab("play");
$("remap").onclick = () => { wiz = { step: 1, mode: wiz.mode, view: "front" }; solved = false; $("solveStats").innerHTML = ""; renderWizard(); };

/* step 1 */
$("wizTest").onclick = () => run(async () => {
  $("wizNodes").innerHTML = '<p class="muted">Testing...</p>';
  await testNodes(null, $("wizNodes"));
});
async function testNodes(nodes, target) {
  const r = await api("api/test_nodes", "POST", nodes ? { nodes } : {});
  target.innerHTML = r.nodes.map((n) => n.ok
    ? `<div class="res"><b>${esc(n.name)}</b> ${esc(n.ip)}: <span class="good">reachable</span>, WLED ${esc(n.version)}, ${n.count} LEDs${n.count_match ? "" : ` <span class="bad">(config says ${n.configured_count})</span>`}</div>`
    : `<div class="res"><b>${esc(n.name)}</b> ${esc(n.ip)}: <span class="bad">unreachable</span> ${esc(n.error || "")}</div>`).join("");
  // An output configured in WLED need not have a strand on it (controllers ship with spare outputs), and a second
  // strand may have its own controller.  So: fix a wrong length, and only offer - never assume - another output.
  const seen = new Set();
  const have = nodes || (cfg && cfg.nodes) || [];
  const offer = (text, ip, o) => {
    const b = document.createElement("button");
    b.className = "secondary full"; b.type = "button"; b.textContent = text;
    b.onclick = async () => {
      if (currentTab !== "settings") await selectTab("settings");    // it reloads the form, so add the rows after
      addStrands(ip, o.count, [o]);
    };
    target.appendChild(b);
  };
  r.nodes.filter((n) => n.ok && n.outputs && n.outputs.length).forEach((n) => {
    if (seen.has(n.ip)) return;
    seen.add(n.ip);
    const mine = have.filter((m) => m.ip === n.ip), spare = [];
    n.outputs.forEach((o) => {
      const m = mine.find((x) => (x.start || 0) === o.start);
      if (!m) spare.push(o);
      else if (+m.count !== o.count) offer(`${m.name}: use WLED's length (${o.count} lights)`, n.ip, o);
    });
    if (!spare.length) return;
    target.insertAdjacentHTML("beforeend", `<p class="muted">${esc(n.ip)} has ${spare.length} more output${spare.length > 1 ? "s" : ""} in WLED. Add one only if a strand is plugged into that same controller. A strand with its own controller has its own address: use Scan for WLED in Settings.</p>`);
    spare.forEach((o) => offer(`Add lights ${o.start}-${o.start + o.count - 1} on ${n.ip}`, n.ip, o));
  });
}

/* step 2 */
const pickCamMode = (m) => {
  wizPhoneTried = true;
  if (!window.isSecureContext) { wiz.mode = null; renderWizard(); return; }
  wiz.mode = m; renderWizard();
};
$("chBlink").onclick = () => { classicOpen = false; pickCamMode("blink"); };
$("chWalk").onclick = () => { classicOpen = false; pickCamMode("walk"); };
$("chClassic").onclick = () => { classicOpen = true; if (!classicMode()) wiz.mode = null; renderWizard(); };
const classicMode = () => wiz.mode === "phone" || wiz.mode === "droidcam";
$("chPhone").onclick = () => pickCamMode("phone");
$("chDroid").onclick = () => { wiz.mode = "droidcam"; renderWizard(); };
$("useDroid").onclick = () => { wiz.mode = "droidcam"; renderWizard(); };
const saveCam = debounce((v) => run(async () => {
  const c = await api("api/config", "POST", { camera_index: /^\s*\d+\s*$/.test(v) ? +v : v.trim() });
  cfg = c || cfg;
}), 600);
$("wizCam").oninput = () => { $("cfgCam").value = $("wizCam").value; saveCam($("wizCam").value); };
$("wizFindCam").onclick = () => run(async () => {
  $("camResults").innerHTML = '<p class="muted">Trying camera indexes 0-5...</p>';
  const r = await api("api/find_camera", "POST");
  $("camResults").innerHTML = "";
  r.cameras.forEach((c) => {
    const d = document.createElement("div");
    d.className = "cam";
    d.innerHTML = c.ok ? `<img src="${c.thumbnail}" alt=""><div>Index ${c.index} (${c.width}x${c.height})</div><button class="small secondary" type="button">Use ${c.index}</button>`
      : `<div class="muted">Index ${c.index}: not available</div>`;
    const b = d.querySelector("button");
    if (b) b.onclick = () => { $("wizCam").value = c.index; $("cfgCam").value = c.index; saveCam(String(c.index)); toast(`Camera ${c.index} selected`, "ok"); };
    $("camResults").appendChild(d);
  });
});

/* step 3: views */
function renderViewPick() {
  const box = $("viewPick"), views = (ST && ST.views) || {};
  box.innerHTML = VIEWS.map((v) => {
    const s = views[v] || {};
    return `<button type="button" data-view="${v}" class="${v === wiz.view ? "active" : ""} ${s.exists ? "done" : ""}">${v}<small>${s.exists ? `${s.detected}/${s.total}` : "--"}</small></button>`;
  }).join("");
  box.querySelectorAll("button").forEach((b) => b.onclick = () => { if (scanning) return; wiz.view = b.dataset.view; $("scanResult").textContent = ""; renderViewPick(); saveWiz(); });
  VIEWS.forEach((v) => $("pos-" + v).classList.toggle("sel", v === wiz.view));
  $("viewHint").textContent = HINTS[wiz.view];
  const n = VIEWS.filter((v) => views[v] && views[v].exists).length;
  $("step3Next").disabled = (wiz.mode === "walk" ? !solved : n < 2) || scanning || walking;
}

/* resources: camera + mjpeg stream held only while needed */
function syncResources() {
  const onMap = currentTab === "map";
  const wantCam = onMap && wiz.step === 3 && CAM_MODES.includes(wiz.mode);
  if (!wantCam && camOn && !scanning) stopCamera();
  if (wantCam && !camOn && !camStarting && !camFailed) startCamera();
  const refining = ST && ST.mode === "refining";
  const wantStream = onMap && ((wiz.step === 3 && wiz.mode === "droidcam") || (wiz.step === 4 && refining));
  const img = wiz.step === 4 ? $("refImg") : $("stream");
  [$("stream"), $("refImg")].forEach((el) => { if (el !== img || !wantStream) el.removeAttribute("src"); });
  if (wantStream && !img.getAttribute("src")) img.src = "stream.mjpg?" + Date.now();
  if (window.Tree3D && currentTab !== "play" && !(onMap && wiz.step === 5)) window.Tree3D.destroy();
}
let camStarting = false, camFailed = false, nextLens = null;
/* lens picker: shared by classic, blink and walk modes (MapCam.open does the work) */
function renderLens(info) {
  const box = $("lensBox"), sel = $("lensSel");
  if (!info) { box.hidden = true; return; }
  const cams = (info.cameras || []).filter((c) => c.deviceId);
  box.hidden = false;
  sel.innerHTML = cams.map((c) => `<option value="${esc(c.deviceId)}"${c.deviceId === info.deviceId ? " selected" : ""}>${esc(c.name)}</option>`).join("");
  sel.hidden = cams.length < 2; sel.disabled = scanning || walking;
  $("camInfo").textContent = info.desc || "";
}
$("lensSel").onchange = () => {
  if (scanning || walking) return;
  nextLens = $("lensSel").value;
  window.MapCam.close(); camOn = false; camFailed = false; startCamera();
};
async function startCamera() {
  if (camStarting || camOn) return;
  camStarting = true; camFailed = false;
  $("camMsg").hidden = false; $("camMsg").textContent = "Starting camera...";
  try {
    const info = await window.MapCam.open($("camVideo"), Object.assign({ facingMode: "environment" }, nextLens ? { deviceId: nextLens } : {}));
    nextLens = null;
    camOn = true; $("camMsg").hidden = true; $("btnCam").hidden = true;
    $("camVideo").dataset.size = info.width + "x" + info.height;
    renderLens(info);
    if (currentTab !== "map" || wiz.step !== 3) stopCamera();
  } catch (e) {
    camFailed = true; camOn = false;
    $("camMsg").textContent = friendly(e); $("btnCam").hidden = false;
    toast(friendly(e), "err");
  } finally { camStarting = false; }
}
function stopCamera() {
  if (window.MapCam) window.MapCam.close();
  renderLens(null);
  camOn = false; $("camMsg").hidden = false; $("camMsg").textContent = "Camera is off";
  if (CAM_MODES.includes(wiz.mode)) $("btnCam").hidden = false;
}
$("btnCam").onclick = () => { camFailed = false; startCamera(); };

/* ---- scan recording: "Record scans" toggle + background upload progress (recorder.js) ---- */
(function recorderUi() {
  const SR = window.ScanRecorder, lb = $("lensBox");
  if (!SR || !lb) return;
  const box = document.createElement("div");
  box.className = "recbox";
  box.innerHTML = '<label class="muted"><input type="checkbox" id="recToggle"> Record scans (raw video for analysis)</label>'
    + '<div id="recStatus" class="muted" hidden></div><button id="recFinish" class="small secondary" type="button" hidden>Finish upload</button>';
  lb.insertAdjacentElement("afterend", box);
  const tg = box.querySelector("#recToggle"), st = box.querySelector("#recStatus"), fb = box.querySelector("#recFinish");
  tg.checked = SR.enabled();
  tg.onchange = () => SR.setEnabled(tg.checked);
  const mb = (n) => Math.round(n / 1048576) + " MB";
  fb.onclick = () => { fb.hidden = true; SR.resume(); };
  SR.onStatus((s) => {
    const left = SR.pending().filter((x) => x.state === "paused").length;
    if (s.state === "recording") { st.hidden = false; st.textContent = "Recording " + mb(s.bytes || 0); }
    else if (s.state === "uploading") { st.hidden = false; st.textContent = `Uploading recording ${mb(s.sent || 0)} / ${mb(s.bytes || 0)}`; }
    else if (s.state === "paused") { st.hidden = false; st.textContent = "Recording upload paused (" + (s.error || "offline") + ")"; }
    else if (s.state === "done") { st.textContent = "Recording uploaded"; setTimeout(() => { if (!SR.pending().length) st.hidden = true; }, 4000); }
    fb.hidden = !left;
  });
  document.addEventListener("visibilitychange", () => { if (!document.hidden && SR.pending().some((x) => x.state === "paused")) fb.hidden = false; });
})();


/* ---- hand-held motion: gyro permission + steadiness indicator ---- */
let gyroP = null;
function gyroBegin() {          // call synchronously inside the tap handler (iOS needs the user gesture)
  gyroP = null; $("gyroNote").hidden = true;
  const G = window.Gyro;
  if (!G || typeof G.start !== "function") return;
  try { gyroP = Promise.resolve(G.start()).then((r) => !(r === false || (r && (r.ok === false || r.error))), () => false); }
  catch (e) { gyroP = Promise.resolve(false); }
  gyroP = gyroP.then((ok) => { if (!ok) $("gyroNote").hidden = false; return ok; });
}
async function gyroLens() {     // once the camera is open: tell Gyro the lens + frame size
  const G = window.Gyro;
  if (!gyroP || !G || typeof G.setLens !== "function") return;
  try {
    if (!(await gyroP)) return;
    const cur = window.MapCam && window.MapCam.current ? window.MapCam.current() : null, v = $("camVideo");
    const w = (cur && cur.width) || v.videoWidth, h = (cur && cur.height) || v.videoHeight;
    G.setLens((cur && cur.kind) || "wide", w, h, (v.videoHeight || h) > (v.videoWidth || w));
  } catch (e) { /* never block the scan */ }
}
const STEADY = { green: ["Steady", "good"], amber: ["A bit shaky", "mid"], red: ["Too shaky", "bad"] };
function steadyUpdate(p) {
  const box = $("steadyBox"), ban = $("replayBanner");
  if (!p || !STEADY[p.steady]) { if (!p || p.replaying_group == null) box.hidden = true; }
  if (p && STEADY[p.steady]) {
    const [label, cls] = STEADY[p.steady];
    box.hidden = false; box.dataset.s = cls;
    $("steadyLabel").textContent = label;
    $("steadyDrift").textContent = p.drift_px != null && isFinite(p.drift_px) ? `${(+p.drift_px).toFixed(1)} px` : "";
    $("steadyGyro").style.display = p.gyro ? "" : "none";
  }
  if (p && "replaying_group" in p) {
    const g = p.replaying_group;
    ban.hidden = g == null; if (g != null) ban.textContent = `Hold steadier — redoing group ${+g + 1}`;
  }
}
function steadyReset() { $("steadyBox").hidden = true; $("replayBanner").hidden = true; }
function scanSummary(r, fin) {
  const i = (fin && fin.info) || r.info || {}, d = r.debug || r.summary || {};
  const rej = (d.rejected != null ? d.rejected : (i.low_conf || 0) + (i.wrong_id || 0));
  const redo = d.replays != null ? d.replays : (i.replays != null ? i.replays : r.replays) || 0;
  if (!rej && !redo) return "";
  const parts = [`Found ${r.found}`];
  if (rej) parts.push(`${rej} rejected as unsure`);
  if (redo) parts.push(`${redo} group${redo === 1 ? "" : "s"} redone`);
  return parts.join(" · ");
}

/* one rule for "is this scan good": 35%+ of all lights (one side of the tree shows about half) */
const GOOD_FRAC = 0.35;
const scanOk = (found, total) => found / Math.max(1, total) >= GOOD_FRAC;
const scanVerdict = (found, total) => scanOk(found, total)
  ? '<span class="good">&#10003; (one side shows about half)</span>' : '<span class="warn">- low, try again</span>';

function setScanUi(busy) {
  scanning = busy;
  $("btnScan").disabled = busy; $("btnStop").disabled = !busy; $("btnCam").disabled = busy;
  $("lensSel").disabled = busy;
  $("step3Next").disabled = busy;
}
function nextView() { return VIEWS.find((v) => !(ST && ST.views[v] && ST.views[v].exists) && v !== wiz.view); }
$("btnScan").onclick = async () => {
  if (wiz.mode === "blink") gyroBegin();
  const v = wiz.view, ex = ST && ST.views && ST.views[v] && ST.views[v].exists;
  if (ex && wiz.mode !== "blink" && !(await askConfirm("Overwrite capture?", `A '${v}' capture already exists. Scan it again?`, "Rescan", false))) return;
  if (ex && wiz.mode === "blink" && !(await askConfirm("Rescan?", `A '${v}' capture already exists. It is only replaced if the new scan finds at least 35% of the lights (one side usually shows about half).`, "Rescan", false))) return;
  $("scanResult").textContent = "";
  if (wiz.mode === "phone") return scanPhone(v);
  if (wiz.mode === "blink") return scanBlink(v);
  run(async () => { await api("api/capture/start", "POST", { view: v }); pollStatus(); });
};
$("btnPreview").onclick = () => run(async () => { await api("api/preview/start", "POST"); pollStatus(); });
$("btnStop").onclick = () => run(async () => {
  if (abortCtl) abortCtl.abort();
  await api("api/stop", "POST"); pollStatus();
});
async function scanPhone(v, ts) {          // ts = {testset_id, role} for a test-set scan (output goes to the test set)
  if (!window.isSecureContext) { toast("The phone camera needs the HTTPS address."); return; }
  if (!camOn) { camFailed = false; await startCamera(); if (!camOn) return; }
  let sid = null;
  const wrap = {
    start: async (vw) => { const r = await api("api/phonemap/start", "POST", ts ? { view: vw, testset_id: ts.testset_id } : { view: vw }); sid = r.session_id; return r; },
    step: (n) => api("api/phonemap/step", "POST", { session_id: sid, n }),
    finish: (p) => api("api/phonemap/finish", "POST", Object.assign({ session_id: sid }, p)),
    cancel: () => sid ? api("api/phonemap/cancel", "POST", { session_id: sid }) : Promise.resolve(),
  };
  abortCtl = new AbortController(); setScanUi(true);
  const ov = $("camOverlay"); ov.getContext("2d").clearRect(0, 0, ov.width, ov.height);
  $("progBar").style.width = "0%"; $("progText").textContent = "Starting...";
  try {
    const r = await window.MapCam.run({ view: v, api: wrap, threshold: (cfg && +cfg.threshold) || 40, overlayCanvas: ov, signal: abortCtl.signal, recordMeta: ts || undefined,
      onProgress: (p) => {
        $("progBar").style.width = (100 * p.step / p.steps).toFixed(1) + "%";
        $("progText").textContent = `Step ${p.step}/${p.steps} - found ${p.found}/${p.total}`;
      } });
    $("progBar").style.width = "100%";
    $("progText").textContent = `Done in ${Math.round(r.ms / 1000)} s`;
    $("scanResult").innerHTML = `Found ${r.found}/${r.total} ${scanVerdict(r.found, r.total)}`;
    await pollStatus();
    if (!ts) { const nx = nextView(); if (nx) { wiz.view = nx; renderViewPick(); saveWiz(); } }
    return r;
  } catch (e) {
    if (e && e.name === "AbortError") { $("progText").textContent = "Stopped"; }
    else { $("progText").textContent = "Scan failed"; if (!ts) toast(friendly(e), "err"); }
    if (ts) throw e;                                  // the test-set card shows the error
  } finally { abortCtl = null; setScanUi(false); renderViewPick(); }
}

const BLINK_PHASES = { sync: "Syncing clock...", pilot: "Finding the lights...", refine: "Finding the lights...", candidates: "Locked on", sampling: "Reading the blink codes...", upload: "Decoding...", done: "Done" };
async function scanBlink(v, keep, ts) {
  if (!window.isSecureContext) { toast("The phone camera needs the HTTPS address."); return; }
  if (!camOn) { camFailed = false; await startCamera(); if (!camOn) return; }
  gyroLens();
  let sess = null, fin = null, rc = null;
  const wrap = {
    start: async (vw) => { const r = await api("api/blinkmap/start", "POST", ts ? { view: vw, testset_id: ts.testset_id } : { view: vw }); sess = r.session_id || r.session || null; return r; },
    time: () => api("api/blinkmap/time"),
    replay: (a) => api("api/blinkmap/replay", "POST", { session: sess, group: a && typeof a === "object" ? a.group : a }),
    finish: async (p) => { fin = await api("api/blinkmap/finish", "POST", Object.assign({}, p, { session: p.session || sess })); return fin; },
    cancel: () => api("api/blinkmap/cancel", "POST"),
  };
  steadyReset();
  abortCtl = new AbortController(); setScanUi(true);
  const ov = $("camOverlay"); ov.getContext("2d").clearRect(0, 0, ov.width, ov.height);
  $("progBar").style.width = "0%"; $("progText").textContent = "Starting...";
  try {
    const SR = window.ScanRecorder, useVideo = !ts && !!(SR && SR.enabled() && window.MediaRecorder);
    if (useVideo) rc = recCapture("blink", v);
    let failed = null;
    const r = await window.BlinkCam.run({ view: v, api: wrap, maxReplays: useVideo ? 0 : undefined, video: $("camVideo"), overlayCanvas: ov, signal: abortCtl.signal, keep: !!keep, recordMeta: ts || undefined,
      onProgress: (p) => {
        steadyUpdate(p);
        if (p.phase === "note") { toast(p.note); return; }
        $("progBar").style.width = (100 * (p.phase === "sync" ? 0 : p.phase === "done" || p.phase === "upload" ? 1 : (p.frac || 0))).toFixed(1) + "%";
        const grp = p.groups > 1 && p.group != null ? ` (group ${p.group + 1}/${p.groups})` : "";
        $("progText").textContent = (BLINK_PHASES[p.phase] || p.phase) + grp + (p.candidates ? ` - ${p.candidates} lights` : "");
      } }).catch((e) => {                                  // the live reading failed: the video may still be good
        if (!useVideo || (e && e.name === "AbortError")) throw e;
        failed = e; return { found: 0, total: 0, ms: 0, saved: false };
      });
    const vid = rc ? await videoResult(rc, r, v) : null;
    if (failed && !vid) throw failed;
    $("progBar").style.width = "100%";
    $("progText").textContent = r.ms ? `Done in ${Math.round(r.ms / 1000)} s` : "Done";
    if (vid) {
      $("scanResult").innerHTML = vid.html;
      if (vid.used) { r.found = vid.found; r.saved = true; const nx = nextView(); if (nx) { wiz.view = nx; renderViewPick(); saveWiz(); } }
      else {
        $("blinkRetry").onclick = () => { $("scanResult").textContent = ""; scanBlink(v); };
        $("blinkKeep").onclick = () => run(async () => {
          const k = await api("api/offline/" + encodeURIComponent(vid.id) + "/apply", "POST", { view: v, force: true });
          $("scanResult").innerHTML = `Kept ${k.found}/${k.total} <span class="warn">- low</span>`;
          await pollStatus(); renderViewPick();
        });
      }
      await pollStatus();
      return r;
    }
    if (r.saved === false) {
      $("scanResult").innerHTML = `<span class="warn">${esc(r.reason || `Only ${r.found}/${r.total} found; kept your previous scan`)}</span>`
        + `<div class="scanactions"><button id="blinkRetry" class="small secondary" type="button">Retry</button>`
        + `<button id="blinkKeep" class="small secondary" type="button">Keep anyway</button></div>`;
      $("blinkRetry").onclick = () => { $("scanResult").textContent = ""; scanBlink(v); };
      $("blinkKeep").onclick = () => run(async () => {
        const k = await api("api/blinkmap/keep", "POST", { view: v });
        $("scanResult").innerHTML = `Kept ${k.found}/${k.total} <span class="warn">- low</span>`;
        await pollStatus(); renderViewPick();
      });
    } else {
      $("scanResult").innerHTML = `Found ${r.found}/${r.total} ${scanVerdict(r.found, r.total)}`;
      if (!ts) { const nx = nextView(); if (nx) { wiz.view = nx; renderViewPick(); saveWiz(); } }
    }
    const sm = scanSummary(r, fin);
    if (sm) $("scanResult").insertAdjacentHTML("beforeend", `<div class="muted" id="scanSummary">${esc(sm)}</div>`);
    if (r.notes && r.notes.length) $("scanResult").insertAdjacentHTML("beforeend", `<div class="muted">${esc(r.notes.filter((n) => !/^Hold steadier/.test(n)).join(" "))}</div>`);
    await pollStatus();
    return r;
  } catch (e) {
    if (e && e.name === "AbortError") { $("progText").textContent = "Stopped"; }
    else { $("progText").textContent = "Scan failed"; if (!ts) toast(friendly(e), "err"); }
    if (ts) throw e;
  } finally { abortCtl = null; steadyReset(); setScanUi(false); renderViewPick(); }
}

/* "A 180/300, B 0/300", with a warning for a strand no light of which was seen */
function strandText(strands) {
  if (!strands || strands.length < 2) return "";
  const none = strands.filter((s) => !s.found && s.lights >= 20);
  return `<div class="muted">${strands.map((s) => `${esc(s.name)} ${s.found}/${s.lights}`).join(" &middot; ")}</div>`
    + (none.length && none.length < strands.length ? `<div class="bad">No light of strand ${none.map((s) => esc(s.name)).join(", ")} was seen blinking. Flash one of its lights in Settings. If nothing lights up, its IP address is probably wrong.</div>` : "");
}
/* The recording of a scan is decoded on the server; it copes with hand-held movement far better than the live check.
   -> {used, id, found, html}, or null when there is no recording to use (the live result stands). */
async function videoResult(rc, live, view) {
  try {
    $("progText").textContent = "Uploading the video - keep this page open...";
    const id = await rc.result(300000);
    if (!id) return null;
    const url = "api/offline/" + encodeURIComponent(id);
    for (let k = 0; ; k++) {
      try { await api(url + "/run", "POST", {}); break; } catch (e) { if (e.status !== 409 || k > 120) throw e; await sleep(2000); }
    }
    let s;
    for (;;) {
      await sleep(1000);
      s = await api(url + "/status");
      if (s.state === "done") break;
      if (s.state !== "running") throw new Error(s.error || "The video could not be decoded");
      $("progBar").style.width = Math.round(100 * (s.progress || 0)) + "%";
      $("progText").textContent = `Reading the video... ${Math.round(100 * (s.progress || 0))}%`;
    }
    if (s.found < live.found) return null;
    const names = strandText(s.stats && s.stats.strands);
    if (scanOk(s.found, s.total)) {
      await api(url + "/apply", "POST", { view });
      return { used: true, id, found: s.found, html: `Found ${s.found}/${s.total} ${scanVerdict(s.found, s.total)}${names}` };
    }
    return { used: false, id, found: s.found, html: `<span class="warn">Only ${s.found}/${s.total} found; your previous scan of this side was kept</span>${names}`
      + '<div class="scanactions"><button id="blinkRetry" class="small secondary" type="button">Retry</button>'
      + '<button id="blinkKeep" class="small secondary" type="button">Keep anyway</button></div>' };
  } catch (e) { toast("Video decoding failed, using the live result: " + friendly(e), "err"); return null; }
  finally { rc.off(); }
}

/* scan coach: what to scan next, from all sides together */
$("btnCoach").onclick = async () => {
  const out = $("coachResult");
  $("btnCoach").disabled = true;
  out.innerHTML = '<span class="spin"></span><span class="muted">Looking at your scans...</span>';
  try {
    const r = await api("api/scan/coach", "POST");
    out.innerHTML = `<p><span class="badge ${r.ready ? "good" : "usable"}">${r.ready ? "ready" : "not yet"}</span>${esc(r.summary)}</p>`
      + r.next.map((n) => `<div class="checkrow"><div class="hd"><b>${esc(n.view)}</b><button class="small secondary" type="button" data-view="${esc(n.view)}">Scan this side</button></div>`
        + `<div>${esc(n.why)}</div>${n.how ? `<div class="muted">${esc(n.how)}</div>` : ""}</div>`).join("")
      + (r.tips.length ? `<ul>${r.tips.map((t) => `<li>${esc(t)}</li>`).join("")}</ul>` : "")
      + (r.note ? `<p class="muted">${esc(r.note)}</p>` : "");
    out.querySelectorAll("button[data-view]").forEach((b) => b.onclick = () => {
      if (scanning) return;
      wiz.view = b.dataset.view; $("scanResult").textContent = ""; renderViewPick(); saveWiz();
      $("viewPick").scrollIntoView({ behavior: "smooth", block: "center" });
    });
  } catch (e) { out.innerHTML = `<span class="bad">${esc(friendly(e))}</span>`; }
  finally { $("btnCoach").disabled = false; }
};

/* capture check (Claude vision) */
const checks = {};
let checkSig = "";
function renderChecks(views) {
  const sig = Object.entries(views).map(([v, s]) => v + (s.exists ? ":" + s.modified : "")).join("|");
  if (sig === checkSig) return;
  checkSig = sig;
  const box = $("checkList"); box.innerHTML = "";
  Object.entries(views).forEach(([v, s]) => {
    if (!s.exists) return;
    if (checks[v] && checks[v].stamp !== s.modified) delete checks[v];
    const row = document.createElement("div");
    row.className = "checkrow"; row.dataset.view = v;
    row.innerHTML = `<div class="hd"><span>${esc(v)}</span><button class="small secondary" type="button">Check</button></div><div class="checkres"></div>`;
    row.querySelector("button").onclick = () => checkView(v, s.modified);
    box.appendChild(row); paintCheck(v);
  });
  if (!box.children.length) box.innerHTML = '<p class="muted">Scan a side first.</p>';
}
function paintCheck(v) {
  const row = document.querySelector(`#checkList .checkrow[data-view="${v}"]`);
  if (!row) return;
  const c = checks[v], out = row.querySelector(".checkres"), btn = row.querySelector("button");
  btn.disabled = !!(c && c.busy);
  if (!c) { out.innerHTML = ""; return; }
  if (c.busy) { out.innerHTML = '<span class="spin"></span><span class="muted">Asking Claude...</span>'; return; }
  if (c.error) { out.innerHTML = `<span class="bad">${esc(c.error)}</span>`; return; }
  const r = c.result, list = (a) => a && a.length ? `<ul>${a.map((i) => `<li>${esc(i)}</li>`).join("")}</ul>` : "";
  out.innerHTML = `<span class="badge ${esc(r.verdict)}">${esc(r.verdict)}</span>${esc(r.summary || "")}`
    + (r.issues && r.issues.length ? `<div class="muted">Issues</div>${list(r.issues)}` : "") + (r.tips && r.tips.length ? `<div class="muted">Tips</div>${list(r.tips)}` : "");
}
async function checkView(v, stamp) {
  checks[v] = { stamp, busy: true }; paintCheck(v);
  try { checks[v] = { stamp, result: await api("api/capture/check", "POST", { view: v }) }; }
  catch (e) { checks[v] = { stamp, error: friendly(e) }; }
  paintCheck(v);
}

/* step 4: solve + fix heights */
const solveBody = () => Object.assign({ threshold: +$("solveThr").value || (cfg && +cfg.threshold) || 40, mirror: $("solveMirror").checked },
  wiz.mode === "blink" ? { solver: "views" } : {});
const fmtEta = (s) => { if (s == null) return "--"; const m = Math.floor(s / 60); return m ? `${m}m ${s % 60}s` : `${s}s`; };
$("btnSolve").onclick = () => run(async () => {
  $("btnSolve").disabled = true;
  try {
    const r = await api("api/solve", "POST", solveBody());
    paintBuild(r);
    if (window.Wave3) window.Wave3.fixCheck();
    toast("3D tree built. Next: clean up with Claude, or finish.", "ok");
    $("aiCleanCard").scrollIntoView({ behavior: "smooth", block: "center" });
    pollState(); pollStatus();
  } finally { $("btnSolve").disabled = false; }
});
function paintBuild(r) {
    $("solveStats").innerHTML = `<table><tr><th>Node</th><th>LEDs</th><th>&ge;1 view</th><th>&ge;2 views</th><th>interp.</th><th>never</th></tr>`
      + r.nodes.map((s) => `<tr><td>${esc(s.node)}</td><td>${s.leds}</td><td>${s.seen_1plus}</td><td>${s.seen_2plus}</td><td>${s.interpolated}</td><td>${s.never_seen}</td></tr>`).join("")
      + `</table><p class="muted">${r.count} LEDs from views: ${esc(r.views_used.join(", "))}.${r.angles ? ` Measured where you stood, in degrees around the tree: ${Object.entries(r.angles).map(([v, a]) => `${esc(v)} ${a}`).join(", ")}.` : ""}${r.left_out ? ` AI cleanup left out ${r.left_out} spots.` : ""}</p>`;
    solved = true; $("refCard").hidden = false; $("step4Next").disabled = false;
}
/* AI cleanup: Claude outlines the tree in the scan photos; the server drops what is outside unless the map gets worse */
$("btnAiClean").onclick = async () => {
  const out = $("aiCleanResult"), pct = (e) => (100 * e).toFixed(1) + "%";
  $("btnAiClean").disabled = true;
  out.innerHTML = '<span class="spin"></span><span class="muted">Claude is looking at your photos. This can take a minute or two...</span>';
  try {
    const r = await api("api/map/ai_cleanup", "POST", solveBody());
    const sides = Object.entries(r.views).filter(([, d]) => d.removed.length);
    const score = r.error_after != null ? ` Typical miss: ${pct(r.error_before)} of the tree height before, ${pct(r.error_after)} after.` : "";
    const head = r.used ? `Left out ${r.removed} spots that are not on the tree and built it again.${score}`
      : !r.removed ? "Nothing to clean up: every light found is on the tree."
        : `Found ${r.removed} spots outside the tree, but leaving them out made the map less accurate, so nothing was changed.${score}`;
    out.innerHTML = `<p>${esc(head)}</p>`
      + (r.ignored.length ? `<p class="warn">Not used for ${esc(r.ignored.join(", "))}: the outline did not fit.</p>` : "")
      + sides.map(([v, d]) => `<div class="checkrow"><div class="hd"><b>${esc(v)}</b><span>${d.removed.length} left out</span></div>`
        + `<img src="api/map/ai_cleanup/${encodeURIComponent(v)}.jpg?t=${Date.now()}" alt="Spots left out on the ${esc(v)} side" style="width:100%;border-radius:8px">`
        + (d.nearby.length ? `<div class="muted">Nearby: ${esc(d.nearby.join(", "))}</div>` : "") + "</div>").join("")
      + (r.used ? '<button id="btnAiUndo" class="small secondary" type="button">Undo</button>' : "");
    if (r.build) { paintBuild(r.build); if (window.Wave3) window.Wave3.fixCheck(); pollState(); pollStatus(); }
    if (r.used) $("btnAiUndo").onclick = () => run(async () => {
      const u = await api("api/map/ai_cleanup/undo", "POST", solveBody());
      out.textContent = "Undone. The tree was built from all spots again.";
      paintBuild(u.build); if (window.Wave3) window.Wave3.fixCheck(); pollState(); pollStatus();
    });
  } catch (e) { out.innerHTML = `<span class="bad">${esc(friendly(e))}</span>`; }
  finally { $("btnAiClean").disabled = false; }
};
$("btnRefine").onclick = async () => {
  if (!(await askConfirm("Fix bulb heights?", "Lights every bulb once with the camera where it is now. Takes a few minutes.", "Start", false))) return;
  run(async () => { await api("api/refine/start", "POST"); pollStatus(); });
};
$("btnRefStop").onclick = () => run(async () => { await api("api/stop", "POST"); pollStatus(); });
function renderRefine() {
  if (!ST) return;
  const refining = ST.mode === "refining", pr = ST.progress || {};
  $("refCard").hidden = !(solved || isMapped() || refining);
  $("step4Next").disabled = !(solved || isMapped());
  $("refWrap").hidden = !refining; $("btnRefStop").hidden = !refining;
  $("btnRefine").disabled = ST.mode === "capturing" || refining;
  if (refining) {
    $("refBar").style.width = (pr.total ? 100 * pr.done / pr.total : 0).toFixed(1) + "%";
    $("refText").textContent = `Fixing: ${pr.done}/${pr.total} LEDs, ETA ${fmtEta(pr.eta_s)}`;
  } else {
    const r = ST.refine;
    $("refText").textContent = r ? `Fixed ${r.corrected} bulbs (fit ±${(+r.fit_mad).toFixed(3)})` : "";
  }
}
async function mountDone() {
  mountTree($("doneTree"));
  try { const c = await api("api/coords"); $("doneText").textContent = `${(c.points || c).length} lights mapped. Open Play to see it glow.`; }
  catch (e) { $("doneText").textContent = "No 3D map yet."; }
}

/* status rendering for the wizard (DroidCam capture, server-side modes) */
let lastErr = "";
function renderStatusParts() {
  if (!ST) return;
  renderViewPick(); renderChecks(ST.views || {}); renderRefine();
  const capturing = ST.mode === "capturing" || ST.mode === "refining", pr = ST.progress || {};
  if (!scanning && wiz.step === 3 && wiz.mode === "droidcam") {
    const show = capturing || (pr.total > 0 && ST.mode === "idle");
    $("progBar").style.width = show && pr.total ? (100 * pr.done / pr.total).toFixed(1) + "%" : "0%";
    $("progText").textContent = capturing ? `${pr.view || ""}: ${pr.done}/${pr.total} LEDs, ${pr.detected} detected, ETA ${fmtEta(pr.eta_s)}`
      : show ? `${pr.view || ""}: finished, ${pr.detected}/${pr.total} detected` : "Ready";
    $("btnScan").disabled = capturing; $("btnPreview").disabled = capturing; $("btnStop").disabled = !(capturing || ST.mode === "preview");
    if (!capturing && show) $("scanResult").textContent = `Found ${pr.detected}/${pr.total}`;
  }
  if (ST.last_error && ST.last_error !== lastErr) { lastErr = ST.last_error; toast(ST.last_error, "err"); api("api/clear_error", "POST").catch(() => {}); }
  document.querySelectorAll("#effectGrid button").forEach((b) => b.classList.toggle("on", b.dataset.name === ST.effect));
}

/* ======================================================================
   SETTINGS
   ====================================================================== */
function nodeRow(n) {
  const d = document.createElement("div");
  d.className = "node";
  d.innerHTML = `<label>Name<input class="n-name" value="${esc(n.name)}"></label>
    <label>IP<input class="n-ip" value="${esc(n.ip)}" inputmode="decimal" autocapitalize="off"></label>
    <label>LEDs<input class="n-count" type="number" min="1" value="${esc(n.count)}" inputmode="numeric"></label>
    <label>First LED<input class="n-start" type="number" min="0" value="${esc(n.start || 0)}" inputmode="numeric"></label>
    <button class="rm danger small" type="button">Remove</button>`;
  d.querySelector(".rm").onclick = () => d.remove();
  return d;
}
/* First free strand name: A..Z, then S27, S28, ... */
function freeName() {
  const used = new Set([...document.querySelectorAll("#nodeList .n-name")].map((x) => x.value.trim()));
  for (let k = 0; ; k++) { const n = k < 26 ? String.fromCharCode(65 + k) : `S${k + 1}`; if (!used.has(n)) return n; }
}
/* One node row per LED output of controller `ip`. Rows already there keep their name (and so their map). */
function addStrands(ip, count, outputs) {
  const val = (x, c) => x.querySelector(c).value.trim();
  const rows = () => [...document.querySelectorAll("#nodeList .node")];
  const outs = outputs && outputs.length ? outputs : [{ start: 0, count: count || 300 }];
  let changed = 0;
  outs.forEach((o) => {
    const mine = rows().find((x) => val(x, ".n-ip") === ip && (parseInt(val(x, ".n-start"), 10) || 0) === o.start);
    const row = mine || rows().find((x) => !val(x, ".n-ip") || ["192.168.1.50", "192.168.1.51"].includes(val(x, ".n-ip")));
    if (row) {
      if (mine && +val(row, ".n-count") === o.count) return;
      row.querySelector(".n-ip").value = ip; row.querySelector(".n-count").value = o.count; row.querySelector(".n-start").value = o.start;
    } else {
      $("nodeList").appendChild(nodeRow({ name: freeName(), ip, count: o.count, start: o.start }));
    }
    changed++;
  });
  toast(changed ? `${ip}: ${outs.length} strand${outs.length > 1 ? "s" : ""} set up - press Save settings` : `${ip} is already set up`, "ok");
}
async function loadConfig() {
  let c;
  try { c = await api("api/config"); } catch (e) { toast(friendly(e), "err"); return; }
  cfg = c;
  $("nodeList").replaceChildren(...c.nodes.map(nodeRow));
  $("cfgCam").value = c.camera_index; $("wizCam").value = c.camera_index;
  $("cfgSettle").value = c.settle_ms; $("cfgThr").value = c.threshold; $("cfgPort").value = c.udp_port;
  $("cfgRot").value = String(c.rotate || 0); $("cfgMode").value = c.scan_mode || "parallel";
  const loc = c.location || {};
  $("locLat").value = loc.lat != null ? loc.lat : 41.6611; $("locLon").value = loc.lon != null ? loc.lon : -91.5302; $("locTz").value = loc.tz || "America/Chicago";
  $("mqttOn").checked = !c.mqtt || c.mqtt.enabled !== false;
  $("llmModel").value = c.llm_model || "";
  if (!$("solveThr").value) $("solveThr").value = c.threshold;
  fillFlashNodes(c.nodes); fillDefaultSelect();
  loadKeyStatus(); loadEffects();
}
function fillDefaultSelect() {
  const sel = $("defPreset");
  if (!sel) return;
  const cur = (cfg && cfg.default_preset) || sel.value || "classic-warm-white";
  sel.innerHTML = lib.presets.map((p) => `<option value="${esc(p.id)}">${esc((p.icon || "") + " " + p.name)}</option>`).join("");
  sel.value = cur;
}
function readForm() {
  const nodes = [...document.querySelectorAll("#nodeList .node")].map((d) => ({
    name: d.querySelector(".n-name").value.trim(), ip: d.querySelector(".n-ip").value.trim(), count: parseInt(d.querySelector(".n-count").value, 10), start: parseInt(d.querySelector(".n-start").value, 10) || 0 }));
  const o = { nodes, camera_index: (/^\s*\d+\s*$/.test($("cfgCam").value) ? +$("cfgCam").value : $("cfgCam").value.trim()),
    settle_ms: +$("cfgSettle").value, threshold: +$("cfgThr").value, udp_port: +$("cfgPort").value, rotate: $("cfgRot").value,
    scan_mode: $("cfgMode").value, mqtt: { enabled: $("mqttOn").checked } };
  const lat = parseFloat($("locLat").value), lon = parseFloat($("locLon").value);
  if (isFinite(lat) && isFinite(lon) && $("locTz").value.trim()) o.location = { lat, lon, tz: $("locTz").value.trim() };
  if ($("defPreset").value) o.default_preset = $("defPreset").value;
  return o;
}
const saveCfg = () => run(async () => {
  cfg = await api("api/config", "POST", readForm());
  fillFlashNodes(cfg.nodes); toast("Settings saved", "ok");
});
$("saveCfg").onclick = saveCfg; $("saveCfg2").onclick = saveCfg;
$("addNode").onclick = () => $("nodeList").appendChild(nodeRow({ name: freeName(), ip: "", count: 300 }));
$("scanWled").onclick = () => run(async () => {
  $("scanResults").innerHTML = '<p class="muted"><span class="spin"></span>Scanning your network (about 5 s)...</p>';
  const r = await api("api/scan", "POST");
  if (!r.devices.length) { $("scanResults").innerHTML = '<p class="bad">No WLED devices found. Are the strings on this Wi-Fi?</p>'; return; }
  $("scanResults").innerHTML = "";
  r.devices.forEach((d) => {
    const div = document.createElement("div");
    div.className = "res";
    div.innerHTML = `<b>${esc(d.name || "WLED")}</b> ${esc(d.ip)} &middot; ${d.count ?? "?"} LEDs${d.outputs && d.outputs.length > 1 ? `, ${d.outputs.length} outputs` : ""} <button class="small secondary" type="button">Add</button>`;
    div.querySelector("button").onclick = () => addStrands(d.ip, d.count, d.outputs && d.outputs.slice(0, 1));   // spare outputs: see testNodes
    $("scanResults").appendChild(div);
  });
});
$("testNodes").onclick = () => run(async () => {
  $("nodeResults").innerHTML = '<p class="muted">Testing...</p>';
  await testNodes(readForm().nodes, $("nodeResults"));
});
function fillFlashNodes(nodes) {
  const sel = $("flashNode"), cur = sel.value;
  sel.innerHTML = nodes.map((n) => `<option>${esc(n.name)}</option>`).join("");
  if (cur) sel.value = cur;
}
$("btnFlash").onclick = () => run(async () => {
  await api("api/flash", "POST", { node: $("flashNode").value, index: parseInt($("flashIdx").value, 10) });
  toast("Flashing for 3 s", "ok");
});

/* backup / restore */
$("btnBackup").onclick = () => run(async () => {
  const r = await fetch("api/backup");
  if (!r.ok) throw new ApiError(`Backup failed (HTTP ${r.status})`, r.status);
  const blob = new Blob([await r.text()], { type: "application/json" });
  const d = new Date(), pad = (n) => String(n).padStart(2, "0");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `treemap-backup-${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}.json`;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  toast("Backup downloaded", "ok");
});
$("btnRestore").onclick = () => $("restoreFile").click();
$("restoreFile").onchange = (ev) => run(async () => {
  const f = ev.target.files[0];
  ev.target.value = "";
  if (!f) return;
  let doc;
  try { doc = JSON.parse(await f.text()); } catch (e) { toast("That file is not a valid backup.", "err"); return; }
  if (!confirm(`Restore from "${f.name}"? This replaces your presets, schedules, settings and tree map.`)) return;
  const r = await api("api/restore", "POST", doc);
  toast(`Restored ${r.restored.length} files`, "ok");
  await sleep(600);
  location.reload();
});

/* raw effects, gamma, color */
let effectsLoaded = false;
async function loadEffects() {
  let r;
  try { r = await api("api/effects"); } catch (e) { return; }
  if (!effectsLoaded) {
    effectsLoaded = true;
    $("effectGrid").replaceChildren(...r.effects.map((e) => {
      const b = document.createElement("button");
      b.type = "button"; b.dataset.name = e.name;
      b.innerHTML = `${esc(e.name)}<small>${esc(e.description)}</small>`;
      b.onclick = () => run(async () => { await api("api/effects/start", "POST", { name: e.name }); pollState(); });
      return b;
    }));
  }
  const p = r.params || {};
  if (p.gamma != null) { $("s-gamma").value = p.gamma; $("o-gamma").textContent = (+p.gamma).toFixed(2); }
  if (p.color) $("p-color").value = "#" + p.color.map((v) => v.toString(16).padStart(2, "0")).join("");
}
const sendAdv = debounce(() => run(() => api("api/effects/params", "POST", { gamma: +$("s-gamma").value, color: $("p-color").value })), 120);
$("s-gamma").oninput = () => { $("o-gamma").textContent = (+$("s-gamma").value).toFixed(2); sendAdv(); };
$("p-color").oninput = sendAdv;
$("btnEffStop").onclick = () => run(async () => { await api("api/stop", "POST"); pollState(); });

/* Claude key */
async function loadKeyStatus() {
  try {
    const k = await api("api/llm/key");
    $("llmStatus").textContent = k.set ? `Key set (${k.hint})${k.source === "env" ? " from ANTHROPIC_API_KEY" : ""}.` : "No key set.";
    $("llmStatus").className = k.set ? "good" : "muted";
  } catch (e) { $("llmStatus").textContent = friendly(e); }
}
$("llmSave").onclick = () => run(async () => {
  const key = $("llmKey").value.trim();
  await api("api/config", "POST", { llm_model: $("llmModel").value.trim() });
  if (key) { await api("api/llm/key", "POST", { key }); $("llmKey").value = ""; }
  await loadKeyStatus(); toast("Saved", "ok");
});
$("llmRemove").onclick = () => run(async () => { await api("api/llm/key", "DELETE"); $("llmKey").value = ""; await loadKeyStatus(); });

/* ======================================================================
   TEST SETS + RECORDINGS (recorder.js, testset.js, api/recordings, api/offline)
   ====================================================================== */
/* Wait for the recording of the scan that just ran to finish uploading; resolves its server rec_id (or null). */
function recCapture(mode, view) {
  const SR = window.ScanRecorder;
  let started = false, fin = null, wake = null;
  const on = (st) => {
    if (!st || st.mode !== mode || (st.view != null && st.view !== view)) return;
    if (st.state === "recording" || st.state === "uploading") started = true;
    if (st.state === "done") { fin = { id: st.rec_id }; if (wake) wake(); }
    else if (st.state === "paused" || st.state === "error") { fin = { id: null, error: st.error }; if (wake) wake(); }
  };
  if (SR) SR.onStatus(on);
  return { result: async (maxMs = 600000) => {
    const t0 = Date.now();
    if (!started) await sleep(1500);                    // MediaRecorder needs a moment to flush after the scan
    while (started && !fin && Date.now() - t0 < maxMs) await new Promise((r) => { wake = r; setTimeout(r, 1000); });
    wake = null;
    if (fin && fin.error) toast("Recording upload failed: " + fin.error, "err");
    return fin && fin.id ? fin.id : null;
  }, off: () => { started = false; fin = { id: null }; } };
}
/* A normal Map scan (camera, overlay, progress) driven from the Settings test-set card. */
async function testsetScan(kind, o) {
  const SR = window.ScanRecorder;
  if (!window.isSecureContext) throw new ApiError("The phone camera needs the HTTPS address.", 0);
  if (scanning || walking) throw new ApiError("A scan is already running.", 409);
  const wasRec = SR ? SR.enabled() : false, prev = { step: wiz.step, mode: wiz.mode, view: wiz.view };
  const ts = { testset_id: o.testset_id, role: o.role };
  if (SR) SR.setEnabled(true);                          // a test set is worthless without its video
  if (kind === "blink") gyroBegin();                    // must run inside the tap
  wiz.step = 3; wiz.mode = kind === "blink" ? "blink" : "phone"; wiz.view = o.view;
  selectTab("map");
  const cap = recCapture(kind === "blink" ? "blink" : "classic", o.view);
  try {
    for (let i = 0; i < 150 && !camOn; i++) { await sleep(100); if (camFailed) break; }
    if (!camOn) throw new ApiError("The camera did not start.", 0);
    for (let n = 3; n > 0; n--) { $("progText").textContent = `Hands off the phone... starting in ${n}`; await sleep(1000); }
    const r = kind === "blink" ? await scanBlink(o.view, false, ts) : await scanPhone(o.view, ts);
    return Object.assign({}, r, { rec_id: await cap.result() });
  } finally {
    cap.off();
    if (SR) SR.setEnabled(wasRec);
    Object.assign(wiz, prev); saveWiz();
    selectTab("settings");
  }
}
const startBlinkScan = (o) => testsetScan("blink", o);
const startClassicScan = (o) => testsetScan("classic", o);

/* Recordings card */
const recUi = { list: [], open: null, offline: null /* null = unknown, true/false once probed */, job: {}, err: "" };
const fmtMB = (b) => b >= 1e8 ? (b / 1e9).toFixed(2) + " GB" : (b / 1048576).toFixed(1) + " MB";
function recWhen(r) {
  const m = /^(\d{4})(\d\d)(\d\d)-(\d\d)(\d\d)(\d\d)/.exec(r.rec_id || "");
  const d = r.created ? new Date(r.created) : m ? new Date(+m[1], +m[2] - 1, +m[3], +m[4], +m[5], +m[6]) : null;
  return d && !isNaN(d) ? d.toLocaleString([], { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }) : r.rec_id;
}
const recCount = (n) => n == null ? "-" : String(n);
async function probeOffline(id) {
  if (recUi.offline !== null || !id) return;
  try { await api("api/offline/" + encodeURIComponent(id) + "/status"); recUi.offline = true; }
  catch (e) { recUi.offline = !(e.status === 404 && /^not found$/i.test(e.message || "")); }   // generic 404 = module not installed
}
async function loadRecordings() {
  const box = $("recCard"); if (!box) return;
  try { recUi.list = asList(await api("api/recordings"), "recordings"); recUi.err = ""; }
  catch (e) { recUi.list = []; recUi.err = friendly(e); }
  await probeOffline(recUi.list[0] && recUi.list[0].rec_id);
  drawRecordings();
}
function recOfflineHtml(r) {
  const j = recUi.job[r.rec_id] || {};
  let h = "";
  if (j.busy) {
    const pct = j.pct != null ? Math.round(j.pct) : null;
    h += `<div class="muted">Reprocessing${pct != null ? " " + pct + "%" : "..."}${j.msg ? " - " + esc(j.msg) : ""}</div><div class="bar"><div class="recFill" style="width:${pct != null ? pct : 5}%"></div></div>`;
  } else if (j.error) h += `<div class="bad">${esc(j.error)}</div>`;
  if (j.overlay || r.offline_found != null) {
    h += `<div class="recCmp">Live found <b>${recCount(r.live_found)}</b> &middot; offline found <b>${recCount(j.found != null ? j.found : r.offline_found)}</b></div>`;
    if (j.overlay) h += `<img class="recOverlay" alt="Offline decode overlay" src="api/offline/${encodeURIComponent(r.rec_id)}/overlay.png?t=${j.overlay}">`;
  }
  if (recUi.offline) {
    h += `<div class="row"><button type="button" class="small secondary grow" data-act="run"${j.busy ? " disabled" : ""}>Reprocess from video</button>`
      + (r.offline_found != null || j.overlay ? `<button type="button" class="small secondary grow" data-act="apply"${j.busy ? " disabled" : ""}>Use this result</button>` : "") + "</div>";
  }
  return h;
}
function drawRecordings() {
  const box = $("recCard"); if (!box) return;
  const items = recUi.list.map((r) => {
    const open = recUi.open === r.rec_id;
    const badges = (r.testset_id ? '<span class="badge usable">test set</span>' : r.pinned ? '<span class="badge good">pinned</span>' : "")
      + (r.done === false ? '<span class="badge redo">partial</span>' : "");
    return `<div class="recItem${open ? " open" : ""}" data-id="${esc(r.rec_id)}">`
      + `<div class="recHd"><b>${esc(recWhen(r))}</b> <span>${esc(r.view || "?")} &middot; ${esc(r.mode || "?")}</span>${badges}</div>`
      + `<div class="muted">${fmtMB(r.bytes || 0)} &middot; live found ${recCount(r.live_found)} &middot; offline found ${recCount(r.offline_found)}</div>`
      + `<div class="row recBtns"><button type="button" class="small secondary grow" data-act="play">${open ? "Close" : "Play"}</button>`
      + `<button type="button" class="small secondary grow" data-act="pin"${r.testset_id ? " disabled" : ""}>${r.pinned && !r.testset_id ? "Unpin" : "Pin"}</button>`
      + `<button type="button" class="small danger grow" data-act="del">Delete</button></div>`
      + (open ? `<video class="recVideo" controls playsinline preload="metadata" src="api/recordings/${encodeURIComponent(r.rec_id)}/video"></video>${recOfflineHtml(r)}` : "")
      + "</div>";
  }).join("");
  box.innerHTML = `<h3>Recordings</h3><p class="muted">Raw video of recent scans (the newest 20 unpinned are kept; pinned and test-set ones stay). Not part of the backup.</p>`
    + (recUi.err ? `<p class="bad">${esc(recUi.err)}</p>` : "")
    + (items || (recUi.err ? "" : '<p class="muted">No recordings yet. Scans are recorded while "Record scans" is on (Map tab, step 3).</p>'))
    + `<button type="button" class="small secondary full" id="recReload">Refresh</button>`;
  $("recReload").onclick = loadRecordings;
  box.querySelectorAll(".recItem button[data-act]").forEach((b) => b.onclick = () => recAction(b.closest(".recItem").dataset.id, b.dataset.act));
}
async function recAction(id, act) {
  const r = recUi.list.find((x) => x.rec_id === id); if (!r) return;
  if (act === "play") { recUi.open = recUi.open === id ? null : id; return drawRecordings(); }
  if (act === "pin") { await run(() => api("api/recordings/" + encodeURIComponent(id) + "/pin", "POST", { pinned: !r.pinned })); return loadRecordings(); }
  if (act === "del") {
    if (!(await askConfirm("Delete recording?", "The video and its decode results are removed from the server.", "Delete"))) return;
    await run(() => api("api/recordings/" + encodeURIComponent(id), "DELETE"));
    if (recUi.open === id) recUi.open = null;
    return loadRecordings();
  }
  if (act === "run") return recReprocess(id);
  if (act === "apply") {
    if (!(await askConfirm("Use the offline result?", `Replaces the saved '${r.view || "this"}' side map with the result decoded from this video (live found ${recCount(r.live_found)}, offline found ${recCount(r.offline_found)}).`, "Use result", false))) return;
    const out = await run(() => api("api/offline/" + encodeURIComponent(id) + "/apply", "POST", {}));
    if (out !== undefined) { toast("Offline result applied", "ok"); pollStatus(); }
  }
}
const recDone = (s) => /^(done|finished|complete|completed|ok|success)$/i.test(s.state || s.status || "") || s.done === true;
const recFailed = (s) => /^(error|failed|fail)$/i.test(s.state || s.status || "") || !!s.error;
async function recReprocess(id) {
  const j = recUi.job[id] = { busy: true, pct: null };
  drawRecordings();
  try {
    try { await api("api/offline/" + encodeURIComponent(id) + "/run", "POST", {}); }
    catch (e) {
      if (e.status === 404 && /^not found$/i.test(e.message || "")) { recUi.offline = false; j.busy = false; return drawRecordings(); }
      if (e.status !== 409) throw e;                     // 409 = already running: just follow it
    }
    for (let i = 0; i < 1500; i++) {
      await sleep(1000);
      const s = await api("api/offline/" + encodeURIComponent(id) + "/status");
      let p = s.progress != null ? s.progress : s.pct != null ? s.pct : s.frac;
      if (p != null) { p = +p; j.pct = Math.max(0, Math.min(100, p <= 1 ? p * 100 : p)); }
      j.msg = s.message || s.phase || ""; j.found = s.found != null ? s.found : j.found;
      if (recFailed(s)) throw new Error(s.error || s.message || "Offline decode failed");
      if (recDone(s)) break;
      if (recUi.open === id) drawRecordings();
    }
    j.busy = false; j.overlay = Date.now();
    await loadRecordings();
  } catch (e) { j.busy = false; j.error = friendly(e); drawRecordings(); }
}
$("advanced").addEventListener("toggle", () => { if ($("advanced").open) loadRecordings(); });
if (window.TestSet && $("tsCard")) window.TestSet.mount($("tsCard"), { api, toast, startBlinkScan, startClassicScan });

/* ======================================================================
   POLLING
   ====================================================================== */
let offlineStrikes = 0;
async function pollState() {
  try { S = await api("api/state"); offlineStrikes = 0; $("offline").hidden = true; renderPlay(); }
  catch (e) { if (++offlineStrikes >= 2) $("offline").hidden = false; }
}
async function pollStatus() {
  try { ST = await api("api/status"); renderStatusParts(); syncResources(); if (currentTab === "map" && !wizInit) renderWizard(); }
  catch (e) { /* offline banner is driven by pollState */ }
}
setInterval(() => { if (!document.hidden) pollState(); }, 2000);
setInterval(() => { if (!document.hidden && currentTab !== "play") pollStatus(); }, 1000);
setInterval(() => { if (!document.hidden && currentTab === "play") pollStatus(); }, 4000);
document.addEventListener("visibilitychange", () => {
  if (window.Tree3D) window.Tree3D.setPaused(document.hidden);
  if (document.hidden) { if (camOn && !scanning) stopCamera(); } else { pollState(); pollStatus(); syncResources(); }
});

(async function init() {
  await Promise.all([pollState(), pollStatus(), loadLib()]);
  renderPlay();
  mountTree($("tree3d"));
  loadConfig();
})();
