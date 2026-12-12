/* TestSet: "Create test set" card - record a labeled blink + classic scan pair from one fixed phone position.
 * Attaches window.TestSet. Vanilla JS, relative URLs only (everything goes through deps.api).
 *
 *   TestSet.mount(containerEl, deps)  -> {refresh(), destroy()}
 *   deps = {
 *     api(path, method, body)               -> Promise<json>   app.js's api()  (throws ApiError with .message)
 *     startBlinkScan({view, testset_id, role:'blink',   record:true}) -> Promise<{rec_id?, found?, total?}>
 *     startClassicScan({view, testset_id, role:'classic', record:true}) -> Promise<{rec_id?, found?, total?}>
 *     toast?(msg, kind)                      optional
 *   }
 * The two start* functions run a normal scan with the recorder on and {testset_id, role} copied into the recording's
 * meta.json; the classic one must also send {testset_id} with api/phonemap/start (output goes into the test set folder,
 * one LED at a time).  They resolve when the scan is finished and saved.  If they return the recording id the card
 * attaches it itself; otherwise the server finds it through the meta stamp (GET api/testsets/<id>).
 *
 * Flow: pick the side -> Create -> prop the phone -> Blink scan -> Classic scan -> Finalize -> scores.
 */
(function (root) {
  'use strict';

  var VIEWS = ['front', 'right', 'back', 'left'];
  function esc(s) { return String(s == null ? '' : s).replace(/[&<>"']/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]; }); }
  function pct(v) { return v == null ? '-' : (100 * v).toFixed(1) + '%'; }
  function when(t) { try { return new Date(t * 1000).toLocaleString(); } catch (_) { return ''; } }

  function mount(el, deps) {
    var S = { view: 'front', notes: '', ts: null, busy: null, err: '', list: [], scores: null, destroyed: false };
    var api = deps.api;
    function toast(m, k) { if (deps.toast) deps.toast(m, k); }
    function errText(e) { return (e && e.message) || String(e); }

    async function refresh() {
      try { S.list = ((await api('api/testsets')) || {}).testsets || []; } catch (e) { S.err = errText(e); }
      if (S.ts) { try { S.ts = await api('api/testsets/' + encodeURIComponent(S.ts.id)); } catch (e) { S.ts = null; } }
      draw();
    }

    async function guarded(label, fn) {
      if (S.busy) return;
      S.busy = label; S.err = ''; draw();
      try { await fn(); }
      catch (e) { S.err = errText(e); toast(S.err, 'err'); }
      S.busy = null;
      await refresh();
    }

    function create() {
      return guarded('Creating...', async function () {
        var r = await api('api/testsets', 'POST', { view: S.view, notes: S.notes });
        S.ts = await api('api/testsets/' + encodeURIComponent(r.testset_id));
      });
    }

    function runScan(role) {
      var start = role === 'blink' ? deps.startBlinkScan : deps.startClassicScan;
      return guarded(role === 'blink' ? 'Blink scan running...' : 'Classic scan running...', async function () {
        var res = await start({ view: S.ts.view, testset_id: S.ts.id, role: role, record: true });
        var rid = res && (res.rec_id || res.recording_id);
        if (rid) await api('api/testsets/' + encodeURIComponent(S.ts.id) + '/attach', 'POST', { rec_id: rid, role: role });
        toast((role === 'blink' ? 'Blink' : 'Classic') + ' scan recorded', 'ok');
      });
    }

    function finalize() {
      return guarded('Scoring...', async function () {
        var r = await api('api/testsets/' + encodeURIComponent(S.ts.id) + '/finalize', 'POST');
        S.scores = r.summary || null;
        toast('Test set saved', 'ok');
      });
    }

    function del(id) {
      if (!root.confirm || !root.confirm('Delete this test set? Its recordings are kept (and unpinned).')) return;
      return guarded('Deleting...', async function () {
        await api('api/testsets/' + encodeURIComponent(id), 'DELETE');
        if (S.ts && S.ts.id === id) { S.ts = null; S.scores = null; }
      });
    }

    function open(id) {
      return guarded('Loading...', async function () {
        S.ts = await api('api/testsets/' + encodeURIComponent(id));
        S.scores = S.ts.status === 'final' ? S.ts.summary : null;
      });
    }

    function scoreHtml(sm) {
      if (!sm) return '';
      var live = (sm.scores || {}).live, al = sm.alignment || {}, h = '';
      h += '<div class="muted">Ground truth: ' + esc(sm.n_gt) + ' LEDs located by the classic scan (' + esc(sm.frame_w) + 'x' + esc(sm.frame_h) + ').</div>';
      if (live) {
        h += '<table class="tsScore"><tr><th>Live blink result</th><th>' + esc(live.correct) + ' / ' + esc(live.n_gt) + '</th></tr>' +
          '<tr><td>Recall</td><td>' + pct(live.recall) + '</td></tr>' +
          '<tr><td>Wrong IDs</td><td><b' + (live.wrong ? ' style="color:#e55"' : '') + '>' + esc(live.wrong) + '</b></td></tr>' +
          '<tr><td>Position RMS</td><td>' + (live.rms_px == null ? '-' : esc(live.rms_px) + ' px') + '</td></tr></table>';
        var g = live.per_group || {}, ks = Object.keys(g);
        if (ks.length > 1) h += '<div class="muted">By group: ' + ks.map(function (k) { return 'g' + (+k + 1) + ' ' + pct(g[k].recall) + (g[k].wrong ? ' (' + g[k].wrong + ' wrong)' : ''); }).join(' &middot; ') + '</div>';
      } else h += '<div class="muted">No live result was stored with the blink recording, so there is nothing to score yet. Run tools/eval_recordings.py for the offline and replay decoders.</div>';
      h += '<div class="muted">Camera shift between the scans: ' + (al.method && al.method !== 'none' ? esc(al.dx) + ', ' + esc(al.dy) + ' px (' + esc(String(al.method).replace('_', ' ')) + ')' : 'not measured') + '</div>';
      (al.warn || []).forEach(function (w) { h += '<div class="muted" style="color:#e9a23b">' + esc(w) + '</div>'; });
      return h;
    }

    function stepHtml() {
      var t = S.ts, rec = t.recordings || {}, h = '';
      var b = !!rec.blink, c = !!rec.classic, fin = t.status === 'final', busy = !!S.busy;
      var btn = function (id, label, on, cls) { return '<button id="' + id + '" type="button" class="' + (cls || '') + '"' + (on && !busy ? '' : ' disabled') + '>' + esc(label) + '</button>'; };
      h += '<div class="muted">Test set <b>' + esc(t.view) + '</b> side' + (t.notes ? ' - ' + esc(t.notes) : '') + '</div>';
      h += '<ol class="tsSteps">' +
        '<li' + (fin ? ' class="done"' : '') + '><b>Prop the phone</b> in a fixed spot facing the ' + esc(t.view) + ' side. Do not touch or move it until the last step.</li>' +
        '<li' + (b ? ' class="done"' : '') + '><b>Blink scan</b> with recording on. ' + (b ? 'Recorded.' : '') + '</li>' +
        '<li' + (c ? ' class="done"' : '') + '><b>Classic scan</b> of ALL LEDs, one at a time, from the same spot (also recorded; it will not overwrite your real map). ' + (c ? 'Recorded.' : '') + '</li>' +
        '<li' + (fin ? ' class="done"' : '') + '><b>Finalize</b>: builds the ground truth and pins both recordings. ' + (fin ? 'Done.' : '') + '</li></ol>';
      if (!fin) {
        h += '<div class="row">' + btn('tsBlink', b ? 'Blink scan again' : 'Start blink scan', true, 'grow') + btn('tsClassic', c ? 'Classic scan again' : 'Start classic scan', b, 'secondary grow') + '</div>';
        h += '<div class="row">' + btn('tsFinal', 'Finalize and score', b && c, 'grow') + btn('tsDel', 'Discard', true, 'secondary') + '</div>';
      } else {
        h += scoreHtml(S.scores || t.summary);
        h += '<div class="row">' + btn('tsNew', 'Create another', true, 'secondary grow') + btn('tsDel', 'Delete', true, 'secondary') + '</div>';
      }
      return h;
    }

    function listHtml() {
      if (!S.list.length) return '';
      var h = '<details class="tsList"><summary>Saved test sets (' + S.list.length + ')</summary>';
      S.list.forEach(function (s) {
        var live = (s.scores || {}).live;
        h += '<div class="row" data-ts="' + esc(s.id) + '"><span class="grow">' + esc(s.view) + ' &middot; ' + esc(when(s.created)) +
          ' &middot; ' + (s.status === 'final' ? esc(s.n_gt) + ' LEDs' + (live ? ', recall ' + pct(live.recall) + ', ' + live.wrong + ' wrong' : '') : 'in progress') + '</span>' +
          '<button type="button" class="secondary tsOpen">' + (s.status === 'final' ? 'View' : 'Continue') + '</button></div>';
      });
      return h + '</details>';
    }

    function draw() {
      if (S.destroyed) return;
      var h = '<h3>Create test set</h3>';
      h += '<p class="muted">Records one side twice from the same propped phone: a Blink scan, then a one-LED-at-a-time Classic scan. The classic positions become the ground truth for scoring the blink decoders.</p>';
      if (!S.ts) {
        h += '<div class="row"><select id="tsView" class="grow">' + VIEWS.map(function (v) { return '<option' + (v === S.view ? ' selected' : '') + '>' + v + '</option>'; }).join('') + '</select>' +
          '<input id="tsNotes" class="grow" type="text" maxlength="120" placeholder="Notes (lighting, distance...)" value="' + esc(S.notes) + '"></div>' +
          '<div class="row"><button id="tsCreate" type="button" class="grow"' + (S.busy ? ' disabled' : '') + '>Create test set</button></div>';
      } else h += stepHtml();
      if (S.busy) h += '<div class="muted">' + esc(S.busy) + '</div>';
      if (S.err) h += '<div class="muted" style="color:#e55">' + esc(S.err) + '</div>';
      h += listHtml();
      el.innerHTML = h;
      var q = function (s) { return el.querySelector(s); };
      if (q('#tsView')) q('#tsView').onchange = function (e) { S.view = e.target.value; };
      if (q('#tsNotes')) q('#tsNotes').oninput = function (e) { S.notes = e.target.value; };
      if (q('#tsCreate')) q('#tsCreate').onclick = create;
      if (q('#tsBlink')) q('#tsBlink').onclick = function () { runScan('blink'); };
      if (q('#tsClassic')) q('#tsClassic').onclick = function () { runScan('classic'); };
      if (q('#tsFinal')) q('#tsFinal').onclick = finalize;
      if (q('#tsNew')) q('#tsNew').onclick = function () { S.ts = null; S.scores = null; draw(); };
      if (q('#tsDel')) q('#tsDel').onclick = function () { del(S.ts.id); };
      [].forEach.call(el.querySelectorAll('.tsOpen'), function (b) { b.onclick = function () { open(b.parentNode.getAttribute('data-ts')); }; });
    }

    draw();
    refresh();
    return { refresh: refresh, destroy: function () { S.destroyed = true; el.innerHTML = ''; } };
  }

  root.TestSet = { mount: mount };
})(typeof window !== 'undefined' ? window : globalThis);
