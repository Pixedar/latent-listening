// Flight replay: the ship's path through the meaning space, synced to the recorded sound.
'use strict';

const $ = (id) => document.getElementById(id);
const audio = $('audio');
const space = $('space');
const tl = $('timeline');
let S = null;                       // the session, prepared
let yaw = 0.6, pitch = 0.35, dragging = null, lastDraw = -1;

function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
function fmt(t) { t = Math.max(0, t); return `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, '0')}`; }

// index of the last element of sorted array a that is <= x (or -1)
function before(a, x) {
  let lo = 0, hi = a.length - 1, best = -1;
  while (lo <= hi) { const m = (lo + hi) >> 1; if (a[m] <= x) { best = m; lo = m + 1; } else hi = m - 1; }
  return best;
}

// eigenvectors of a symmetric matrix (Jacobi rotations), sorted by eigenvalue, largest first
function eig(A) {
  const n = A.length, a = A.map((r) => r.slice()), v = a.map((_, i) => a.map((_, j) => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p][q] * a[p][q];
    if (off < 1e-18) break;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      if (Math.abs(a[p][q]) < 1e-15) continue;
      const th = (a[q][q] - a[p][p]) / (2 * a[p][q]);
      const t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < n; k++) {
        const akp = a[k][p], akq = a[k][q]; a[k][p] = c * akp - s * akq; a[k][q] = s * akp + c * akq;
      }
      for (let k = 0; k < n; k++) {
        const apk = a[p][k], aqk = a[q][k]; a[p][k] = c * apk - s * aqk; a[q][k] = s * apk + c * aqk;
      }
      for (let k = 0; k < n; k++) {
        const vkp = v[k][p], vkq = v[k][q]; v[k][p] = c * vkp - s * vkq; v[k][q] = s * vkp + c * vkq;
      }
    }
  }
  return a.map((r, i) => ({ value: r[i], vector: v.map((row) => row[i]) })).sort((x, y) => y.value - x.value);
}

function prepare(d) {
  const st = d.steps, bl = d.blocks, dims = (st.q[0] || bl.q[0] || [0, 0, 0]).length;
  // axes: the three directions of the meaning space this flight moved along most, through home
  const M = Array.from({ length: dims }, () => new Array(dims).fill(0));
  const all = st.q.length ? st.q : bl.q;
  for (const q of all) for (let i = 0; i < dims; i++) for (let j = 0; j < dims; j++) M[i][j] += q[i] * q[j];
  const e = eig(M), axes = e.slice(0, 3).map((x) => x.vector);
  while (axes.length < 3) axes.push(new Array(dims).fill(0));
  const total = e.reduce((s, x) => s + Math.max(x.value, 0), 0) || 1;
  const shown = e.slice(0, 3).reduce((s, x) => s + Math.max(x.value, 0), 0) / total;
  const proj = (q) => axes.map((a) => a.reduce((s, ai, i) => s + ai * q[i], 0));
  const radius = (q) => Math.sqrt(q.reduce((s, x) => s + x * x, 0));
  const mix = st.mixtures.filter((m) => m);
  return {
    d, dims, shown,
    st: { t: st.t, p: st.q.map(proj), r: st.q.map(radius), m: st.mixtures, held: st.held },
    bl: { t: bl.t, p: bl.q.map(proj), bright: bl.brightness_hz },
    k: mix.length ? mix[0].length : 0,
    offset: d.audio_offset || 0,
    soft: d.ship ? d.ship.soft : 10, hard: d.ship ? d.ship.hard : 12,
    flightStart: d.flight_start,
  };
}

function rotate([x, y, z]) {
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  const x1 = cy * x + sy * z, z1 = -sy * x + cy * z;
  return [x1, cp * y - sp * z1, sp * y + cp * z1];
}

function fit(canvas) {
  const r = canvas.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(r.width * dpr) || canvas.height !== Math.round(r.height * dpr)) {
    canvas.width = Math.round(r.width * dpr); canvas.height = Math.round(r.height * dpr); return true;
  }
  return false;
}

function drawSpace(t) {
  fit(space);
  const g = space.getContext('2d'), W = space.width, H = space.height, dpr = window.devicePixelRatio || 1;
  g.clearRect(0, 0, W, H);
  const scale = 0.44 * Math.min(W, H) / S.soft, cx = W / 2, cy = H / 2;
  const to = (p) => { const [x, y, z] = rotate(p); return [cx + scale * x, cy - scale * y, z]; };
  // soft wall and home
  g.strokeStyle = css('--wall'); g.lineWidth = dpr;
  g.beginPath(); g.arc(cx, cy, scale * S.soft, 0, 2 * Math.PI); g.stroke();
  g.beginPath(); g.moveTo(cx - 6 * dpr, cy); g.lineTo(cx + 6 * dpr, cy); g.moveTo(cx, cy - 6 * dpr); g.lineTo(cx, cy + 6 * dpr); g.stroke();
  g.fillStyle = css('--muted'); g.font = `${11 * dpr}px system-ui`; g.fillText('home', cx + 8 * dpr, cy - 6 * dpr);
  // the track: faint whole, bright last 30 s
  const pc = css('--path'), st = S.st, now = before(st.t, t);
  for (let i = 1; i < st.p.length; i++) {
    if (st.t[i] - st.t[i - 1] > 2) continue;                       // a gap in the readings: no invented line
    const recent = i <= now && st.t[i] > t - 30, future = i > now;
    const a = to(st.p[i - 1]), b = to(st.p[i]);
    const depth = 0.55 + 0.45 * Math.tanh(-(a[2] + b[2]) / (2 * S.soft));
    const alpha = future ? 0.08 : recent ? 0.95 : 0.32;
    g.strokeStyle = st.held[i] ? `rgba(128,128,128,${alpha * depth})` : `rgba(${pc},${alpha * depth})`;
    g.lineWidth = (recent ? 2.2 : 1.1) * dpr;
    g.beginPath(); g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]); g.stroke();
  }
  // where the ship is (ring) and whose sound is heard (dot)
  if (now >= 0) {
    const [x, y] = to(st.p[now]);
    g.strokeStyle = css('--now'); g.lineWidth = 1.5 * dpr;
    g.beginPath(); g.arc(x, y, 7 * dpr, 0, 2 * Math.PI); g.stroke();
  }
  const hb = before(S.bl.t, t);
  if (hb >= 0) {
    const [x, y] = to(S.bl.p[hb]);
    g.fillStyle = css('--now'); g.shadowColor = css('--now'); g.shadowBlur = 14 * dpr;
    g.beginPath(); g.arc(x, y, 5 * dpr, 0, 2 * Math.PI); g.fill(); g.shadowBlur = 0;
  }
  const r = now >= 0 ? st.r[now] : 0, held = now >= 0 && st.held[now];
  const phase = S.flightStart == null || t < S.flightStart ? 'calibrating (the ship stays home)' : held ? 'held (EEG window rejected)' : 'flying';
  $('readout').textContent = `${fmt(t - S.offset)}  ·  ${r.toFixed(1)} spreads from home  ·  ${phase}  ·  view shows ${(100 * S.shown).toFixed(0)}% of the motion`;
}

let tlStatic = null;
function drawTimelineStatic() {
  const W = tl.width, H = tl.height, dpr = window.devicePixelRatio || 1;
  const c = document.createElement('canvas'); c.width = W; c.height = H;
  const g = c.getContext('2d');
  const t0 = S.offset, t1 = S.offset + (audio.duration || S.d.duration || 1);
  const X = (t) => ((t - t0) / (t1 - t0)) * W;
  const pad = 6 * dpr, rowR = 46 * dpr, rowB = 34 * dpr, rowM = H - rowR - rowB - 4 * pad;
  // calibration shading
  if (S.flightStart != null) { g.fillStyle = 'rgba(128,128,128,.12)'; g.fillRect(0, 0, X(S.flightStart), H); }
  // distance from home
  const st = S.st, yR = (r) => pad + rowR - (Math.min(r, S.hard) / S.hard) * rowR;
  g.strokeStyle = css('--wall'); g.setLineDash([4 * dpr, 4 * dpr]);
  g.beginPath(); g.moveTo(0, yR(S.soft)); g.lineTo(W, yR(S.soft)); g.stroke(); g.setLineDash([]);
  g.strokeStyle = `rgb(${css('--path')})`; g.lineWidth = 1.4 * dpr; g.beginPath();
  st.t.forEach((t, i) => { const x = X(t), y = yR(st.r[i]); if (i && t - st.t[i - 1] < 2) g.lineTo(x, y); else g.moveTo(x, y); });
  g.stroke();
  // mixtures heatmap
  const top = 2 * pad + rowR, h = S.k ? rowM / S.k : 0;
  for (let i = 0; i < st.t.length; i++) {
    const x0 = X(st.t[i]), x1 = i + 1 < st.t.length ? X(st.t[i + 1]) : x0 + 2;
    const m = st.m[i];
    for (let j = 0; j < S.k; j++) {
      if (!m) g.fillStyle = 'rgba(128,128,128,.25)';
      else {
        const v = Math.max(-1, Math.min(1, m[j] / 2.5)), a = Math.abs(v);
        g.fillStyle = v < 0 ? `rgba(37,99,235,${a})` : `rgba(234,88,12,${a})`;
      }
      g.fillRect(x0, top + j * h, Math.max(1, x1 - x0 + 0.5), h - 0.5);
    }
  }
  // sound brightness (log)
  const yb = 3 * pad + rowR + rowM, bl = S.bl, br = bl.bright.filter((b) => b > 0);
  if (br.length) {
    const lo = Math.log(Math.min(...br)), hi = Math.log(Math.max(...br)) + 1e-9;
    g.strokeStyle = css('--muted'); g.lineWidth = 1.2 * dpr; g.beginPath();
    bl.t.forEach((t, i) => { const y = yb + rowB - ((Math.log(bl.bright[i] || 1) - lo) / (hi - lo)) * rowB; i ? g.lineTo(X(t), y) : g.moveTo(X(t), y); });
    g.stroke();
  }
  g.font = `${10 * dpr}px system-ui`;
  const label = (text, y) => {
    const w = g.measureText(text).width + 8 * dpr;
    g.fillStyle = css('--panel'); g.globalAlpha = 0.85; g.fillRect(2 * dpr, y - 9 * dpr, w, 13 * dpr); g.globalAlpha = 1;
    g.fillStyle = css('--muted'); g.fillText(text, 6 * dpr, y);
  };
  label('distance from home', pad + 10 * dpr);
  if (S.k) label(`EEG mixtures 1-${S.k}`, top + 10 * dpr);
  label('sound brightness', yb + 10 * dpr);
  tlStatic = { c, X, t0, t1 };
}

function drawTimeline(t) {
  if (fit(tl) || !tlStatic) drawTimelineStatic();
  const g = tl.getContext('2d'), dpr = window.devicePixelRatio || 1;
  g.clearRect(0, 0, tl.width, tl.height); g.drawImage(tlStatic.c, 0, 0);
  const x = tlStatic.X(t);
  g.strokeStyle = css('--now'); g.lineWidth = 1.5 * dpr; g.beginPath(); g.moveTo(x, 0); g.lineTo(x, tl.height); g.stroke();
}

function frame() {
  if (S) {
    const t = S.offset + (audio.currentTime || 0);
    if (t !== lastDraw || dragging) { drawSpace(t); drawTimeline(t); lastDraw = t; }
  }
  requestAnimationFrame(frame);
}

space.addEventListener('pointerdown', (e) => { dragging = { x: e.clientX, y: e.clientY, yaw, pitch }; space.setPointerCapture(e.pointerId); });
space.addEventListener('pointermove', (e) => {
  if (!dragging) return;
  yaw = dragging.yaw + (e.clientX - dragging.x) * 0.01;
  pitch = Math.max(-1.5, Math.min(1.5, dragging.pitch + (e.clientY - dragging.y) * 0.01));
  lastDraw = -1;
});
space.addEventListener('pointerup', () => { dragging = null; lastDraw = -1; });
tl.addEventListener('click', (e) => {
  if (!tlStatic) return;
  const r = tl.getBoundingClientRect(), f = (e.clientX - r.left) / r.width;
  audio.currentTime = Math.max(0, f * (tlStatic.t1 - tlStatic.t0));
});
window.addEventListener('keydown', (e) => {
  if (e.code === 'Space' && e.target === document.body) { e.preventDefault(); audio.paused ? audio.play() : audio.pause(); }
});
window.addEventListener('resize', () => { tlStatic = null; lastDraw = -1; });
audio.addEventListener('loadedmetadata', () => { tlStatic = null; lastDraw = -1; });

fetch('session/session.json').then((r) => r.json()).then((d) => {
  S = prepare(d);
  audio.src = 'session/' + (d.audio && d.audio.file ? d.audio.file : 'audio.wav');
  $('title').textContent = d.title || 'Flight replay';
  const eeg = d.eeg || {};
  $('meta').textContent = [d.kind, d.date, eeg.source, S.k ? `${S.k} EEG mixtures` : null,
    d.duration ? `${fmt(d.duration)} of sound` : null].filter(Boolean).join('  ·  ');
  requestAnimationFrame(frame);
}).catch((e) => { $('meta').textContent = 'Could not load session.json: ' + e; });
