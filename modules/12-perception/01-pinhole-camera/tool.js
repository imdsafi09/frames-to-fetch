// Camera Lab: Lesson 12.1
//   Tab 1  "Project"  a corridor in 3D (itself drawn through a pinhole camera you orbit) beside the image the
//                     robot's camera sees; focal length, height, pitch, yaw; rays, vanishing point, the dolly zoom
//   Tab 2  "Depth"    range from the floor: a box's base row, the horizon, and the error from pixel and pitch
//                     errors; then a box k times bigger, k times further, that gives the same image
//   Tab 3  "Lens"     radial distortion bends a grid; undistort it by fixed-point iteration

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, button, segmented, toggle, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 40, center: [0, 0], pan: false, minScale: 40, maxScale: 40 });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const GREY = "#9aa2ad", RED = "#d1242f", BLUE = "#2457d6", GREEN = "#2a9d6f", ORANGE = "#d9822b", INK = "#1b1f24", BROWN = "#8a5a2b";
const IW = 640, IH = 480, CX = (IW - 1) / 2, CY = (IH - 1) / 2;
const D2R = Math.PI / 180;
let tab = 0;

// ------------------------------------------------------------------ small vector helpers
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sc = (a, k) => [a[0] * k, a[1] * k, a[2] * k];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a) => sc(a, 1 / Math.hypot(...a));
function statRows(rows) {
  return `<div class="stats">${rows.map(([a, b, c]) => `<span class="hd">${a}</span><span>${b}</span><span>${c}</span>`).join("")}</div>`;
}

// ------------------------------------------------------------------ the camera model (the lesson, in code)
// extrinsics: X_c = R X_w + t; R's rows are the camera's x (right), y (down), z (forward) axes
function lookAt(eye, target, up = [0, 0, 1]) {
  const z = unit(sub(target, eye)), x = unit(cross(z, up)), y = cross(z, x);
  const R = [x, y, z];
  return { R, t: R.map((r) => -dot(r, eye)), C: eye };
}
function robotCam({ x = 0, y = 0, h = 0.5, yaw = 0, pitch = 10 }) {
  const p = pitch * D2R, q = yaw * D2R, eye = [x, y, h];
  return lookAt(eye, add(eye, [Math.cos(q) * Math.cos(p), Math.sin(q) * Math.cos(p), -Math.sin(p)]));
}
const toCam = (cam, X) => cam.R.map((r, i) => dot(r, X) + cam.t[i]);
// pinhole with focal length f (px) and principal point (cx, cy): camera point -> pixel
const pix = (Xc, f, cx, cy) => [f * Xc[0] / Xc[2] + cx, f * Xc[1] / Xc[2] + cy];
// a world segment, clipped to the part in front of the camera, as two pixels (or null)
function segPix(cam, a, b, f, cx, cy, near = 0.05) {
  let A = toCam(cam, a), B = toCam(cam, b);
  if (A[2] < near && B[2] < near) return null;
  if (A[2] < near) A = add(A, sc(sub(B, A), (near - A[2]) / (B[2] - A[2])));
  else if (B[2] < near) B = add(A, sc(sub(B, A), (near - A[2]) / (B[2] - A[2])));
  return [pix(A, f, cx, cy), pix(B, f, cx, cy)];
}

// ------------------------------------------------------------------ the corridor
const CW = 1.5, CHT = 2.4, X0 = -6, X1 = 12;
const BOX = { c: [5, 0.4, 0.25], s: 0.5 };
function boxCorners(c = BOX.c, s = BOX.s) {
  const h = s / 2, P = [];
  for (const a of [-1, 1]) for (const b of [-1, 1]) for (const e of [-1, 1]) P.push([c[0] + a * h, c[1] + b * h, c[2] + e * h]);
  return P;
}
function boxEdges(P) {
  const E = [];
  for (let i = 0; i < 8; i++) for (let j = i + 1; j < 8; j++) { const d = i ^ j; if (d === 1 || d === 2 || d === 4) E.push([P[i], P[j]]); }
  return E;
}
const SCENE = (() => {
  const S = [];
  for (let x = X0; x <= X1 + 1e-9; x += 0.5) S.push(["tile", [x, -CW, 0], [x, CW, 0]]);
  for (let y = -CW; y <= CW + 1e-9; y += 0.5) S.push([Math.abs(Math.abs(y) - CW) < 1e-9 ? "edge" : "tile", [X0, y, 0], [X1, y, 0]]);
  for (const y of [-CW, CW]) { S.push(["edge", [X0, y, CHT], [X1, y, CHT]]); S.push(["edge", [X1, y, 0], [X1, y, CHT]]); }
  S.push(["edge", [X1, -CW, CHT], [X1, CW, CHT]]);
  for (const x of [7, 7.9]) S.push(["door", [x, CW, 0], [x, CW, 2]]);
  S.push(["door", [7, CW, 2], [7.9, CW, 2]]);
  for (const [a, b] of boxEdges(boxCorners())) S.push(["box", a, b]);
  return S;
})();
const STYLE = { tile: ["#d9dde3", 1], edge: ["#6e7781", 1.4], door: [BROWN, 1.6], box: [BLUE, 2] };

// ==========================================================================
// Tab 1: Project

const A = { f: 500, h: 0.5, pitch: 10, yaw: 0, x: 0, y: 0, rays: true, vp: true, vyaw: -2.2, vpitch: 0.42, vdist: 11 };
const sl1 = {};
let dollyId = null;
function viewer() {
  const tgt = [3.5, 0, 0.6], cp = Math.cos(A.vpitch);
  return lookAt(add(tgt, sc([cp * Math.cos(A.vyaw), cp * Math.sin(A.vyaw), Math.sin(A.vpitch)], A.vdist)), tgt);
}
const cam1 = () => robotCam(A);
function refresh1() {
  const cam = cam1(), corner = add(BOX.c, [-BOX.s / 2, BOX.s / 2, BOX.s / 2]), Xc = toCam(cam, corner);
  const [u, v] = pix(Xc, A.f, CX, CY);
  const fov = 2 * Math.atan(IW / 2 / A.f) / D2R;
  panel.querySelector("#st1").innerHTML = statRows([
    ["f", `${num(A.f, 0)} px`, `${num(fov, 1)}° × ${num(2 * Math.atan(IH / 2 / A.f) / D2R, 1)}°`],
    ["box corner", `Z<sub>c</sub> = ${num(Xc[2], 2)} m`, Xc[2] > 0 ? `(${num(u, 1)}, ${num(v, 1)})` : "behind"],
    ["", `X<sub>c</sub> = ${num(Xc[0], 2)}`, `Y<sub>c</sub> = ${num(Xc[1], 2)}`],
  ]);
}
function set1(k, v) { A[k] = v; sl1[k]?.set(v); }
function dolly() {
  if (dollyId) { cancelAnimationFrame(dollyId); dollyId = null; }
  set1("pitch", 0); set1("yaw", 0); set1("h", 0.25); A.y = 0.4;
  let t0 = null;
  const face = BOX.c[0] - BOX.s / 2;
  const tick = (T) => {
    if (t0 === null) t0 = T;
    const s = Math.min(1, (T - t0) / 4000), u = 0.5 - 0.5 * Math.cos(2 * Math.PI * s);
    const f = 220 * Math.pow(1400 / 220, u);
    set1("f", Math.round(f)); set1("x", face - (f * BOX.s) / 125);
    refresh1(); stage.draw();
    dollyId = s < 1 && tab === 0 ? requestAnimationFrame(tick) : null;
  };
  dollyId = requestAnimationFrame(tick);
}
function buildTab1() {
  panel.innerHTML = `
    <h2>World to pixels</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Left: the corridor and the robot's camera (red frustum). Right: what that camera sees, 640 × 480 pixels. Each world point lands where its ray to the camera centre crosses the image plane.</p>
    <div id="sl1"></div>
    <div class="btn-row" id="t1"></div>
    <div class="btn-row" id="b1"></div>
    <div id="st1"></div>
    <p class="note">The <b>dolly zoom</b> walks the camera back while zooming in so the box stays the same size: the box doesn't change, but the corridor behind it does. Perspective depends on where the camera is, not on f. Raise the pitch and the horizon (orange) climbs the image by f tan(pitch).</p>`;
  const sl = panel.querySelector("#sl1");
  const mk = (k, o) => (sl1[k] = slider(sl, { ...o, value: A[k], onInput: (v) => { A[k] = v; refresh1(); stage.draw(); } }));
  mk("f", { label: "f", min: 150, max: 1500, step: 10, unit: " px", decimals: 0, color: RED });
  mk("h", { label: "height", min: 0.1, max: 2.2, step: 0.05, unit: " m", decimals: 2 });
  mk("pitch", { label: "pitch", min: -30, max: 45, step: 1, unit: "°", decimals: 0 });
  mk("yaw", { label: "yaw", min: -45, max: 45, step: 1, unit: "°", decimals: 0 });
  mk("x", { label: "x", min: -6, max: 4.5, step: 0.05, unit: " m", decimals: 2 });
  const t = panel.querySelector("#t1");
  toggle(t, "rays from the box", A.rays, (v) => { A.rays = v; stage.draw(); });
  toggle(t, "vanishing point", A.vp, (v) => { A.vp = v; stage.draw(); });
  const b = panel.querySelector("#b1");
  button(b, "Dolly zoom", dolly, { primary: true });
  button(b, "Reset", () => { A.y = 0; for (const [k, v] of Object.entries({ f: 500, h: 0.5, pitch: 10, yaw: 0, x: 0 })) set1(k, v); refresh1(); stage.draw(); });
  caption.innerHTML = `<b>Project</b>: the camera's frustum in <span style="color:${RED}">red</span>, rays from the box's corners in <span style="color:${GREEN}">green</span>, the corridor's vanishing point and the horizon in <span style="color:${ORANGE}">orange</span>.`;
  hint.textContent = "Drag the 3D view to orbit it";
  ptr = {
    down(p) { drag = p[0] < L1.split ? { last: p } : null; },
    move(p) {
      A.vyaw -= (p[0] - drag.last[0]) * 0.008;
      A.vpitch = Math.max(0.05, Math.min(1.45, A.vpitch + (p[1] - drag.last[1]) * 0.008));
      drag.last = p; stage.draw();
    },
    up() {},
  };
  refresh1();
}
const L1 = {};
function draw1(s) {
  const { ctx } = s, top = 100, pad = 12;
  // the image panel on the right, at 4:3; the 3D view fills the rest
  const iw = Math.min((s.w - 3 * pad) * 0.5, ((s.h - top - pad - 20) * IW) / IH), ih = (iw * IH) / IW;
  const ix = s.w - pad - iw, iy = top + Math.max(18, (s.h - top - ih) / 2);
  L1.split = ix - pad;
  const cam = cam1();
  // ---- the 3D view: another pinhole camera, orbiting the scene
  const V = viewer(), vw = ix - 2 * pad, vh = s.h - top - pad, vf = Math.min(vw, vh) * 1.1, vcx = pad + vw / 2, vcy = top + vh / 2;
  ctx.save(); ctx.beginPath(); ctx.rect(pad, top, vw, vh); ctx.clip();
  ctx.fillStyle = "#fbfbfc"; ctx.fillRect(pad, top, vw, vh);
  const seg3 = (a, b, col, w, dash) => {
    const p = segPix(V, a, b, vf, vcx, vcy, 0.2);
    if (!p) return;
    ctx.strokeStyle = col; ctx.lineWidth = w; ctx.setLineDash(dash || []);
    ctx.beginPath(); ctx.moveTo(...p[0]); ctx.lineTo(...p[1]); ctx.stroke(); ctx.setLineDash([]);
  };
  for (const [k, a, b] of SCENE) {
    if (Math.max(a[0], b[0]) < -1 || Math.min(a[0], b[0]) > 9) continue;
    const ca = [Math.min(9, Math.max(-1, a[0])), a[1], a[2]], cb = [Math.min(9, Math.max(-1, b[0])), b[1], b[2]];
    seg3(ca, cb, STYLE[k][0], STYLE[k][1] * 0.8);
  }
  // the frustum: from the centre to the image plane's corners at depth d (in the camera frame)
  const d = 1.2, inv = (u, v) => { const r = [(u - CX) / A.f, (v - CY) / A.f, 1]; return add(cam.C, sc([0, 1, 2].reduce((acc, i) => add(acc, sc(cam.R[i], r[i])), [0, 0, 0]), d)); };
  const cs = [inv(-0.5, -0.5), inv(IW - 0.5, -0.5), inv(IW - 0.5, IH - 0.5), inv(-0.5, IH - 0.5)];
  for (let i = 0; i < 4; i++) { seg3(cam.C, cs[i], RED, 1.2); seg3(cs[i], cs[(i + 1) % 4], RED, 1.6); }
  if (A.rays) {
    for (const P of boxCorners()) {
      seg3(P, cam.C, GREEN, 0.9);
      const Xc = toCam(cam, P);
      if (Xc[2] > 0) {
        const q = add(cam.C, sc(sub(P, cam.C), d / Xc[2]));      // where the ray crosses the image plane
        const pq = segPix(V, q, q, vf, vcx, vcy, 0.2);
        if (pq) { ctx.fillStyle = GREEN; ctx.beginPath(); ctx.arc(...pq[0], 2.5, 0, 7); ctx.fill(); }
      }
    }
  }
  const pc = segPix(V, cam.C, cam.C, vf, vcx, vcy, 0.2);
  if (pc) { ctx.fillStyle = RED; ctx.beginPath(); ctx.arc(...pc[0], 4, 0, 7); ctx.fill(); }
  ctx.restore();
  // ---- the camera's image
  const k = iw / IW, P = (q) => [ix + (q[0] + 0.5) * k, iy + (q[1] + 0.5) * k];
  ctx.fillStyle = "#fff"; ctx.fillRect(ix, iy, iw, ih);
  ctx.save(); ctx.beginPath(); ctx.rect(ix, iy, iw, ih); ctx.clip();
  for (const [kind, a, b] of SCENE) {
    const p = segPix(cam, a, b, A.f, CX, CY);
    if (!p) continue;
    ctx.strokeStyle = STYLE[kind][0]; ctx.lineWidth = STYLE[kind][1];
    ctx.beginPath(); ctx.moveTo(...P(p[0])); ctx.lineTo(...P(p[1])); ctx.stroke();
  }
  if (A.vp) {
    const vpC = cam.R.map((r) => dot(r, [1, 0, 0]));                            // R d: the corridor's direction
    const q1 = cam.R.map((r) => dot(r, [Math.cos(A.yaw * D2R + 1.4), Math.sin(A.yaw * D2R + 1.4), 0]));
    const q2 = cam.R.map((r) => dot(r, [Math.cos(A.yaw * D2R - 1.4), Math.sin(A.yaw * D2R - 1.4), 0]));
    if (q1[2] > 0 && q2[2] > 0) {
      ctx.strokeStyle = ORANGE; ctx.setLineDash([6, 4]); ctx.lineWidth = 1.2;
      ctx.beginPath(); ctx.moveTo(...P(pix(q1, A.f, CX, CY))); ctx.lineTo(...P(pix(q2, A.f, CX, CY))); ctx.stroke(); ctx.setLineDash([]);
    }
    if (vpC[2] > 1e-6) { ctx.fillStyle = ORANGE; ctx.beginPath(); ctx.arc(...P(pix(vpC, A.f, CX, CY)), 4.5, 0, 7); ctx.fill(); }
  }
  ctx.restore();
  ctx.strokeStyle = "#c9ced6"; ctx.lineWidth = 1; ctx.strokeRect(ix, iy, iw, ih);
  ctx.fillStyle = "#4a525c"; ctx.font = "600 12px system-ui"; ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
  ctx.fillText(`the camera's image: ${IW} × ${IH}`, ix, iy - 6);
}

// ==========================================================================
// Tab 2: Depth

const B = { mode: 0, Z: 6, h: 0.5, pitch: 10, f: 500, epx: 0.5, epitch: 0.5, k: 2 };
// a camera at height h, pitched down `pitch`, looking along +x: the row of a floor point at distance Z, and back
const rowOf = (Z, h = B.h, p = B.pitch) => CY + B.f * Math.tan(Math.atan2(h, Z) - p * D2R);
function rangeOf(v, h = B.h, p = B.pitch) {
  const a = p * D2R + Math.atan((v - CY) / B.f);
  return a > 1e-9 ? h / Math.tan(a) : Infinity;
}
const band = (Z) => {
  const v = rowOf(Z);
  return { px: [rangeOf(v + B.epx), rangeOf(v - B.epx)], pitch: [rangeOf(v, B.h, B.pitch + B.epitch), rangeOf(v, B.h, B.pitch - B.epitch)] };
};
const fmtR = (r) => (isFinite(r) ? `${num(r, 2)} m` : "∞ (above the horizon)");
function refresh2() {
  const st = panel.querySelector("#st2");
  if (!st) return;
  if (B.mode === 0) {
    const v = rowOf(B.Z), b = band(B.Z);
    st.innerHTML = statRows([
      ["base row", `v = ${num(v, 1)}`, `horizon at ${num(CY - B.f * Math.tan(B.pitch * D2R), 1)}`],
      [`± ${num(B.epx, 1)} px`, `${fmtR(b.px[0])} to`, fmtR(b.px[1])],
      [`± ${num(B.epitch, 1)}° pitch`, `${fmtR(b.pitch[0])} to`, fmtR(b.pitch[1])],
    ]);
  } else {
    st.innerHTML = statRows([
      ["small box", "0.5 m", `${num(B.Z, 1)} m away`],
      ["big box", `${num(0.5 * B.k, 2)} m`, `${num(B.Z * B.k, 1)} m away`],
      ["image", "identical", "the same rays"],
    ]);
  }
}
function buildTab2() {
  panel.innerHTML = `
    <h2>Depth from one image</h2>
    <div class="btn-row" id="m2"></div>
    <div id="sl2"></div>
    <div id="st2"></div>
    <p class="note" id="n2"></p>`;
  segmented(panel.querySelector("#m2"), ["Range from the floor", "Size or distance?"], B.mode, (i) => { B.mode = i; buildTab2(); stage.draw(); });
  const sl = panel.querySelector("#sl2");
  const mk = (k, o) => slider(sl, { ...o, value: B[k], onInput: (v) => { B[k] = v; refresh2(); stage.draw(); } });
  mk("Z", { label: "Z", min: 1, max: 30, step: 0.1, unit: " m", decimals: 1, color: BLUE });
  if (B.mode === 0) {
    mk("h", { label: "h", min: 0.2, max: 2, step: 0.05, unit: " m", decimals: 2 });
    mk("pitch", { label: "pitch", min: 0, max: 30, step: 0.5, unit: "°", decimals: 1 });
    mk("f", { label: "f", min: 200, max: 2000, step: 10, unit: " px", decimals: 0 });
    mk("epx", { label: "row ±", min: 0, max: 3, step: 0.1, unit: " px", decimals: 1, color: GREEN });
    mk("epitch", { label: "pitch ±", min: 0, max: 2, step: 0.1, unit: "°", decimals: 1, color: ORANGE });
    panel.querySelector("#n2").innerHTML = "The base's row says how far below the horizon it is. Far away that angle hardly changes with distance, so a small error in the row, or in the pitch, becomes a large error in range: it grows like Z². Here Z is the true distance, h the camera's height. Push Z out with a 0.5° pitch error.";
  } else {
    slider(sl, { label: "k", min: 1, max: 4, step: 0.05, value: B.k, unit: "×", decimals: 2, color: RED, onInput: (v) => { B.k = v; refresh2(); stage.draw(); } });
    panel.querySelector("#n2").innerHTML = "Scale the box by k about the camera centre: k times as big, k times as far. Every corner stays on the same ray, so the image can't change. What gives it away is the floor: the big box would have to sink into it. Knowing where the floor is turns one image into a range sensor.";
  }
  caption.innerHTML = B.mode === 0
    ? `<b>Depth</b>: a side view (heights stretched ×4). The ray to the box's base in <span style="color:${BLUE}">blue</span>; ranges from the row error in <span style="color:${GREEN}">green</span>, from the pitch error in <span style="color:${ORANGE}">orange</span>.`
    : `<b>Depth</b>: a side view (heights stretched ×4). The <span style="color:${BLUE}">box</span> and one <span style="color:${RED}">k times bigger, k times further</span>, on the same rays.`;
  hint.textContent = "";
  ptr = { down() {}, move() {}, up() {} };
  refresh2();
}
function draw2(s) {
  const { ctx } = s, top = 100, pad = 14;
  const colW = 70, sideW = s.w - 3 * pad - colW, sideH = B.mode === 0 ? (s.h - top - pad) * 0.56 : s.h - top - pad - 20;
  const Zmax = Math.max(12, (B.mode === 0 ? B.Z : B.Z * B.k) * 1.12 + 1), ex = 4;
  const kx = (sideW - 40) / (Zmax + 0.5), groundY = top + sideH * 0.62;
  const X = (x) => pad + 30 + (x + 0.5) * kx, Y = (z) => groundY - z * kx * ex;
  ctx.fillStyle = "#fbfbfc"; ctx.fillRect(pad, top, sideW, sideH);
  ctx.save(); ctx.beginPath(); ctx.rect(pad, top, sideW, sideH); ctx.clip();
  ctx.strokeStyle = "#6e7781"; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(pad, groundY); ctx.lineTo(pad + sideW, groundY); ctx.stroke();
  ctx.fillStyle = "#9aa2ad"; ctx.font = "11px system-ui"; ctx.textAlign = "center"; ctx.textBaseline = "top";
  for (let x = 0; x <= Zmax; x += Zmax > 20 ? 5 : 2) { ctx.fillText(`${x} m`, X(x), groundY + 4); ctx.fillRect(X(x) - 0.5, groundY, 1, 4); }
  const cam = [0, B.h];
  // a ray from the camera at angle a below the horizontal, drawn to the floor or the edge
  const ray = (a, col, w, dash, upto = null) => {
    const len = upto ?? (a > 1e-6 ? Math.min(B.h / Math.tan(a), Zmax + 2) : Zmax + 2);
    ctx.strokeStyle = col; ctx.lineWidth = w; ctx.setLineDash(dash || []);
    ctx.beginPath(); ctx.moveTo(X(0), Y(B.h)); ctx.lineTo(X(len), Y(B.h - len * Math.tan(a))); ctx.stroke(); ctx.setLineDash([]);
  };
  ctx.strokeStyle = ORANGE; ctx.setLineDash([5, 4]); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(X(0), Y(B.h)); ctx.lineTo(pad + sideW, Y(B.h)); ctx.stroke(); ctx.setLineDash([]);
  const p = B.pitch * D2R, half = Math.atan(CY / B.f);
  if (B.mode === 0) {
    ray(p - half, "#e7c2c4", 1); ray(p + half, "#e7c2c4", 1); ray(p, "#d9a0a4", 1, [2, 3]);
    const b = band(B.Z);
    const seg = (r, col, yoff) => {
      const lo = Math.min(r[0], Zmax + 1), hi = Math.min(r[1], Zmax + 1);
      ctx.strokeStyle = col; ctx.lineWidth = 5; ctx.globalAlpha = 0.7; ctx.beginPath(); ctx.moveTo(X(lo), groundY + yoff); ctx.lineTo(X(hi), groundY + yoff); ctx.stroke(); ctx.globalAlpha = 1;
    };
    seg(b.pitch, ORANGE, -9); seg(b.px, GREEN, -3);
    ray(Math.atan2(B.h, B.Z), BLUE, 1.8);
    const bw = 0.5 * kx, bh = 0.5 * kx * ex;
    ctx.strokeStyle = BLUE; ctx.lineWidth = 1.5; ctx.strokeRect(X(B.Z), groundY - bh, bw, bh);
  } else {
    for (const s2 of [1, B.k]) {
      const z0 = B.Z * s2, size = 0.5 * s2, base = B.h - (B.h - 0) * s2;    // scaled about the camera centre
      const col = s2 === 1 ? BLUE : RED;
      ctx.strokeStyle = col; ctx.lineWidth = 1.6; ctx.fillStyle = s2 === 1 ? "rgba(36,87,214,.12)" : "rgba(209,36,47,.10)";
      ctx.beginPath(); ctx.rect(X(z0), Y(base + size), size * kx, size * kx * ex); ctx.fill(); ctx.stroke();
    }
    for (const [zz, hh] of [[B.Z, 0], [B.Z, 0.5], [B.Z + 0.5, 0], [B.Z + 0.5, 0.5]]) ray(Math.atan2(B.h - hh, zz), GREEN, 0.9, null, (B.Z + 0.5) * B.k);
    ctx.fillStyle = "rgba(110,119,129,.12)"; ctx.fillRect(pad, groundY, sideW, sideH);
  }
  ctx.fillStyle = RED; ctx.beginPath(); ctx.arc(X(0), Y(B.h), 5, 0, 7); ctx.fill();
  ctx.restore();
  // the image column: rows 0..479, with the horizon and the base's row
  const cx0 = pad * 2 + sideW, ch = sideH, ky = ch / IH;
  ctx.fillStyle = "#fff"; ctx.fillRect(cx0, top, colW, ch); ctx.strokeStyle = "#c9ced6"; ctx.strokeRect(cx0, top, colW, ch);
  const rowY = (v) => top + (v + 0.5) * ky;
  const hz = CY - B.f * Math.tan(p);
  ctx.strokeStyle = ORANGE; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(cx0, rowY(hz)); ctx.lineTo(cx0 + colW, rowY(hz)); ctx.stroke(); ctx.setLineDash([]);
  const v1 = rowOf(B.Z), v2 = B.mode === 0 ? v1 : CY + B.f * Math.tan(Math.atan2(B.h - 0.5, B.Z) - p);
  ctx.fillStyle = "rgba(36,87,214,.18)"; ctx.fillRect(cx0 + 18, rowY(Math.min(v1, v2)), colW - 36, Math.max(2, (Math.abs(v1 - v2)) * ky));
  ctx.strokeStyle = BLUE; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(cx0 + 10, rowY(v1)); ctx.lineTo(cx0 + colW - 10, rowY(v1)); ctx.stroke();
  ctx.fillStyle = "#4a525c"; ctx.font = "600 11px system-ui"; ctx.textAlign = "center"; ctx.textBaseline = "alphabetic";
  ctx.fillText("image rows", cx0 + colW / 2, top - 5);
  if (B.mode !== 0) return;
  // the chart: range interval against true distance
  const gy = top + sideH + 30, gh = s.h - gy - pad - 14, gx = pad + 40, gw = s.w - gx - pad;
  if (gh < 60) return;
  const ZM = 30, EM = 15;
  const GX = (z) => gx + (z / ZM) * gw, GY = (e) => gy + gh - (Math.min(e, EM) / EM) * gh;
  ctx.strokeStyle = "#c9ced6"; ctx.lineWidth = 1; ctx.strokeRect(gx, gy, gw, gh);
  ctx.fillStyle = "#6e7781"; ctx.font = "11px system-ui"; ctx.textAlign = "right"; ctx.textBaseline = "middle";
  for (const e of [0, 5, 10, 15]) ctx.fillText(`${e} m`, gx - 4, GY(e));
  ctx.textAlign = "center"; ctx.textBaseline = "top";
  for (const z of [0, 5, 10, 15, 20, 25, 30]) ctx.fillText(`${z} m`, GX(z), gy + gh + 3);
  ctx.textAlign = "left"; ctx.textBaseline = "alphabetic"; ctx.font = "600 11px system-ui"; ctx.fillStyle = "#4a525c";
  ctx.fillText("width of the range interval, against the true distance", gx, gy - 6);
  const curve = (key, col) => {
    ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath();
    for (let i = 0; i <= 120; i++) { const z = 0.5 + (i / 120) * (ZM - 0.5), b = band(z)[key], w = b[1] - b[0]; const y = GY(isFinite(w) ? w : EM); i ? ctx.lineTo(GX(z), y) : ctx.moveTo(GX(z), y); }
    ctx.stroke();
  };
  curve("px", GREEN); curve("pitch", ORANGE);
  ctx.strokeStyle = BLUE; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(GX(B.Z), gy); ctx.lineTo(GX(B.Z), gy + gh); ctx.stroke(); ctx.setLineDash([]);
}

// ==========================================================================
// Tab 3: Lens

const Cl = { k1: -0.28, k2: 0.07, und: false, it: 3 };
const FL = 500;
const toN = ([u, v]) => [(u - CX) / FL, (v - CY) / FL], toP = ([x, y]) => [x * FL + CX, y * FL + CY];
function distortN([x, y], k1 = Cl.k1, k2 = Cl.k2) { const r2 = x * x + y * y, s = 1 + k1 * r2 + k2 * r2 * r2; return [x * s, y * s]; }
function undistortN(xd, n = Cl.it) {
  let x = xd.slice();
  for (let i = 0; i < n; i++) { const r2 = x[0] * x[0] + x[1] * x[1], s = 1 + Cl.k1 * r2 + Cl.k2 * r2 * r2; x = [xd[0] / s, xd[1] / s]; }
  return x;
}
const shown = (q) => { const d = distortN(toN(q)); return toP(Cl.und ? undistortN(d) : d); };
function refresh3() {
  const corner = [0, 0], d = toP(distortN(toN(corner))), shift = Math.hypot(d[0] - corner[0], d[1] - corner[1]);
  const res = Math.hypot(...toP(undistortN(distortN(toN(corner)))).map((v, i) => v - corner[i]));
  let n01 = 0; while (n01 < 60 && Math.hypot(...toP(undistortN(distortN(toN(corner)), n01)).map((v, i) => v - corner[i])) > 0.01) n01++;
  // the top grid line, 40 px from the edge: how far its image strays from straight
  const pts = []; for (let u = 0; u <= IW - 1; u += 8) pts.push(toP(distortN(toN([u, 40]))));
  const a = pts[0], b = pts[pts.length - 1], nrm = Math.hypot(b[0] - a[0], b[1] - a[1]);
  const bowv = Math.max(...pts.map((p) => Math.abs((b[0] - a[0]) * (a[1] - p[1]) - (a[0] - p[0]) * (b[1] - a[1])) / nrm));
  panel.querySelector("#st3").innerHTML = statRows([
    ["image corner", `moves ${num(shift, 1)} px`, shift > 0.05 ? (Cl.k1 < 0 ? "inwards: barrel" : "outwards: pincushion") : ""],
    ["top grid line", `bows ${num(bowv, 1)} px`, "40 px from edge"],
    ["undistorted", `${num(res, res < 0.01 ? 4 : 2)} px off`, `after ${Cl.it} steps`],
    ["to 0.01 px", `${n01 < 60 ? n01 : "> 60"} steps`, ""],
  ]);
}
function buildTab3() {
  panel.innerHTML = `
    <h2>Lens distortion</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">A grid on a wall, seen square-on through a lens with radial distortion: each point moves along the line from the centre by the factor 1 + k₁r² + k₂r⁴. Faint grey: where a pinhole would put it.</p>
    <div id="sl3"></div>
    <div class="btn-row" id="t3"></div>
    <div id="st3"></div>
    <p class="note">The orange lines pass through the principal point: radial distortion moves points along them, so they stay straight, while lines near the edges bow. There is no formula for the inverse. Switch on <b>Undistort</b> and step the iteration x ← x<sub>d</sub> / (1 + k₁r² + k₂r⁴) from x = x<sub>d</sub>: the stats give the error left at the image corner.</p>`;
  const sl = panel.querySelector("#sl3");
  slider(sl, { label: "k₁", min: -0.5, max: 0.5, step: 0.01, value: Cl.k1, decimals: 2, color: RED, onInput: (v) => { Cl.k1 = v; refresh3(); stage.draw(); } });
  slider(sl, { label: "k₂", min: -0.2, max: 0.2, step: 0.01, value: Cl.k2, decimals: 2, color: BLUE, onInput: (v) => { Cl.k2 = v; refresh3(); stage.draw(); } });
  slider(sl, { label: "steps", min: 0, max: 20, step: 1, value: Cl.it, decimals: 0, color: GREEN, onInput: (v) => { Cl.it = v; refresh3(); stage.draw(); } });
  toggle(panel.querySelector("#t3"), "Undistort", Cl.und, (v) => { Cl.und = v; stage.draw(); });
  caption.innerHTML = `<b>Lens</b>: the ${IW} × ${IH} image of a square grid, through the lens${""}; lines through the centre in <span style="color:${ORANGE}">orange</span>.`;
  hint.textContent = "";
  ptr = { down() {}, move() {}, up() {} };
  refresh3();
}
function draw3(s) {
  const { ctx } = s, top = 92, pad = 14;
  const iw = Math.min(s.w - 2 * pad, ((s.h - top - pad - 16) * IW) / IH), ih = (iw * IH) / IW;
  const ix = (s.w - iw) / 2, iy = top + 14, k = iw / IW;
  const P = (q) => [ix + (q[0] + 0.5) * k, iy + (q[1] + 0.5) * k];
  ctx.fillStyle = "#fff"; ctx.fillRect(ix, iy, iw, ih);
  ctx.save(); ctx.beginPath(); ctx.rect(ix, iy, iw, ih); ctx.clip();
  // the grid is drawn a little beyond the image, so barrel distortion pulls more of it in
  const lines = [];
  for (let u = -160; u <= IW + 160; u += 40) lines.push([[u, -160], [u, IH + 160]]);
  for (let v = -160; v <= IH + 160; v += 40) lines.push([[-160, v], [IW + 160, v]]);
  const poly = (a, b, f, col, w) => {
    ctx.strokeStyle = col; ctx.lineWidth = w; ctx.beginPath();
    for (let i = 0; i <= 80; i++) { const q = f([a[0] + ((b[0] - a[0]) * i) / 80, a[1] + ((b[1] - a[1]) * i) / 80]); i ? ctx.lineTo(...P(q)) : ctx.moveTo(...P(q)); }
    ctx.stroke();
  };
  for (const [a, b] of lines) poly(a, b, (q) => q, "#e8ebef", 1);
  for (const [a, b] of lines) poly(a, b, shown, INK, 1.1);
  poly([0, 0], [IW - 1, IH - 1], shown, ORANGE, 1.8);
  poly([IW - 1, 0], [0, IH - 1], shown, ORANGE, 1.8);
  ctx.restore();
  ctx.strokeStyle = "#c9ced6"; ctx.lineWidth = 1; ctx.strokeRect(ix, iy, iw, ih);
  ctx.fillStyle = RED; ctx.beginPath(); ctx.arc(...P([CX, CY]), 3.5, 0, 7); ctx.fill();
}

// ==========================================================================
let drag = null, ptr = { down() {}, move() {}, up() {} };
const pos = (e) => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
canvas.addEventListener("pointerdown", (e) => { ptr.down(pos(e)); if (drag) canvas.setPointerCapture(e.pointerId); });
canvas.addEventListener("pointermove", (e) => { if (drag) ptr.move(pos(e)); });
const up = () => { if (drag) { ptr.up(); drag = null; } };
canvas.addEventListener("pointerup", up);
canvas.addEventListener("pointercancel", up);

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Project", "Depth", "Lens"], (i) => {
  if (dollyId) { cancelAnimationFrame(dollyId); dollyId = null; }
  drag = null;
  tab = i;
  builders[i]();
  stage.draw();
});

selectTab({ "#depth": 1, "#lens": 2 }[location.hash] ?? 0);
reportHeight();
