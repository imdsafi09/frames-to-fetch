// A small 3D canvas renderer for the course tools: perspective camera orbiting a
// target (world z is up), depth-sorted lines/arrows/faces, frames, boxes and arcs.
// No WebGL and no dependencies: the scene is a handful of primitives, so painter's
// sorting is enough, and the code stays readable for students.
//
//   const s = new Stage3D(canvas, { yaw: deg(35), pitch: deg(25), dist: 6 });
//   s.onDraw = (s) => { s.grid(); s.frame(R, [0, 0, 0], { label: "B" }); };
//   s.onDrag = (dx, dy) => { ...rotate something... ; return true; } // optional: claim drags

import { add, sub, scale, dot, cross, normalize, apply, col } from "./so3.js";

export const C3 = {
  x: "#d63b3b",
  y: "#2e9d4a",
  z: "#2f6fd6",
  ink: "#1b1f24",
  ink2: "#4a525c",
  ink3: "#9aa2ad",
  grid: "#e6e9ee",
  gridAxis: "#c9ced6",
};
const AXIS_COLORS = [C3.x, C3.y, C3.z];

export class Stage3D {
  constructor(canvas, { yaw = 0.6, pitch = 0.45, dist = 6, target = [0, 0, 0], fov = 0.9 } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    Object.assign(this, { yaw, pitch, dist, target: [...target], fov });
    this.onDraw = null;
    this.onDrag = null; // (dx, dy, event) => boolean; return true to consume the drag
    this._items = [];
    this._overlay = [];
    this._queued = false;
    new ResizeObserver(() => this._resize()).observe(canvas);
    this._resize();
    this._bindPointer();
  }

  // ------------------------------------------------------------------ camera
  camera() {
    const cp = Math.cos(this.pitch);
    const eye = add(this.target, scale([cp * Math.cos(this.yaw), cp * Math.sin(this.yaw), Math.sin(this.pitch)], this.dist));
    const forward = normalize(sub(this.target, eye));
    const right = normalize(cross(forward, [0, 0, 1]));
    const up = cross(right, forward);
    return { eye, forward, right, up };
  }

  /** World point → [sx, sy, depth]. depth ≤ 0 means behind the camera. */
  project(p) {
    const { eye, forward, right, up } = this._cam;
    const d = sub(p, eye);
    const z = dot(d, forward);
    const f = (Math.min(this.w, this.h) / 2) / Math.tan(this.fov / 2);
    return [this.w / 2 + (f * dot(d, right)) / z, this.h / 2 - (f * dot(d, up)) / z, z];
  }

  // ------------------------------------------------------------------ frame loop
  draw() {
    if (this._queued) return;
    this._queued = true;
    requestAnimationFrame(() => {
      this._queued = false;
      this._render();
    });
  }

  _render() {
    const { ctx } = this;
    this._cam = this.camera();
    this._items = [];
    this._overlay = [];
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, this.w, this.h);
    this.onDraw?.(this);
    this._items.sort((a, b) => b.z - a.z); // far first
    for (const it of this._items) it.fn(ctx);
    for (const fn of this._overlay) fn(ctx);
  }

  _resize() {
    const r = this.canvas.getBoundingClientRect();
    this.dpr = window.devicePixelRatio || 1;
    this.w = Math.max(1, r.width);
    this.h = Math.max(1, r.height);
    this.canvas.width = Math.round(this.w * this.dpr);
    this.canvas.height = Math.round(this.h * this.dpr);
    this.draw();
  }

  // ------------------------------------------------------------------ primitives
  /** Ground grid on the z = 0 plane (drawn behind everything). */
  grid({ size = 3, step = 0.5, z = 0 } = {}) {
    const { ctx } = this;
    ctx.save();
    ctx.lineWidth = 1;
    for (let v = -size; v <= size + 1e-9; v += step) {
      const axis = Math.abs(v) < 1e-9;
      ctx.strokeStyle = axis ? C3.gridAxis : C3.grid;
      for (const [a, b] of [[[v, -size, z], [v, size, z]], [[-size, v, z], [size, v, z]]]) {
        const pa = this.project(a), pb = this.project(b);
        if (pa[2] <= 0.05 || pb[2] <= 0.05) continue;
        ctx.beginPath();
        ctx.moveTo(pa[0], pa[1]);
        ctx.lineTo(pb[0], pb[1]);
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  line(a, b, { color = C3.ink, width = 1.5, dash = null, alpha = 1, z = null } = {}) {
    const pa = this.project(a), pb = this.project(b);
    if (pa[2] <= 0.05 || pb[2] <= 0.05) return;
    this._items.push({
      z: z ?? (pa[2] + pb[2]) / 2,
      fn: (ctx) => {
        ctx.save();
        ctx.globalAlpha = alpha;
        ctx.strokeStyle = color;
        ctx.lineWidth = width;
        ctx.lineCap = "round";
        if (dash) ctx.setLineDash(dash);
        ctx.beginPath();
        ctx.moveTo(pa[0], pa[1]);
        ctx.lineTo(pb[0], pb[1]);
        ctx.stroke();
        ctx.restore();
      },
    });
  }

  /** Polyline through 3D points (each segment depth-sorted on its own). */
  path(pts, opts = {}) {
    for (let i = 1; i < pts.length; i++) this.line(pts[i - 1], pts[i], opts);
  }

  arrow(a, b, { color = C3.ink, width = 2.5, head = 11, alpha = 1, dash = null } = {}) {
    const pa = this.project(a), pb = this.project(b);
    if (pa[2] <= 0.05 || pb[2] <= 0.05) return;
    const ang = Math.atan2(pb[1] - pa[1], pb[0] - pa[0]);
    const len = Math.hypot(pb[0] - pa[0], pb[1] - pa[1]);
    const h = Math.min(head, len * 0.5);
    this._items.push({
      z: (pa[2] + pb[2]) / 2,
      fn: (ctx) => {
        ctx.save();
        ctx.globalAlpha = alpha;
        ctx.strokeStyle = color;
        ctx.fillStyle = color;
        ctx.lineWidth = width;
        ctx.lineCap = "round";
        if (dash) ctx.setLineDash(dash);
        ctx.beginPath();
        ctx.moveTo(pa[0], pa[1]);
        ctx.lineTo(pb[0] - Math.cos(ang) * h * 0.7, pb[1] - Math.sin(ang) * h * 0.7);
        ctx.stroke();
        if (len > 2) {
          ctx.setLineDash([]);
          ctx.beginPath();
          ctx.moveTo(pb[0], pb[1]);
          ctx.lineTo(pb[0] - h * Math.cos(ang - 0.4), pb[1] - h * Math.sin(ang - 0.4));
          ctx.lineTo(pb[0] - h * Math.cos(ang + 0.4), pb[1] - h * Math.sin(ang + 0.4));
          ctx.closePath();
          ctx.fill();
        }
        ctx.restore();
      },
    });
  }

  /** Filled polygon (a face). Optional back-face culling using its normal. */
  poly(pts, { fill = "rgba(0,0,0,.1)", stroke = null, width = 1, alpha = 1, normal = null, shade = true } = {}) {
    if (normal && dot(normal, this._cam.forward) > 0) return; // facing away
    const ps = pts.map((p) => this.project(p));
    if (ps.some((p) => p[2] <= 0.05)) return;
    const z = ps.reduce((a, p) => a + p[2], 0) / ps.length;
    let light = 1;
    if (normal && shade) light = 0.72 + 0.28 * Math.abs(dot(normal, this._cam.forward));
    this._items.push({
      z,
      fn: (ctx) => {
        ctx.save();
        ctx.globalAlpha = alpha;
        ctx.beginPath();
        ps.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])));
        ctx.closePath();
        ctx.fillStyle = fill;
        ctx.fill();
        if (light < 1) {
          ctx.fillStyle = `rgba(0,0,0,${(1 - light) * 0.6})`;
          ctx.fill();
        }
        if (stroke) {
          ctx.strokeStyle = stroke;
          ctx.lineWidth = width;
          ctx.stroke();
        }
        ctx.restore();
      },
    });
  }

  dot(p, { r = 5, color = C3.ink, stroke = null, alpha = 1, overlay = false } = {}) {
    const ps = this.project(p);
    if (ps[2] <= 0.05) return;
    const fn = (ctx) => {
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(ps[0], ps[1], r, 0, Math.PI * 2);
      ctx.fill();
      if (stroke) {
        ctx.strokeStyle = stroke;
        ctx.lineWidth = 2;
        ctx.stroke();
      }
      ctx.restore();
    };
    overlay ? this._overlay.push(fn) : this._items.push({ z: ps[2] - 1e-3, fn });
  }

  /** Text is always drawn on top. */
  text(p, str, { color = C3.ink, font = "600 13px system-ui, sans-serif", align = "center", offset = [0, 0], bg = null, alpha = 1 } = {}) {
    const ps = this.project(p);
    if (ps[2] <= 0.05) return;
    this._overlay.push((ctx) => {
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.font = font;
      ctx.textAlign = align;
      ctx.textBaseline = "middle";
      const x = ps[0] + offset[0], y = ps[1] + offset[1];
      if (bg) {
        const w = ctx.measureText(str).width + 8;
        const left = align === "center" ? x - w / 2 : align === "right" ? x - w + 4 : x - 4;
        ctx.fillStyle = bg;
        ctx.beginPath();
        ctx.roundRect(left, y - 9, w, 18, 4);
        ctx.fill();
      }
      ctx.fillStyle = color;
      ctx.fillText(str, x, y);
      ctx.restore();
    });
  }

  /** "x" with a small subscript (e.g. x_B), drawn on top, centred on world point p. */
  subLabel(p, main, sub, color = C3.ink, alpha = 1) {
    const ps = this.project(p);
    if (ps[2] <= 0.05) return;
    this._overlay.push((ctx) => {
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.fillStyle = color;
      ctx.textBaseline = "middle";
      ctx.textAlign = "left";
      ctx.font = "600 14px system-ui, sans-serif";
      const wm = ctx.measureText(main).width;
      ctx.font = "600 10px system-ui, sans-serif";
      const ws = sub ? ctx.measureText(sub).width : 0;
      const left = ps[0] - (wm + ws) / 2;
      ctx.font = "600 14px system-ui, sans-serif";
      ctx.fillText(main, left, ps[1]);
      if (sub) {
        ctx.font = "600 10px system-ui, sans-serif";
        ctx.fillText(sub, left + wm + 1, ps[1] + 5);
      }
      ctx.restore();
    });
  }

  /** Coordinate frame with orientation R at origin o: x red, y green, z blue. */
  frame(R, o = [0, 0, 0], { size = 1, label = "", alpha = 1, width = 3, dash = null, axisLabels = true, labelColor = C3.ink } = {}) {
    for (let j = 0; j < 3; j++) {
      const tip = add(o, scale(col(R, j), size));
      this.arrow(o, tip, { color: AXIS_COLORS[j], width, alpha, dash });
      if (axisLabels) this.subLabel(add(o, scale(col(R, j), size * 1.14)), "xyz"[j], label, AXIS_COLORS[j], alpha);
    }
    this.dot(o, { r: 3.5, color: labelColor, alpha });
    if (label) {
      const back = add(o, scale(add(add(col(R, 0), col(R, 1)), col(R, 2)), -0.13 * size));
      this.text(back, `{${label}}`, { color: labelColor, alpha, font: "600 13px system-ui, sans-serif" });
    }
  }

  /**
   * A box (dimensions d = [lx, ly, lz]) with orientation R and centre o.
   * Faces are tinted by the body axis they face (+x red, +y green, +z blue).
   */
  box(R, o = [0, 0, 0], d = [1.2, 0.7, 0.25], { alpha = 0.92, ghost = false, tint = null } = {}) {
    const h = d.map((v) => v / 2);
    const corner = (sx, sy, sz) => add(o, apply(R, [sx * h[0], sy * h[1], sz * h[2]]));
    const faces = [
      { n: [1, 0, 0], c: [[1, -1, -1], [1, 1, -1], [1, 1, 1], [1, -1, 1]], color: "#f3c9c9" },
      { n: [-1, 0, 0], c: [[-1, -1, -1], [-1, -1, 1], [-1, 1, 1], [-1, 1, -1]], color: "#e8eaee" },
      { n: [0, 1, 0], c: [[-1, 1, -1], [-1, 1, 1], [1, 1, 1], [1, 1, -1]], color: "#cfe9d5" },
      { n: [0, -1, 0], c: [[-1, -1, -1], [1, -1, -1], [1, -1, 1], [-1, -1, 1]], color: "#e8eaee" },
      { n: [0, 0, 1], c: [[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], color: "#cfdcf5" },
      { n: [0, 0, -1], c: [[-1, -1, -1], [-1, 1, -1], [1, 1, -1], [1, -1, -1]], color: "#e8eaee" },
    ];
    for (const f of faces) {
      this.poly(f.c.map((c) => corner(...c)), {
        normal: apply(R, f.n),
        fill: tint ?? f.color,
        stroke: ghost ? "rgba(74,82,92,.5)" : "rgba(74,82,92,.55)",
        alpha: ghost ? 0.25 : alpha,
      });
    }
  }

  /** Arc of radius r around unit `axis` through centre c, starting at unit vector `from` ⟂ axis. */
  arc(c, axis, from, angle, { r = 0.5, color = C3.ink2, width = 2, n = 40, arrowHead = true, dash = null } = {}) {
    axis = normalize(axis);
    from = normalize(from);
    const perp = cross(axis, from);
    const pts = [];
    for (let i = 0; i <= n; i++) {
      const t = (angle * i) / n;
      pts.push(add(c, add(scale(from, r * Math.cos(t)), scale(perp, r * Math.sin(t)))));
    }
    if (pts.length > 2 && arrowHead && Math.abs(angle) > 0.15) {
      this.path(pts.slice(0, -2), { color, width, dash });
      this.arrow(pts[pts.length - 3], pts[pts.length - 1], { color, width, head: 9 });
    } else this.path(pts, { color, width, dash });
  }

  // ------------------------------------------------------------------ interaction
  _bindPointer() {
    const c = this.canvas;
    c.style.touchAction = "none";
    let last = null;
    c.addEventListener("pointerdown", (e) => {
      c.setPointerCapture(e.pointerId);
      last = [e.clientX, e.clientY];
      c.style.cursor = "grabbing";
    });
    c.addEventListener("pointermove", (e) => {
      if (!last) return;
      const dx = e.clientX - last[0], dy = e.clientY - last[1];
      last = [e.clientX, e.clientY];
      const orbit = e.shiftKey || e.button === 2 || e.buttons === 2 || !this.onDrag?.(dx, dy, e);
      if (orbit) {
        this.yaw -= dx * 0.008;
        this.pitch = Math.max(-1.5, Math.min(1.5, this.pitch + dy * 0.008));
      }
      this.draw();
    });
    const end = () => {
      last = null;
      c.style.cursor = "grab";
    };
    c.addEventListener("pointerup", end);
    c.addEventListener("pointercancel", end);
    c.addEventListener("contextmenu", (e) => e.preventDefault());
    c.style.cursor = "grab";
    c.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        this.dist = Math.max(1.5, Math.min(30, this.dist * Math.exp(e.deltaY * 0.001)));
        this.draw();
      },
      { passive: false },
    );
  }
}

