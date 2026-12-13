// A 2D canvas in world coordinates (metres, y up), with grid, frames, arrows,
// draggable handles, pan (drag the background) and zoom (wheel / pinch).
//
//   const stage = new Stage(canvas, { scale: 80, center: [1, 0.5] });
//   stage.onDraw = (s) => { s.grid(); s.frame(T, { label: "B" }); };
//   stage.addHandle({ get: () => p, set: (q) => { p = q; update(); } });

import { apply, applyDir } from "./se2.js";

export const COLORS = {
  x: "#d63b3b",
  y: "#2e9d4a",
  z: "#2f6fd6",
  ink: "#1b1f24",
  ink2: "#4a525c",
  ink3: "#9aa2ad",
  grid: "#eef0f3",
  gridMajor: "#dfe3e8",
  accent: "#2457d6",
  point: "#8b3fd1",
};

export class Stage {
  constructor(canvas, { scale = 80, center = [0, 0], minScale = 15, maxScale = 600, pan = true } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.scale = scale; // pixels per metre
    this.center = [...center]; // world point shown at the canvas centre
    this.minScale = minScale;
    this.maxScale = maxScale;
    this.panEnabled = pan;
    this.handles = [];
    this.onDraw = null;
    this._drag = null;
    this._hover = null;
    this._queued = false;

    new ResizeObserver(() => this._resize()).observe(canvas);
    this._resize();
    this._bindPointer();
  }

  // ------------------------------------------------------------ coordinates
  toScreen([x, y]) {
    return [this.w / 2 + (x - this.center[0]) * this.scale, this.h / 2 - (y - this.center[1]) * this.scale];
  }
  toWorld([sx, sy]) {
    return [(sx - this.w / 2) / this.scale + this.center[0], -(sy - this.h / 2) / this.scale + this.center[1]];
  }

  // ------------------------------------------------------------ redraw
  draw() {
    if (this._queued) return;
    this._queued = true;
    requestAnimationFrame(() => {
      this._queued = false;
      const { ctx } = this;
      ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
      ctx.clearRect(0, 0, this.w, this.h);
      this.onDraw?.(this);
      this._drawHandles();
    });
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

  // ------------------------------------------------------------ primitives
  grid({ minor = 0.25, major = 1, labels = true } = {}) {
    const { ctx } = this;
    const [x0, y1] = this.toWorld([0, 0]);
    const [x1, y0] = this.toWorld([this.w, this.h]);
    // Thin out grid lines when zoomed far out.
    while (minor * this.scale < 9) minor *= 2;
    while (major * this.scale < 45) major *= 2;

    const lines = (step, color) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let x = Math.ceil(x0 / step) * step; x <= x1; x += step) {
        const [sx] = this.toScreen([x, 0]);
        ctx.moveTo(Math.round(sx) + 0.5, 0);
        ctx.lineTo(Math.round(sx) + 0.5, this.h);
      }
      for (let y = Math.ceil(y0 / step) * step; y <= y1; y += step) {
        const [, sy] = this.toScreen([0, y]);
        ctx.moveTo(0, Math.round(sy) + 0.5);
        ctx.lineTo(this.w, Math.round(sy) + 0.5);
      }
      ctx.stroke();
    };
    lines(minor, COLORS.grid);
    lines(major, COLORS.gridMajor);

    if (labels) {
      ctx.fillStyle = COLORS.ink3;
      ctx.font = "11px system-ui, sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      for (let x = Math.ceil(x0 / major) * major; x <= x1; x += major) {
        if (Math.abs(x) < 1e-9) continue;
        const [sx] = this.toScreen([x, 0]);
        ctx.fillText(fmtTick(x), sx + 3, this.h - 15);
      }
      for (let y = Math.ceil(y0 / major) * major; y <= y1; y += major) {
        if (Math.abs(y) < 1e-9) continue;
        const [, sy] = this.toScreen([0, y]);
        ctx.fillText(fmtTick(y), 4, sy + 3);
      }
    }
  }

  line(a, b, { color = COLORS.ink, width = 1.5, dash = null, alpha = 1 } = {}) {
    const { ctx } = this;
    const [ax, ay] = this.toScreen(a);
    const [bx, by] = this.toScreen(b);
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    if (dash) ctx.setLineDash(dash);
    ctx.beginPath();
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx, by);
    ctx.stroke();
    ctx.restore();
  }

  arrow(a, b, { color = COLORS.ink, width = 2, head = 10, dash = null, alpha = 1 } = {}) {
    const { ctx } = this;
    const [ax, ay] = this.toScreen(a);
    const [bx, by] = this.toScreen(b);
    const ang = Math.atan2(by - ay, bx - ax);
    const len = Math.hypot(bx - ax, by - ay);
    if (len < 1) return;
    const h = Math.min(head, len * 0.45);
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = width;
    ctx.lineCap = "round";
    if (dash) ctx.setLineDash(dash);
    ctx.beginPath();
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx - Math.cos(ang) * h * 0.8, by - Math.sin(ang) * h * 0.8);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.moveTo(bx, by);
    ctx.lineTo(bx - h * Math.cos(ang - 0.38), by - h * Math.sin(ang - 0.38));
    ctx.lineTo(bx - h * Math.cos(ang + 0.38), by - h * Math.sin(ang + 0.38));
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  /** Draw a coordinate frame: x axis red, y axis green, origin dot, label. */
  frame(T, { label = "", size = 0.8, alpha = 1, width = 2.5, dash = null, labelColor = COLORS.ink, axisLabels = true } = {}) {
    const o = apply(T, [0, 0]);
    const ex = applyDir(T, [size, 0]);
    const ey = applyDir(T, [0, size]);
    const px = [o[0] + ex[0], o[1] + ex[1]];
    const py = [o[0] + ey[0], o[1] + ey[1]];
    this.arrow(o, px, { color: COLORS.x, width, alpha, dash });
    this.arrow(o, py, { color: COLORS.y, width, alpha, dash });
    this.dot(o, { r: 3.5, color: labelColor, alpha });

    const { ctx } = this;
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.font = "600 13px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    if (axisLabels) {
      const lx = this.toScreen([o[0] + ex[0] * 1.17, o[1] + ex[1] * 1.17]);
      const ly = this.toScreen([o[0] + ey[0] * 1.17, o[1] + ey[1] * 1.17]);
      drawSub(ctx, "x", label, lx, COLORS.x);
      drawSub(ctx, "y", label, ly, COLORS.y);
    }
    if (label) {
      // Label sits opposite both axes, so it never collides with them.
      const d = 0.22;
      const back = [o[0] - (ex[0] + ey[0]) / size * d, o[1] - (ex[1] + ey[1]) / size * d];
      ctx.fillStyle = labelColor;
      ctx.font = "600 14px system-ui, sans-serif";
      ctx.fillText(`{${label}}`, ...this.toScreen(back));
    }
    ctx.restore();
  }

  dot(p, { r = 5, color = COLORS.ink, stroke = null, alpha = 1 } = {}) {
    const { ctx } = this;
    const [sx, sy] = this.toScreen(p);
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(sx, sy, r, 0, Math.PI * 2);
    ctx.fill();
    if (stroke) {
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 2;
      ctx.stroke();
    }
    ctx.restore();
  }

  text(p, str, { color = COLORS.ink, font = "13px system-ui, sans-serif", align = "left", baseline = "middle", offset = [0, 0], bg = null, alpha = 1 } = {}) {
    const { ctx } = this;
    const [sx, sy] = this.toScreen(p);
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.font = font;
    ctx.textAlign = align;
    ctx.textBaseline = baseline;
    const x = sx + offset[0], y = sy + offset[1];
    if (bg) {
      const m = ctx.measureText(str);
      const w = m.width + 8, h = 18;
      const left = align === "center" ? x - w / 2 : align === "right" ? x - w + 4 : x - 4;
      ctx.fillStyle = bg;
      ctx.beginPath();
      ctx.roundRect(left, y - h / 2, w, h, 4);
      ctx.fill();
    }
    ctx.fillStyle = color;
    ctx.fillText(str, x, y);
    ctx.restore();
  }

  /** Closed or open polygon given in world coordinates. */
  poly(pts, { stroke = COLORS.ink, fill = null, width = 1.5, closed = true, alpha = 1, dash = null } = {}) {
    if (!pts.length) return;
    const { ctx } = this;
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.beginPath();
    pts.forEach((p, i) => {
      const [sx, sy] = this.toScreen(p);
      i ? ctx.lineTo(sx, sy) : ctx.moveTo(sx, sy);
    });
    if (closed) ctx.closePath();
    if (fill) {
      ctx.fillStyle = fill;
      ctx.fill();
    }
    if (stroke) {
      if (dash) ctx.setLineDash(dash);
      ctx.strokeStyle = stroke;
      ctx.lineWidth = width;
      ctx.stroke();
    }
    ctx.restore();
  }

  /** Arc showing an angle at centre c, from angle a0 to a1 (radians, world frame). */
  angleArc(c, a0, a1, { r = 0.35, color = COLORS.ink2, label = "" } = {}) {
    const { ctx } = this;
    const [sx, sy] = this.toScreen(c);
    const rp = r * this.scale;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    // Screen y is flipped, so negate angles.
    ctx.arc(sx, sy, rp, -a0, -a1, a1 > a0);
    ctx.stroke();
    if (label) {
      const am = (a0 + a1) / 2;
      ctx.fillStyle = color;
      ctx.font = "italic 13px system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(label, sx + Math.cos(am) * (rp + 12), sy - Math.sin(am) * (rp + 12));
    }
    ctx.restore();
  }

  // ------------------------------------------------------------ interaction
  /**
   * A draggable point. get() returns its world position; set(p) receives the new one.
   * Optional: radius (px), color, ring (draw as ring), label, visible().
   */
  addHandle(h) {
    this.handles.push({ radius: 9, color: COLORS.accent, ring: false, visible: () => true, ...h });
    this.draw();
    return h;
  }

  _drawHandles() {
    for (const h of this.handles) {
      if (!h.visible()) continue;
      const p = h.get();
      const active = this._drag?.handle === h || this._hover === h;
      const r = h.radius + (active ? 2 : 0);
      if (h.ring) {
        this.dot(p, { r, color: "rgba(255,255,255,.75)", stroke: h.color });
      } else {
        this.dot(p, { r: r + 3, color: hexAlpha(h.color, active ? 0.22 : 0.12) });
        this.dot(p, { r: r - 3, color: h.color });
      }
    }
  }

  _hit(sx, sy) {
    for (let i = this.handles.length - 1; i >= 0; i--) {
      const h = this.handles[i];
      if (!h.visible()) continue;
      const [hx, hy] = this.toScreen(h.get());
      if (Math.hypot(hx - sx, hy - sy) <= h.radius + 7) return h;
    }
    return null;
  }

  _bindPointer() {
    const c = this.canvas;
    c.style.touchAction = "none";
    const pos = (e) => {
      const r = c.getBoundingClientRect();
      return [e.clientX - r.left, e.clientY - r.top];
    };
    const pointers = new Map();

    c.addEventListener("pointerdown", (e) => {
      c.setPointerCapture(e.pointerId);
      pointers.set(e.pointerId, pos(e));
      if (pointers.size === 2) {
        const [a, b] = [...pointers.values()];
        this._drag = { pinch: true, dist: Math.hypot(a[0] - b[0], a[1] - b[1]), scale: this.scale };
        return;
      }
      const [sx, sy] = pos(e);
      const h = this._hit(sx, sy);
      if (h) {
        const hp = this.toScreen(h.get());
        this._drag = { handle: h, off: [hp[0] - sx, hp[1] - sy] };
        h.onStart?.();
      } else if (this.panEnabled) {
        this._drag = { pan: true, start: [sx, sy], center: [...this.center] };
        c.style.cursor = "grabbing";
      }
      this.draw();
    });

    c.addEventListener("pointermove", (e) => {
      const [sx, sy] = pos(e);
      if (pointers.has(e.pointerId)) pointers.set(e.pointerId, [sx, sy]);
      const d = this._drag;
      if (d?.pinch && pointers.size === 2) {
        const [a, b] = [...pointers.values()];
        this.setScale(d.scale * Math.hypot(a[0] - b[0], a[1] - b[1]) / d.dist);
      } else if (d?.handle) {
        d.handle.set(this.toWorld([sx + d.off[0], sy + d.off[1]]));
        this.draw();
      } else if (d?.pan) {
        this.center = [d.center[0] - (sx - d.start[0]) / this.scale, d.center[1] + (sy - d.start[1]) / this.scale];
        this.draw();
      } else {
        const h = this._hit(sx, sy);
        if (h !== this._hover) {
          this._hover = h;
          this.draw();
        }
        c.style.cursor = h ? "grab" : this.panEnabled ? "default" : "default";
      }
    });

    const end = (e) => {
      pointers.delete(e.pointerId);
      this._drag?.handle?.onEnd?.();
      this._drag = null;
      c.style.cursor = "default";
      this.draw();
    };
    c.addEventListener("pointerup", end);
    c.addEventListener("pointercancel", end);

    c.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        const before = this.toWorld(pos(e));
        this.setScale(this.scale * Math.exp(-e.deltaY * 0.0015), false);
        const after = this.toWorld(pos(e));
        this.center[0] += before[0] - after[0];
        this.center[1] += before[1] - after[1];
        this.draw();
      },
      { passive: false },
    );
  }

  setScale(s, redraw = true) {
    this.scale = Math.min(this.maxScale, Math.max(this.minScale, s));
    if (redraw) this.draw();
  }
}

// ------------------------------------------------------------ helpers
/** Draw "x" with a small subscript label, centred on [sx, sy]. */
function drawSub(ctx, main, sub, [sx, sy], color) {
  ctx.save();
  ctx.fillStyle = color;
  ctx.textBaseline = "middle";
  ctx.font = "600 14px system-ui, sans-serif";
  const wm = ctx.measureText(main).width;
  ctx.font = "600 10px system-ui, sans-serif";
  const ws = sub ? ctx.measureText(sub).width : 0;
  const left = sx - (wm + ws) / 2;
  ctx.textAlign = "left";
  ctx.font = "600 14px system-ui, sans-serif";
  ctx.fillText(main, left, sy);
  if (sub) {
    ctx.font = "600 10px system-ui, sans-serif";
    ctx.fillText(sub, left + wm + 1, sy + 5);
  }
  ctx.restore();
}

function fmtTick(v) {
  return Number.isInteger(v) ? `${v}` : v.toFixed(2).replace(/0+$/, "");
}

export function hexAlpha(hex, a) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${a})`;
}
