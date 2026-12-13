"""Draws the course picture (assets/img/banner.png) from the capstone mission of Lesson 15.1.

The floor is the occupancy grid the robot built, the dotted line is where it drove while exploring, the thick one is its
way from the dock to the table, and the arm is at the joint angles that reach the object. (Furniture heights are
illustrative, and the object is drawn larger than it is so that it can be seen.)

    python assets/img/make_banner.py banner.html          # writes a page; open it at 1280 x 640
    msedge --headless --window-size=1280,640 --force-device-scale-factor=2 --screenshot=banner.png banner.html

TITLE and TAGLINE below are the only text to change to reuse the picture for something else.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TITLE = ("Frames", "to Fetch")
TAGLINE = ("Build a robot that maps a flat,", "plans its way and reaches", "for what it came for.")
FOOT = "An open robotics course · 58 lessons"

W, H = 1280, 640
INK, INK2, BLUE, ORANGE = "#1b1f24", "#4a525c", "#2457d6", "#e07a1f"
AX = ("#d63b3b", "#2e9d4a", "#2f6fd6")
AZ, EL, SCALE = math.radians(-38), math.radians(36), 132.0
LOOK, AT = np.array([5.35, 3.05, 0.35]), np.array([905.0, 330.0])      # this point of the flat goes at this pixel

spec = importlib.util.spec_from_file_location("mission", ROOT / "modules/15-capstone/01-mobile-manipulator/sim/mission_sim.py")
M = importlib.util.module_from_spec(spec)
sys.modules["mission"] = M
spec.loader.exec_module(M)

ca, sa, ce, se = math.cos(AZ), math.sin(AZ), math.cos(EL), math.sin(EL)


def view(p):
    """World point to (right, up, towards the viewer)."""
    x, y, z = np.asarray(p, float) - LOOK
    r, d = x * ca + y * sa, -x * sa + y * ca
    return r, d * se + z * ce, -d * ce + z * se


def px(p):
    r, u, _ = view(p)
    return AT[0] + SCALE * r, AT[1] - SCALE * u


def depth(p):
    return view(p)[2]


def pts(ps):
    return " ".join(f"{a:.1f},{b:.1f}" for a, b in (px(p) for p in ps))


def poly(ps, fill, extra=""):
    return f'<polygon points="{pts(ps)}" fill="{fill}" {extra}/>'


def line(ps, col, w, extra=""):
    return f'<polyline points="{pts(ps)}" fill="none" stroke="{col}" stroke-width="{w}" stroke-linejoin="round" stroke-linecap="round" {extra}/>'


def shade(hexcol, k):
    c = [int(hexcol[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{max(0, min(255, round(v * k))):02x}" for v in c)


def box(x0, y0, x1, y1, h, col, z0=0.0):
    """The faces of a box that this view can see: top, front (-y) and left (-x)."""
    t = [(x0, y0, h), (x1, y0, h), (x1, y1, h), (x0, y1, h)]
    face = lambda ps, c: poly(ps, c, f'stroke="{c}" stroke-width="1"')             # the stroke closes hairline gaps
    out = [face([(x0, y0, z0), (x0, y1, z0), (x0, y1, h), (x0, y0, h)], shade(col, 0.72)),
           face([(x0, y0, z0), (x1, y0, z0), (x1, y0, h), (x0, y0, h)], shade(col, 0.86)), face(t, col)]
    return "".join(out)


def cylinder(c, r, z0, z1, col, n=48):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    ring = lambda z: [(c[0] + r * math.cos(t), c[1] + r * math.sin(t), z) for t in a]
    lo, hi = ring(z0), ring(z1)
    k0, k1 = min(range(n), key=lambda i: px(lo[i])[0]), max(range(n), key=lambda i: px(lo[i])[0])
    front = [i % n for i in range(k0, k0 + (k1 - k0) % n + 1)]
    if np.mean([px(lo[i])[1] for i in front]) < px((c[0], c[1], z0))[1]:
        front = [i % n for i in range(k1, k1 + (k0 - k1) % n + 1)]
    side = [lo[i] for i in front] + [hi[i] for i in reversed(front)]
    return poly(side, shade(col, 0.74)) + poly(hi, col)


def triad(T, size, w, name="", dx=8, dy=4, anchor="start"):
    o = T[:3, 3]
    s = "".join(line([o, o + size * T[:3, k]], AX[k], w) for k in (1, 0, 2))
    s += f'<circle cx="{px(o)[0]:.1f}" cy="{px(o)[1]:.1f}" r="{w * 0.9:.1f}" fill="{INK}"/>'
    return s + (label(o, name, dx, dy, anchor) if name else "")


def label(p, name, dx, dy, anchor="start"):
    x, y = px(p)
    return f'<text class="fr" x="{x + dx:.1f}" y="{y + dy:.1f}" text-anchor="{anchor}">{name}</text>'


def scene():
    m = M.Mission(0, record=True).run()
    assert m.ok
    s = []
    # the map the robot built: 10 cm tiles, lighter where it is sure the floor is free
    L = m.L.reshape(60, 2, 80, 2)
    occ, free = (L > 0.6).any(axis=(1, 3)), (L < -0.3).all(axis=(1, 3))
    s.append(poly([(0, 0, -0.14), (8, 0, -0.14), (8, 0, 0), (0, 0, 0)], "#b9c2cf") + poly([(0, 0, -0.14), (0, 6, -0.14), (0, 6, 0), (0, 0, 0)], "#a3adbc"))
    s.append(poly([(0, 0, 0), (8, 0, 0), (8, 6, 0), (0, 6, 0)], "#c3cbd6"))
    for j in range(60):
        for i in range(80):
            if free[j, i] and not occ[j, i]:
                x, y = i * 0.1, j * 0.1
                s.append(poly([(x, y, 0), (x + 0.1, y, 0), (x + 0.1, y + 0.1, 0), (x, y + 0.1, 0)], "#ffffff", 'stroke="#dde3ec" stroke-width=".7"'))
    tr = [(f["truth"], f["phase"]) for f in m.frames]
    s.append(line([(p[0], p[1], 0.005) for p, ph in tr if ph == "explore"], BLUE, 3, 'opacity=".5" stroke-dasharray="1 8"'))
    fetch = [(p[0], p[1], 0.005) for p, ph in tr if ph in ("fetch", "look")]
    s.append(line(fetch, ORANGE, 8))
    dock = fetch[0]
    s.append(f'<ellipse cx="{px(dock)[0]:.1f}" cy="{px(dock)[1]:.1f}" rx="{0.2 * SCALE:.1f}" ry="{0.2 * SCALE * se:.1f}" fill="none" stroke="{ORANGE}" stroke-width="4"/>')

    dock_at = len(s)

    # everything that stands up, drawn from the back to the front
    solid = []
    hh = {"shelf": 0.85, "sofa": 0.38, "crate": 0.42, "table": M.TABLE_H, "cabinet": 0.7, "bench": 0.42}
    col = {"shelf": "#cfd6e0", "sofa": "#cfd6e0", "crate": "#cfd6e0", "table": "#f0c98b", "cabinet": "#cfd6e0", "bench": "#cfd6e0"}
    for n, (x0, y0, x1, y1) in M.BOXES.items():
        solid.append((depth(((x0 + x1) / 2, (y0 + y1) / 2, 0)), box(x0, y0, x1, y1, hh[n], col[n])))
    wt, wh = 0.05, 0.5
    walls = [(0, 6, 8, 6), (8, 0, 8, 6), (4, 0, 4, 1), (4, 2, 4, 4), (4, 5, 4, 6)]          # the two near walls are left out
    for x0, y0, x1, y1 in walls:
        n = int(round(math.hypot(x1 - x0, y1 - y0) / 0.5))
        for k in range(n):
            a, b = (x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n), (x0 + (x1 - x0) * (k + 1) / n, y0 + (y1 - y0) * (k + 1) / n)
            solid.append((depth(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, 0)),
                          box(min(a[0], b[0]) - wt * (x0 == x1), min(a[1], b[1]) - wt * (y0 == y1), max(a[0], b[0]) + wt * (x0 == x1),
                              max(a[1], b[1]) + wt * (y0 == y1), wh, "#3a4658")))
    solid.sort(key=lambda t: t[0])
    Tb = M.base_matrix(m.truth)
    rob_d = depth((m.truth[0], m.truth[1], 0))
    s += [g for d, g in solid if d <= rob_d]
    s.append(robot(m, Tb))
    s += [g for d, g in solid if d > rob_d]
    # the frame the mission starts from
    T = np.eye(4)
    T[:3, 3] = (*M.DOCK[:2], 0.0)
    s.insert(dock_at, triad(T, 0.55, 6, "dock", 12, 32))
    return "".join(s)


def robot(m, Tb):
    s = []
    P = lambda p: (Tb @ np.append(p, 1.0))[:3]
    c = m.truth
    s.append(f'<ellipse cx="{px((c[0], c[1], 0))[0]:.1f}" cy="{px((c[0], c[1], 0))[1]:.1f}" rx="{0.25 * SCALE:.1f}" ry="{0.25 * SCALE * se:.1f}" fill="#1b1f24" opacity=".18"/>')
    s.append(cylinder(c, 0.2, 0.05, 0.3, "#f7f9fc") + cylinder(c, 0.17, 0.3, 0.36, "#5b87ea"))
    obj = m.obj
    cam = P(M.CAM_XYZ)
    s.append(line([P((-0.05, 0, 0.36)), cam], "#3a4658", 8))
    # what the camera sees: its view down onto the object
    f = [obj + np.array(d) for d in ((-0.16, -0.16, 0.0), (0.16, -0.16, 0.0), (0.16, 0.16, 0.0), (-0.16, 0.16, 0.0))]
    s.append(poly([cam, f[0], f[1], f[2]], BLUE, 'opacity=".10"') + poly([cam, f[0], f[3], f[2]], BLUE, 'opacity=".10"'))
    # the object, then the arm reaching it
    s.append(f'<ellipse cx="{px((obj[0], obj[1], M.TABLE_H))[0]:.1f}" cy="{px((obj[0], obj[1], M.TABLE_H))[1]:.1f}" rx="13" ry="8" fill="#1b1f24" opacity=".2"/>')
    q1, q2, q3 = m.q
    A = np.array(M.ARM_XYZ)
    d = np.array([math.cos(q1), math.sin(q1), 0])
    e = A + M.L1 * (math.cos(q2) * d + np.array([0, 0, math.sin(q2)]))
    g = e + M.L2 * (math.cos(q2 + q3) * d + np.array([0, 0, math.sin(q2 + q3)]))
    J = [P(A), P(e), P(g)]
    s.append(line([P((0.15, 0, 0.33)), J[0]], "#3a4658", 15))
    s.append(line(J, INK, 17) + line(J, "#f2a541", 12))
    for p in J[:2]:
        s.append(f'<circle cx="{px(p)[0]:.1f}" cy="{px(p)[1]:.1f}" r="9.5" fill="#fff" stroke="{INK}" stroke-width="3"/>')
    # two fingers around the object (drawn larger than life, so it can be seen)
    side = np.array([-math.sin(q1), math.cos(q1), 0.0]) * 0.085
    tip = A + (g - A) + 0.07 * d
    finger = lambda k: line([P(g - 0.05 * d), P(g - 0.02 * d + k * side), P(tip + k * side)], INK, 7)
    s.append(finger(1) + cylinder(obj, 0.07, M.TABLE_H, M.TABLE_H + 0.2, "#e5484d") + finger(-1))
    x, y = px(cam)
    s.append(f'<rect x="{x - 15:.1f}" y="{y - 10:.1f}" width="30" height="20" rx="5" fill="{INK}"/><circle cx="{x + 5:.1f}" cy="{y:.1f}" r="5" fill="#8fb2ff"/>')
    s.append(label(J[2], "gripper", 26, -18))
    s.append(label(P((0, 0, 0)), "base_link", -34, 26, "end"))
    s.append(label(cam, "camera", -22, 5, "end"))
    return "".join(s)


def page():
    title = "".join(f"<tspan x='64' dy='{0 if i == 0 else 104}'>{t}</tspan>" for i, t in enumerate(TITLE))
    tag = "".join(f"<tspan x='68' dy='{0 if i == 0 else 34}'>{t}</tspan>" for i, t in enumerate(TAGLINE))
    return f"""<!doctype html><meta charset="utf-8"><style>
html,body{{margin:0;background:#eef2f8}} svg{{display:block}}
text{{font-family:"Segoe UI Variable Display","Segoe UI",system-ui,sans-serif}}
.t{{font-weight:700;font-size:112px;letter-spacing:-4px;fill:{INK}}} .g{{font-size:25px;fill:{INK2}}} .f{{font-size:19px;font-weight:600;fill:{BLUE}}}
.fr{{font-family:"Cascadia Code",Consolas,monospace;font-size:17px;fill:{INK};paint-order:stroke;stroke:#fff;stroke-width:5px;stroke-linejoin:round}}
</style><svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">
<defs><filter id="soft" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="34"/></filter></defs>
<rect width="{W}" height="{H}" fill="#eef2f8"/>{scene()}
<g fill="#eef2f8" filter="url(#soft)"><rect x="-200" y="40" width="705" height="440"/><rect x="-200" y="40" width="580" height="800"/></g>
<text class="t" y="212">{title}</text><text class="g" y="384">{tag}</text><text class="f" x="68" y="560">{FOOT}</text>
</svg>"""


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "banner.html")
    out.write_text(page(), encoding="utf-8")
    print(f"wrote {out}")
