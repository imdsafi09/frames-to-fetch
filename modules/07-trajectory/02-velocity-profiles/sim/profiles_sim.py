"""Lesson 7.2 simulation: trapezoidal and S-curve velocity profiles, and input shaping.

In five acts:

  1. a 90° joint move within 180 °/s and 400 °/s²: the fastest trapezoid against the fastest cubic and
     quintic that respect the same limits;
  2. what smoothness costs: S-curves with a jerk limit from very high to very low, and the time each takes;
  3. the six-joint move from Lesson 7.1 with synchronised trapezoids, against synchronised quintics;
  4. a springy payload carried 0.2 m: the vibration left behind by a trapezoid, by S-curves (one with its
     jerk phase tuned to the payload's period), and by a trapezoid passed through ZV and ZVD input shapers;
  5. the tuned S-curve and the shapers when the payload's frequency is not what they were designed for.

Usage
-----
    python profiles_sim.py
    python profiles_sim.py --fn 3
    python profiles_sim.py --jmax 400
    python profiles_sim.py --save profiles.gif
    python profiles_sim.py --headless
"""

from __future__ import annotations

import argparse
import sys

import numpy as np


# ----------------------------------------------------------------------------- profiles
def trap_times(d, v, a):
    d = abs(d)
    if d < v * v / a:
        ta = np.sqrt(d / a)
        return ta, 0.0, 2 * ta, a * ta
    ta = v / a
    return ta, d / v - ta, 2 * ta + d / v - ta, v


def trap_eval(delta, v, a, t):
    ta, tc, T, vp = trap_times(delta, v, a)
    aa = vp / ta
    s = np.sign(delta) or 1.0
    d = abs(delta)
    t = np.clip(np.asarray(t, float), 0, T)
    q = np.where(t < ta, 0.5 * aa * t**2, np.where(t < ta + tc, 0.5 * aa * ta**2 + vp * (t - ta), d - 0.5 * aa * (T - t) ** 2))
    qd = np.where(t < ta, aa * t, np.where(t < ta + tc, vp, aa * (T - t)))
    qdd = np.where(t < ta, aa, np.where(t < ta + tc, 0.0, -aa))
    qdd = np.where(t >= T, 0.0, qdd)
    return s * q, s * qd, s * qdd


def scurve_times(delta, v, a, j):
    d = abs(delta)
    if v * j >= a * a:
        Tj, Ta = a / j, a / j + v / a
    else:
        Tj = np.sqrt(v / j); Ta = 2 * Tj
    Tv = d / v - Ta
    if Tv >= 0:
        return Tj, Ta, Tv, 2 * Ta + Tv, v, j * Tj
    vp = (-a * a / j + np.sqrt(a**4 / j**2 + 4 * a * d)) / 2
    if vp * j >= a * a:
        Tj, Ta = a / j, a / j + vp / a
        return Tj, Ta, 0.0, 2 * Ta, vp, a
    Tj = (d / (2 * j)) ** (1 / 3)
    return Tj, 2 * Tj, 0.0, 4 * Tj, j * Tj**2, j * Tj


def scurve_eval(delta, v, a, j, t):
    """(q, q̇, q̈, jerk) arrays at the times t."""
    Tj, Ta, Tv, T, vp, ap = scurve_times(delta, v, a, j)
    jj = ap / Tj
    durs = np.array([Tj, Ta - 2 * Tj, Tj, Tv, Tj, Ta - 2 * Tj, Tj])
    jerks = np.array([jj, 0, -jj, 0, -jj, 0, jj])
    t0 = np.concatenate([[0], np.cumsum(durs)])
    st = np.zeros((8, 3))
    for k in range(7):
        q, v_, a_ = st[k]; u, jk = durs[k], jerks[k]
        st[k + 1] = [q + v_ * u + a_ * u * u / 2 + jk * u**3 / 6, v_ + a_ * u + jk * u * u / 2, a_ + jk * u]
    t = np.clip(np.asarray(t, float), 0, T)
    k = np.clip(np.searchsorted(t0, t, side="right") - 1, 0, 6)
    u = t - t0[k]
    q0, v0, a0 = st[k].T
    jk = jerks[k]
    out = np.array([q0 + v0 * u + a0 * u * u / 2 + jk * u**3 / 6, v0 + a0 * u + jk * u * u / 2, a0 + jk * u, jk])
    out[:, t >= T] = np.array([[abs(delta)], [0], [0], [0]])
    return out * (np.sign(delta) or 1.0)


def tuned_jerk(d, v, a, Tj_want):
    """The jerk limit whose S-curve has jerk phases exactly Tj_want long (bisection: Tj falls as j grows)."""
    lo, hi = 1e-6, 1e9
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if scurve_times(d, v, a, mid)[0] > Tj_want else (lo, mid)
    return np.sqrt(lo * hi)


def quintic_min_T(d, v, a):
    return max(1.875 * abs(d) / v, np.sqrt(10 / np.sqrt(3) * abs(d) / a))


def cubic_min_T(d, v, a):
    return max(1.5 * abs(d) / v, np.sqrt(6 * abs(d) / a))


def zv(wn, z):
    wd = wn * np.sqrt(1 - z * z); K = np.exp(-z * np.pi / np.sqrt(1 - z * z))
    return np.array([1, K]) / (1 + K), np.array([0, np.pi / wd])


def zvd(wn, z):
    wd = wn * np.sqrt(1 - z * z); K = np.exp(-z * np.pi / np.sqrt(1 - z * z))
    return np.array([1, 2 * K, K * K]) / (1 + K) ** 2, np.array([0, np.pi / wd, 2 * np.pi / wd])


def shaped(acc_fn, shaper):
    A, ts = shaper
    return lambda t: sum(a * np.where(t >= ti, acc_fn(np.maximum(t - ti, 0)), 0.0) for a, ti in zip(A, ts))


def payload(acc_fn, t_move, wn, z, t_end, dt=1e-3):
    """ÿ + 2ζωn ẏ + ωn² y = −a(t) by RK4 on a sampled acceleration. Returns (residual peak, t, y)."""
    n = int(round(t_end / dt))
    ah = acc_fn(np.arange(2 * n + 2) * dt / 2)
    s, ys, peak = np.zeros(2), np.zeros(n + 1), 0.0

    def f(ai, s):
        return np.array([s[1], -ai - 2 * z * wn * s[1] - wn * wn * s[0]])

    for i in range(n):
        if i * dt >= t_move - 1e-12:
            peak = max(peak, abs(s[0]))
        k1 = f(ah[2 * i], s); k2 = f(ah[2 * i + 1], s + dt / 2 * k1); k3 = f(ah[2 * i + 1], s + dt / 2 * k2); k4 = f(ah[2 * i + 2], s + dt * k3)
        s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        ys[i + 1] = s[0]
    return max(peak, abs(s[0])), np.arange(n + 1) * dt, ys


# ----------------------------------------------------------------------------- the acts
def run(args):
    default = args.fn == 5.0 and args.jmax == 80.0
    print("Lesson 7.2: trapezoidal and S-curve velocity profiles, and input shaping")
    R = np.radians

    # 1. trapezoid vs polynomials within the same limits
    D, V, A = R(90), R(180), R(400)
    ta, tc, Tt, _ = trap_times(D, V, A)
    Tc, Tq = cubic_min_T(D, V, A), quintic_min_T(D, V, A)
    print("\n1. the fastest 90° move within 180 °/s and 400 °/s²")
    print("   profile      duration   peak v (°/s)   peak a (°/s²)   peak jerk")
    t = np.linspace(0, Tt, 20001)
    q, qd, qdd = trap_eval(D, V, A, t)
    act1 = {"trapezoid": (Tt, np.degrees(np.abs(qd).max()), np.degrees(np.abs(qdd).max()))}
    print(f"   trapezoid    {Tt:.3f} s    {act1['trapezoid'][1]:6.1f}         {act1['trapezoid'][2]:6.1f}          infinite (steps in a)")
    for name, T, kv, ka, kj in (("cubic", Tc, 1.5, 6.0, 12.0), ("quintic", Tq, 1.875, 10 / np.sqrt(3), 60.0)):
        act1[name] = (T, 90 * kv / T, 90 * ka / T**2)
        print(f"   {name:9s}    {T:.3f} s    {90 * kv / T:6.1f}         {90 * ka / T**2:6.1f}          {90 * kj / T**3:7.0f} °/s³")
    print(f"   the trapezoid spends {ta:.2f} s accelerating, {tc:.2f} s cruising and {ta:.2f} s braking: it sits on both limits;")
    print(f"   the quintic touches each limit at only one instant, and takes {100 * (Tq / Tt - 1):.0f} % longer")

    # 2. jerk sweep
    print("\n2. S-curves for the same move: the price of a jerk limit")
    print("   j_max (°/s³)   duration    jerk phase Tj   reaches a_max?   extra time vs trapezoid")
    jerk_rows = []
    for jd in (1e7, 40000, 16000, 8000, 4000, 2000, 1000):
        Tj, Ta, Tv, T, vp, ap = scurve_times(D, V, A, R(jd))
        jerk_rows.append((jd, T, Tj, ap))
        print(f"   {jd:10.0f}     {T:.3f} s     {1000 * Tj:6.1f} ms        {'yes' if ap >= A - 1e-9 else f'no ({np.degrees(ap):.0f})':12s}   {100 * (T / Tt - 1):5.1f} %")
    print("   while the S-curve still reaches a_max and cruises, the jerk phases cost exactly Tj = a/j")

    # 3. six joints synchronised
    deltas = R([120, -45, 80, 170, -30, 200])
    vmax = R([180, 180, 180, 360, 360, 360])
    amax = R([400, 400, 400, 800, 800, 800])
    def sync(deltas, vmax, amax):
        """One unit trapezoid s(t) within V = min v/|Δ|, A = min a/|Δ|; axis i follows Δ_i s(t)."""
        d = np.abs(deltas)
        ta, tc, T, sp = trap_times(1.0, np.min(vmax / d), np.min(amax / d))
        return ta, T, d * sp, d * sp / ta

    own = [trap_times(d, v, a) for d, v, a in zip(deltas, vmax, amax)]
    ta, Ts, vs, as_ = sync(deltas, vmax, amax)
    k = int(np.argmax(np.maximum(vs / vmax, as_ / amax)))
    Tq6 = max(quintic_min_T(d, v, a) for d, v, a in zip(deltas, vmax, amax))
    print("\n3. Lesson 7.1's six-joint move with synchronised trapezoids")
    print("   joint   move    own T     at the common T: cruise v, acceleration (% of limits)")
    for i in range(6):
        print(f"   {i + 1}      {np.degrees(deltas[i]):5.0f}°   {own[i][2]:.3f} s   {100 * vs[i] / vmax[i]:5.1f} %, {100 * as_[i] / amax[i]:5.1f} %")
    print(f"   common duration {Ts:.3f} s (set by joint {k + 1}); synchronised quintics need {Tq6:.3f} s ({100 * (Tq6 / Ts - 1):.0f} % longer)")
    tt = np.linspace(0, Ts, 3001)
    Qs = np.array([trap_eval(d, v, v / ta, tt)[0] / d for d, v in zip(np.abs(deltas) * np.sign(deltas), vs)])
    sync_spread = np.abs(Qs - Qs[0]).max()
    print(f"   every joint's fraction of its move agrees to {sync_spread:.1e} at every instant: a straight line in joint space")
    # when the axes' limits differ, copying the slowest axis's own timing can break another axis's limit
    gd, gv, ga = np.array([1.15, 0.7]), np.array([0.5, 0.25]), np.array([1.5, 1.0])
    go = [trap_times(d, v, a) for d, v, a in zip(gd, gv, ga)]
    ks = int(np.argmax([o[2] for o in go]))
    nv = gd / (go[ks][2] - go[ks][0])
    naive_a = nv / go[ks][0] / ga
    gta, gT, gvs, gas = sync(gd, gv, ga)
    print(f"   a gantry moving (1.15, 0.7) m within X 0.5 m/s, 1.5 m/s² and Y 0.25 m/s, 1.0 m/s²: copying the slower Y axis's")
    print(f"   timing asks X for {100 * naive_a[0]:.0f} % of its acceleration; the scaled unit profile takes {gT:.3f} s instead of {go[ks][2]:.3f} s"
          f" and keeps both within limits ({100 * max(gvs[0] / gv[0], gas[0] / ga[0]):.0f} %, {100 * max(gvs[1] / gv[1], gas[1] / ga[1]):.0f} %)")

    # 4. vibration
    wn, z, dist, vl, al = 2 * np.pi * args.fn, 0.02, 0.2, 0.5, 4.0
    jl = args.jmax
    Tm = trap_times(dist, vl, al)[2]
    acc_t = lambda t: trap_eval(dist, vl, al, t)[2]
    cands = {"trapezoid": (acc_t, Tm)}
    jt = tuned_jerk(dist, vl, al, 1 / args.fn)
    for label, jv in ((f"S-curve, j = {jl:g} m/s³", jl), (f"S-curve, j = {jt:.3g} (Tj = 1 period)", jt)):
        Tsc = scurve_times(dist, vl, al, jv)[3]
        cands[label] = (lambda t, jv=jv: scurve_eval(dist, vl, al, jv, t)[2], Tsc)
    tuned = f"S-curve, j = {jt:.3g} (Tj = 1 period)"
    for nm, sh in (("ZV", zv(wn, z)), ("ZVD", zvd(wn, z))):
        cands[f"trapezoid + {nm} shaper"] = (shaped(acc_t, sh), Tm + sh[1][-1])
    tend = max(T for _, T in cands.values()) + 1.0
    print(f"\n4. a {dist:g} m move within {vl} m/s and {al:g} m/s², carrying a payload on a spring ({args.fn:g} Hz, ζ = {z})")
    print("   command                                move time   jerk phase   residual vibration")
    vib = {}
    for name, (fn, T) in cands.items():
        peak, ts, ys = payload(fn, T, wn, z, tend, dt=2.5e-4)  # fine steps: the shaped commands have corners between grid points
        vib[name] = (T, peak, ts, ys)
        jv = jl if name.endswith("m/s³") else jt
        tj = f"{1000 * scurve_times(dist, vl, al, jv)[0]:5.0f} ms" if name.startswith("S") else "   —    "
        print(f"   {name:37s}  {T:.3f} s     {tj}    {1000 * peak:8.3f} mm")
    print(f"   the shapers add {1000 * zv(wn, z)[1][-1]:.0f} ms (ZV) and {1000 * zvd(wn, z)[1][-1]:.0f} ms (ZVD): half and one full period of the payload")

    # 5. robustness
    print(f"\n5. the tuned S-curve and the shapers, all designed for {args.fn:g} Hz, when the payload really rings at another frequency")
    print("   actual (Hz)   error    trapezoid    tuned S-curve   ZV shaper     ZVD shaper    (residual vibration, mm)")
    errs = [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3]
    rob = {}
    for e in errs:
        wt = wn * (1 + e)
        r = [payload(f, T, wt, z, tend, dt=5e-4)[0] for f, T in (cands["trapezoid"], cands[tuned], cands["trapezoid + ZV shaper"], cands["trapezoid + ZVD shaper"])]
        rob[e] = r
        print(f"   {args.fn * (1 + e):6.2f}      {100 * e:+4.0f} %   {1000 * r[0]:8.3f}     {1000 * r[1]:8.3f}        {1000 * r[2]:8.3f}      {1000 * r[3]:8.3f}")

    if args.headless:
        assert Tt < Tq < Tc + 1e-9 or Tt < Tc < Tq
        assert np.isclose(act1["trapezoid"][1], 180, rtol=1e-3) and np.isclose(act1["trapezoid"][2], 400, rtol=1e-3)
        assert np.isclose(q[-1], D)
        Ts_jerk = [r[1] for r in jerk_rows]
        assert np.all(np.diff(Ts_jerk) >= -1e-12) and np.isclose(Ts_jerk[0], Tt, rtol=1e-4)
        for jd, T, Tj, ap in jerk_rows:
            if ap >= A - 1e-9 and scurve_times(D, V, A, R(jd))[2] > 0:
                assert np.isclose(T, Tt + Tj, rtol=1e-9)
        assert Ts < Tq6 and sync_spread < 1e-9
        assert naive_a[0] > 1.0 and np.all(gvs <= gv + 1e-12) and np.all(gas <= ga + 1e-12) and gT >= go[ks][2]
        assert np.all(vs <= vmax + 1e-12) and np.all(as_ <= amax + 1e-12)
        p = {n: v[1] for n, v in vib.items()}
        assert p["trapezoid + ZV shaper"] < 0.02 * p["trapezoid"] and p["trapezoid + ZVD shaper"] < 0.02 * p["trapezoid"]
        assert p[tuned] < 0.02 * p["trapezoid"] and p[f"S-curve, j = {jl:g} m/s³"] < p["trapezoid"]
        r20 = rob[0.2]
        assert r20[3] < 0.5 * r20[2] and r20[2] < r20[0]  # ZVD more forgiving than ZV, ZV still better than nothing
        if default:
            assert np.isclose(Tt, 0.95) and np.isclose(Tq, 1.1398, rtol=1e-3) and np.isclose(Ts, 1.1167, rtol=1e-3)
            assert np.isclose(jt, 12.5, rtol=1e-3) and p["trapezoid + ZV shaper"] < 2e-5
        print("\nheadless checks passed")
        return 0

    animate(dict(tuned=tuned, jt=jt, vib=vib, D=D, V=V, A=A, Tt=Tt, Tq=Tq, jl=jl, dist=dist, vl=vl, al=al, fn=args.fn, rob=rob, errs=errs), args)
    return 0


# ----------------------------------------------------------------------------
def animate(d, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(13.5, 7.4))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.22, left=0.06, right=0.97, top=0.9, bottom=0.08)
    axA, axB, axC, axD = (fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2))
    fig.suptitle(f"Lesson 7.2: velocity profiles and input shaping (payload {d['fn']:g} Hz)", fontsize=12, fontweight="bold")

    show = ["trapezoid", d["tuned"], "trapezoid + ZV shaper"]
    cols = ["#d9822b", "#2a9d6f", "#2457d6"]
    # A: three stages carrying payloads, deflection × 20
    axA.set_xlim(-0.05, 0.3); axA.set_ylim(-0.08, 0.72); axA.grid(alpha=0.3); axA.set_xlabel("stage position (m)")
    axA.set_title("payloads on springs, carried 0.2 m (deflection × 20)")
    art = []
    for i, (n, c) in enumerate(zip(show, cols)):
        y0 = 0.5 - 0.23 * i
        axA.plot([-0.05, 0.3], [y0 - 0.01, y0 - 0.01], color="#8a7a62", lw=1)
        st, = axA.plot([], [], "s", ms=13, color=c)
        sp, = axA.plot([], [], "-", color="#4a525c", lw=1.2)
        ms, = axA.plot([], [], "o", ms=9, color=c, mec="#1b1f24")
        axA.text(-0.045, y0 + 0.15, n, color=c, fontweight="bold", fontsize=8)
        art.append((n, st, sp, ms, y0))
    tlabel = axA.text(0.2, 0.68, "", fontsize=9)

    # B: trapezoid vs S-curve vs quintic, velocity and acceleration (the 90° move)
    D, V, A, Tt, Tq = d["D"], d["V"], d["A"], d["Tt"], d["Tq"]
    t = np.linspace(0, 1.25, 800)
    _, v1, a1 = trap_eval(D, V, A, t)
    sc = scurve_eval(D, V, A, np.radians(4000), t)
    tq = np.clip(t / Tq, 0, 1)
    vq = D / Tq * 30 * tq**2 * (1 - tq) ** 2 * (t <= Tq)
    aq = D / Tq**2 * 60 * tq * (1 - tq) * (1 - 2 * tq) * (t <= Tq)
    for (vv, aa, c, n) in ((v1, a1, cols[0], "trapezoid"), (sc[1], sc[2], cols[1], "S-curve 4000 °/s³"), (vq, aq, "#7a4cc2", "quintic")):
        axB.plot(t, np.degrees(vv), color=c, lw=1.6, label=f"{n}: velocity")
        axB.plot(t, np.degrees(aa) / 2, color=c, lw=1.0, ls="--")
    axB.axhline(0, color="#9aa2ad", lw=0.8); axB.set_xlabel("time (s)"); axB.set_ylabel("°/s   (dashed: acceleration, °/s² ÷ 2)")
    axB.set_title("the 90° move within 180 °/s, 400 °/s²"); axB.legend(fontsize=7, loc="lower left"); axB.grid(alpha=0.3)

    # C: payload deflection over time
    for n, c in zip(show, cols):
        T, peak, ts, ys = d["vib"][n]
        axC.plot(ts, 1000 * ys, color=c, lw=1.2, label=f"{n} ({1000 * peak:.2f} mm left)")
        axC.axvline(T, color=c, lw=0.8, ls=":")
    axC.set_xlabel("time (s)"); axC.set_ylabel("payload deflection (mm)"); axC.legend(fontsize=7); axC.grid(alpha=0.3)
    axC.set_title("deflection: dotted lines mark the end of each move")
    cursor = axC.axvline(0, color="#1b1f24", lw=0.8)

    # D: robustness
    e = 100 * np.array(d["errs"]); r = 1000 * np.array([d["rob"][x] for x in d["errs"]])
    for k, (n, c) in enumerate(zip(["trapezoid", "tuned S-curve", "ZV shaper", "ZVD shaper"], [cols[0], cols[1], cols[2], "#7a4cc2"])):
        axD.plot(e, r[:, k], "-o", color=c, ms=4, label=n)
    axD.set_xlabel("frequency error (%)"); axD.set_ylabel("residual vibration (mm)"); axD.legend(fontsize=7); axD.grid(alpha=0.3)
    axD.set_title(f"tuned for {d['fn']:g} Hz, used at another frequency")

    T0, _, ts0, _ = d["vib"][show[0]]
    frames = list(range(0, len(ts0), 100))  # 25 ms per frame
    fns = {"trapezoid": lambda t: trap_eval(d["dist"], d["vl"], d["al"], t)[0],
           show[1]: lambda t: scurve_eval(d["dist"], d["vl"], d["al"], d["jt"], t)[0]}
    sh = zv(2 * np.pi * d["fn"], 0.02)
    fns[show[2]] = lambda t: sum(a * trap_eval(d["dist"], d["vl"], d["al"], max(t - ti, 0))[0] * (t >= ti) for a, ti in zip(*sh))

    def update(i):
        k = frames[i]
        tk = ts0[k]
        for n, st, sp, ms, y0 in art:
            _, _, ts, ys = d["vib"][n]
            xs = float(fns[n](np.array(tk)))
            xm = xs + 20 * ys[min(k, len(ys) - 1)]
            st.set_data([xs], [y0]); ms.set_data([xm], [y0 + 0.12]); sp.set_data([xs, xm], [y0, y0 + 0.12])
        tlabel.set_text(f"t = {tk:.2f} s"); cursor.set_xdata([tk, tk])
        return []

    anim = FuncAnimation(fig, update, frames=len(frames), interval=40, blit=False, repeat=not args.save)
    if args.save:
        print(f"saving {args.save} ...")
        anim.save(args.save, writer=PillowWriter(fps=25))
        print("done")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fn", type=float, default=5.0, help="the payload's natural frequency in acts 4-5 (Hz)")
    p.add_argument("--jmax", type=float, default=80.0, help="a hand-picked S-curve jerk limit in act 4 (m/s³)")
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
