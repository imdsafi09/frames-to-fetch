"""Lesson 9.1 simulation: sensor models and noise.

Every sensor reports  z = h(x) + bias + noise,  and each sensor has its own mix. In six acts:

  1. a wheel encoder: velocity from quantised counts, and the trade between noise and delay;
  2. a MEMS gyro: four simulated hours at rest, its Allan deviation, and the heading it drifts to;
  3. an accelerometer: integrating it twice, and fusing it with the gyro for tilt (complementary filter);
  4. GPS: correlated error, and why averaging longer helps far less than 1/√n;
  5. a lidar: the beam model, and why a plain Gaussian mislocates a robot when a few beams are outliers;
  6. a stereo camera: depth noise growing with the square of the distance.

Usage
-----
    python sensors_sim.py
    python sensors_sim.py --seed 3
    python sensors_sim.py --save sensors.gif
    python sensors_sim.py --headless
"""

from __future__ import annotations

import argparse
import math
import sys

import numpy as np

D2R, G = np.pi / 180, 9.81


def gm_runs(runs, n, sigma, tau_c, dt, rng):
    """Gauss-Markov noise for several runs at once: shape (runs, n)."""
    phi = math.exp(-dt / tau_c)
    w = rng.standard_normal((runs, n)) * sigma * math.sqrt(1 - phi**2)
    x = np.empty((runs, n))
    x[:, 0] = sigma * rng.standard_normal(runs)
    for k in range(1, n):
        x[:, k] = phi * x[:, k - 1] + w[:, k]
    return x


def gyro(runs, n, dt, rng, N=0.01 * D2R, K=1e-4 * D2R, sb=1e-3 * D2R, tc=100.0):
    """A MEMS gyro at rest: white noise (density N), bias instability (a Gauss-Markov bias) and rate random walk K."""
    white = N / math.sqrt(dt) * rng.standard_normal((runs, n))
    rrw = np.cumsum(K * math.sqrt(dt) * rng.standard_normal((runs, n)), axis=1)
    return white + rrw + gm_runs(runs, n, sb, tc, dt, rng)


def allan(rate, dt, ms):
    taus, adev = [], []
    for m in ms:
        K = len(rate) // m
        avg = rate[: K * m].reshape(K, m).mean(axis=1)
        taus.append(m * dt); adev.append(math.sqrt(0.5 * np.mean(np.diff(avg) ** 2)))
    return np.array(taus), np.array(adev)


def allan_params(taus, adev):
    sl = np.gradient(np.log(adev), np.log(taus))
    i, j = int(np.argmin(np.abs(sl + 0.5))), int(np.argmin(np.abs(sl - 0.5)))
    return adev[i] * math.sqrt(taus[i]), adev.min() / 0.664, adev[j] * math.sqrt(3 / taus[j])


def mean_std_correlated(sigma, phi, n):
    k = np.arange(1, n)
    return sigma / n * math.sqrt(n + 2 * np.sum((n - k) * phi ** k))


# ----------------------------------------------------------------------------- lidar world
WALLS = [((0, 0), (10, 0)), ((10, 0), (10, 6)), ((10, 6), (0, 6)), ((0, 6), (0, 0)),
         ((6, 0), (6, 2.2)), ((6, 3.8), (6, 6)), ((2, 4.5), (3.5, 4.5))]
PEOPLE = [(4.6, 3.2, 0.25), (2.0, 1.2, 0.2)]          # not in the map
ZMAX, NB, SIG_HIT, LAM = 8.0, 90, 0.05, 0.5
W_MIX = (0.8, 0.1, 0.05, 0.05)
BEAMS = np.linspace(-np.pi, np.pi, NB, endpoint=False)


def cast(px, py, ang, circles=()):
    dx, dy = math.cos(ang), math.sin(ang)
    best = ZMAX
    for (ax, ay), (bx, by) in WALLS:
        ex, ey = bx - ax, by - ay
        den = dx * ey - dy * ex
        if abs(den) < 1e-12:
            continue
        t = ((ax - px) * ey - (ay - py) * ex) / den
        u = ((ax - px) * dy - (ay - py) * dx) / den
        if t > 1e-9 and 0 <= u <= 1:
            best = min(best, t)
    for cx, cy, r in circles:
        fx, fy = px - cx, py - cy
        b = fx * dx + fy * dy
        disc = b * b - (fx * fx + fy * fy - r * r)
        if disc >= 0 and -b - math.sqrt(disc) > 1e-9:
            best = min(best, -b - math.sqrt(disc))
    return best


def expected_scan(pose):
    return np.array([cast(pose[0], pose[1], pose[2] + a) for a in BEAMS])


def beam_model(z, z_exp, w=W_MIX):
    erf = np.vectorize(math.erf)
    Phi = lambda x: 0.5 * (1 + erf(np.asarray(x) / math.sqrt(2)))
    eta = Phi((ZMAX - z_exp) / SIG_HIT) - Phi(-z_exp / SIG_HIT)
    p_hit = np.exp(-0.5 * ((z - z_exp) / SIG_HIT) ** 2) / (SIG_HIT * math.sqrt(2 * math.pi)) / eta
    p_short = np.where(z <= z_exp, LAM * np.exp(-LAM * z) / (1 - np.exp(-LAM * z_exp)), 0.0)
    return w[0] * p_hit + w[1] * p_short + w[2] * (z >= ZMAX) + w[3] * (z < ZMAX) / ZMAX


# ----------------------------------------------------------------------------- the acts
def run_all(args):
    rng = np.random.default_rng(args.seed)
    default = args.seed == 7
    print("Lesson 9.1: sensor models and noise   (every reading = ideal value + bias + noise)")

    # 1. encoder
    cpr = 2000
    res = 2 * np.pi / cpr
    print(f"\n1. a wheel encoder, {cpr} counts per revolution (one count = {1000 * res:.2f} mrad): velocity from successive counts")
    print("   sample period   wheel speed   RMS velocity error   predicted res/(√6·dt)   delay (dt/2)")
    act1 = {}
    for dt in (0.001, 0.01, 0.1):
        for w0 in (0.5, 5.0):
            t = np.arange(0, 20, dt)
            ang = w0 * t + 0.3 * np.sin(1.7 * t) + rng.uniform(0, res)
            counts = np.floor(ang / res)
            v = np.diff(counts) * res / dt
            v_true = (ang[1:] - ang[:-1]) / dt                     # the average speed over each interval
            err = np.sqrt(np.mean((v - v_true) ** 2))
            pred = res / (math.sqrt(6) * dt)
            act1[(dt, w0)] = (err, pred)
            print(f"   {1000 * dt:6.0f} ms         {w0:4.1f} rad/s     {err:8.3f} rad/s          {pred:8.3f} rad/s          {1000 * dt / 2:5.1f} ms")

    # 2. gyro
    dt2 = 1 / 50
    n2 = int(6 * 3600 / dt2)
    rate = gyro(1, n2, dt2, np.random.default_rng(args.seed))[0]
    ms = np.unique(np.logspace(0, math.log10(n2 // 9), 40).astype(int))
    taus, adev = allan(rate, dt2, ms)
    Nf, Bf, Kf = allan_params(taus, adev)
    print("\n2. a MEMS gyro at rest for 6 hours at 50 Hz, simulated with white noise N = 0.01 °/s/√Hz, a wandering bias"
          "\n   (σ 1e-3 °/s, correlation time 100 s) and rate random walk K = 1e-4 °/s/√s. From its Allan deviation:")
    print(f"   angle random walk  N = {Nf / D2R:.4f} °/s/√Hz  = {Nf / D2R * 60:.2f} °/√h      (true 0.0100)")
    print(f"   bias instability   B = {Bf / D2R * 3600:.1f} °/h  (minimum at τ = {taus[adev.argmin()]:.0f} s)")
    print(f"   rate random walk   K = {Kf / D2R:.2e} °/s/√s                (true 1.00e-04; few clusters at long τ, so ±30 %)")
    # heading drift
    runs, T2 = 200, 600.0
    n_run = int((T2 + 10) / dt2)
    rr = gyro(runs, n_run, dt2, np.random.default_rng(args.seed + 1))
    bias = 0.25 * D2R
    i10 = int(10 / dt2)
    est_bias = (rr[:, :i10] + bias).mean(axis=1, keepdims=True)
    head_raw = np.cumsum(rr[:, i10:] + bias, axis=1) * dt2
    head_cal = np.cumsum(rr[:, i10:] + bias - est_bias, axis=1) * dt2
    print(f"\n   heading drift at rest, {runs} runs, with a 0.25 °/s turn-on bias:")
    print("   time       uncalibrated     after 10 s still-calibration (RMS)     white noise alone: N√t")
    act2 = {}
    for tt in (10, 60, 600):
        k = int(tt / dt2) - 1
        raw = np.sqrt(np.mean(head_raw[:, k] ** 2)) / D2R
        cal = np.sqrt(np.mean(head_cal[:, k] ** 2)) / D2R
        arw = 0.01 * math.sqrt(tt)
        act2[tt] = (raw, cal, arw)
        print(f"   {tt:4d} s     {raw:7.1f}°           {cal:7.2f}°                               {arw:5.2f}°")

    # 3. accelerometer
    print("\n3. an accelerometer integrated twice for position (bias 0.02 m/s², a 0.5° tilt error, noise 150 µg/√Hz)")
    print("   time      from the bias ½bt²     from the tilt ½g·sin(0.5°)t²     from the noise: RMS (simulated / N√(t³/3))")
    Na = 150e-6 * G
    dt3 = 0.01
    pos = np.vstack([np.cumsum(np.cumsum(Na / math.sqrt(dt3) * rng.standard_normal((500, int(60 / dt3))), axis=1) * dt3, axis=1) * dt3
                     for _ in range(4)])                                       # 2000 runs
    act3 = {}
    for tt in (1, 10, 60):
        k = int(tt / dt3) - 1
        sim = np.sqrt(np.mean(pos[:, k] ** 2))
        act3[tt] = (0.5 * 0.02 * tt**2, 0.5 * G * math.sin(0.5 * D2R) * tt**2, sim, Na * math.sqrt(tt**3 / 3))
        print(f"   {tt:3d} s     {act3[tt][0]:8.2f} m              {act3[tt][1]:8.2f} m                       {sim:6.3f} m / {act3[tt][3]:6.3f} m")

    # complementary filter
    dt4, T4 = 0.01, 60.0
    t = np.arange(0, T4, dt4)
    th = 20 * D2R * np.sin(0.4 * t) + 10 * D2R * np.sin(1.3 * t)
    thd = 20 * D2R * 0.4 * np.cos(0.4 * t) + 10 * D2R * 1.3 * np.cos(1.3 * t)
    shake = np.zeros_like(t)
    for c in rng.uniform(2, T4 - 2, 8):
        shake += 3.0 * np.exp(-0.5 * ((t - c) / 0.2) ** 2) * rng.choice([-1, 1])
    gyro_meas = thd + 0.3 * D2R + 0.1 * D2R * rng.standard_normal(len(t))
    ax = -G * np.sin(th) + shake + 0.5 * rng.standard_normal(len(t))
    az = G * np.cos(th) + 0.5 * rng.standard_normal(len(t))
    acc_ang = np.arctan2(-ax, az)
    gyro_ang = np.cumsum(gyro_meas) * dt4
    print("\n   tilt of a board swinging ±30° for 60 s at 100 Hz: gyro bias 0.3 °/s; accelerometer with 0.5 m/s² vibration"
          "\n   and eight 3 m/s² shoves")
    print("   estimate                                  RMS error    worst error")
    act4 = {"t": t, "true": th, "gyro": gyro_ang, "acc": acc_ang}
    rms = lambda e: math.sqrt(np.mean(e**2)) / D2R
    print(f"   gyro alone (integrated)                    {rms(gyro_ang - th):6.2f}°     {np.max(np.abs(gyro_ang - th)) / D2R:6.2f}°")
    print(f"   accelerometer alone                        {rms(acc_ang - th):6.2f}°     {np.max(np.abs(acc_ang - th)) / D2R:6.2f}°")
    for a in (0.9, 0.98, 0.995, 0.999):
        est = np.empty_like(t); e = acc_ang[0]
        for k in range(len(t)):
            e = a * (e + gyro_meas[k] * dt4) + (1 - a) * acc_ang[k]
            est[k] = e
        act4[a] = est
        print(f"   complementary α = {a:<5}  (τ = {a * dt4 / (1 - a):5.2f} s)        {rms(est - th):6.2f}°     {np.max(np.abs(est - th)) / D2R:6.2f}°")

    # 4. GPS
    print("\n4. GPS error at 1 Hz: correlated (Gauss-Markov σ 1.5 m, correlation time 60 s) plus white 0.5 m, per axis.")
    print("   averaging a parked receiver:")
    print("   averaging time    RMS error of the average    predicted (exercise 3)    if it were white: σ/√n")
    gps = gm_runs(3000, 600, 1.5, 60.0, 1.0, rng) + 0.5 * rng.standard_normal((3000, 600))
    phi = math.exp(-1 / 60)
    act5 = {}
    for n in (1, 10, 60, 600):
        sim = gps[:, :n].mean(axis=1).std()
        pred = math.sqrt(mean_std_correlated(1.5, phi, n) ** 2 + 0.25 / n)
        naive = math.sqrt(1.5**2 + 0.25) / math.sqrt(n)
        act5[n] = (sim, pred, naive)
        print(f"   {n:5d} s             {sim:6.2f} m                    {pred:6.2f} m                  {naive:6.2f} m")

    # 5. lidar
    pose = (3.0, 2.5, 0.3)
    lr = np.random.default_rng(4)
    clean = np.array([cast(pose[0], pose[1], pose[2] + a, PEOPLE) for a in BEAMS])
    z = np.where(clean >= ZMAX, ZMAX, clean + 0.03 * lr.standard_normal(NB))
    u = lr.random(NB)
    kind = np.where(clean < expected_scan(pose) - 0.05, 1, 0)
    z = np.where(u < 0.04, ZMAX, z); kind = np.where(u < 0.04, 2, kind)
    rnd = (u >= 0.04) & (u < 0.07)
    z = np.where(rnd, lr.uniform(0, ZMAX, NB), z); kind = np.where(rnd, 3, kind)
    z = np.clip(z, 0, ZMAX)
    print(f"\n5. a lidar scan, {NB} beams, range {ZMAX:g} m, σ 3 cm, in a mapped room with two people the map doesn't have:")
    print(f"   {np.sum(kind == 1)} beams hit people, {np.sum(kind == 2)} returned nothing (max range), {np.sum(kind == 3)} are random")
    print("   the pose that scores best when the scan is scored against the map, varying one coordinate at a time:")
    print("   coordinate     plain Gaussian (σ 5 cm)     beam-model mixture (weights 0.8/0.1/0.05/0.05)")
    act6 = {"z": z, "kind": kind, "pose": pose}
    offs = np.linspace(-0.5, 0.5, 101)
    for axis, name, scale, unit in ((0, "x", 1, "m"), (1, "y", 1, "m"), (2, "heading", 0.4, "rad")):
        LG, LM = [], []
        for o in offs:
            p = list(pose); p[axis] += o * scale
            ze = expected_scan(p)
            LG.append(np.sum(-0.5 * ((z - ze) / SIG_HIT) ** 2))
            LM.append(np.sum(np.log(beam_model(z, ze))))
        LG, LM = np.array(LG), np.array(LM)
        bg, bm = offs[LG.argmax()] * scale, offs[LM.argmax()] * scale
        act6[name] = (offs * scale, LG, LM, bg, bm)
        f = (lambda v: f"{v / D2R:+6.1f}°") if axis == 2 else (lambda v: f"{100 * v:+5.0f} cm")
        print(f"   {name:9s}      off by {f(bg):10s}            off by {f(bm)}")

    # 6. stereo
    f_px, b_m, sd = 700.0, 0.12, 0.25
    print(f"\n6. a stereo camera (focal length {f_px:g} px, baseline {100 * b_m:g} cm, disparity noise {sd} px): depth Z = f·b/d")
    print("   distance    RMS depth error (simulated)    Z²·σ_d/(f·b)    relative")
    act7 = {}
    for Z in (1.0, 2.0, 5.0, 10.0, 20.0):
        dsp = f_px * b_m / Z + sd * rng.standard_normal(200000)
        Zs = f_px * b_m / dsp[dsp > 0.5]
        sim = math.sqrt(np.mean((Zs - Z) ** 2))
        pred = Z**2 * sd / (f_px * b_m)
        act7[Z] = (sim, pred)
        print(f"   {Z:5.0f} m      {sim:8.3f} m                    {pred:8.3f} m      {100 * pred / Z:5.1f} %")

    if args.headless:
        assert all(abs(e / p - 1) < 0.15 for (dt, w0), (e, p) in act1.items() if dt > 0.005)  # the quantisation law
        assert act1[(0.001, 0.5)][0] > 0.5                       # at 1 kHz the error is bigger than the speed itself
        assert act1[(0.1, 0.5)][0] < act1[(0.001, 0.5)][0] / 50
        assert abs(Nf / (0.01 * D2R) - 1) < 0.05 and 0.6 < Kf / (1e-4 * D2R) < 1.6
        assert act2[600][0] > 100 and act2[600][1] < 10 and act2[10][1] < 0.3
        assert all(abs(act3[tt][2] / act3[tt][3] - 1) < 0.1 for tt in act3)
        r = {k: math.sqrt(np.mean((act4[k] - th) ** 2)) for k in (0.9, 0.98, 0.995, 0.999)}
        rg, ra = math.sqrt(np.mean((gyro_ang - th) ** 2)), math.sqrt(np.mean((acc_ang - th) ** 2))
        assert min(r.values()) < ra / 2 and min(r.values()) < rg / 2
        assert all(abs(s / p - 1) < 0.06 for s, p, _ in act5.values())
        assert act5[600][0] > 3 * act5[600][2]                                   # correlated noise doesn't average away
        assert all(abs(act6[k][4]) < 0.03 for k in ("x", "y")) and abs(act6["heading"][4]) < 0.02
        assert all(abs(act7[Z][0] / act7[Z][1] - 1) < 0.1 for Z in (1.0, 2.0, 5.0))
        if default:
            assert abs(act6["x"][3]) > 0.1 or abs(act6["y"][3]) > 0.1           # the plain Gaussian is fooled
            assert min(r, key=r.get) in (0.98, 0.995)
        print("\nheadless checks passed")
        return 0

    animate(dict(taus=taus, adev=adev, NBK=(Nf, Bf, Kf), act4=act4, act6=act6), args)
    return 0


# ----------------------------------------------------------------------------
def animate(d, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(13.5, 7.6))
    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.18, left=0.06, right=0.97, top=0.9, bottom=0.07)
    axA, axB, axC, axD = (fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2))
    fig.suptitle("Lesson 9.1: sensor models and noise", fontsize=12, fontweight="bold")

    taus, adev = d["taus"], d["adev"]
    N, B, K = d["NBK"]
    axA.loglog(taus, adev / D2R * 3600, "o-", color="#2457d6", ms=3, lw=1.2, label="Allan deviation")
    tt = np.logspace(-2, 4, 50)
    axA.loglog(tt, N / np.sqrt(tt) / D2R * 3600, "--", color="#d9822b", lw=1, label=f"N/√τ: N = {N / D2R * 60:.2f} °/√h")
    axA.loglog(tt, K * np.sqrt(tt / 3) / D2R * 3600, "--", color="#7a4cc2", lw=1, label=f"K√(τ/3): K = {K / D2R:.1e} °/s/√s")
    axA.axhline(0.664 * B / D2R * 3600, color="#2a9d6f", ls="--", lw=1, label=f"0.664 B: B = {B / D2R * 3600:.1f} °/h")
    axA.set_ylim(0.5, 1000); axA.set_xlim(0.01, 1e4)
    axA.set_xlabel("averaging time τ (s)"); axA.set_ylabel("σ(τ) (°/h)"); axA.grid(alpha=0.3, which="both")
    axA.legend(fontsize=7); axA.set_title("a MEMS gyro's Allan deviation (6 h at rest)")

    a4 = d["act4"]
    t = a4["t"]
    items = [("true tilt", a4["true"], "#1b1f24", 2.0), ("gyro alone", a4["gyro"], "#d1242f", 1.0),
             ("accelerometer alone", a4["acc"], "#9aa2ad", 0.6), ("complementary, α = 0.995", a4[0.995], "#2457d6", 1.3)]
    lines = []
    for lab, y, col, lw in items:
        ln, = axB.plot([], [], color=col, lw=lw, label=lab)
        lines.append((ln, y))
    axB.set_xlim(0, 30); axB.set_ylim(-45, 45); axB.grid(alpha=0.3); axB.legend(fontsize=7, loc="lower left", ncol=2)
    axB.set_xlabel("time (s)"); axB.set_ylabel("tilt (°)"); axB.set_title("tilt: the gyro drifts, the accelerometer is noisy and shoved")

    a6 = d["act6"]
    for (ax0, ay0), (bx, by) in WALLS:
        axC.plot([ax0, bx], [ay0, by], color="#1b1f24", lw=2)
    for cx, cy, r in PEOPLE:
        axC.add_patch(plt.Circle((cx, cy), r, color="#d9822b", alpha=0.5))
    px, py, pth = a6["pose"]
    cols = np.array(["#2457d6", "#d9822b", "#d1242f", "#7a4cc2"])
    hits = np.c_[px + a6["z"] * np.cos(pth + BEAMS), py + a6["z"] * np.sin(pth + BEAMS)]
    beams = axC.scatter([], [], s=12, zorder=3)
    rays = [axC.plot([px, px + ZMAX * np.cos(pth + b)], [py, py + ZMAX * np.sin(pth + b)], color="#d1242f", lw=0.8, ls=":", visible=False)[0]
            for b in BEAMS[a6["kind"] == 2]]
    ray_idx = np.flatnonzero(a6["kind"] == 2)
    axC.plot([px], [py], "ks", ms=6)
    for k, lab in enumerate(("hit the map", "hit a person", "no return (max range, dotted)", "random")):
        axC.plot([], [], "o", color=cols[k], ms=4, label=lab)
    axC.set_aspect("equal", adjustable="datalim"); axC.set_xlim(-0.5, 10.5); axC.set_ylim(-0.5, 6.5); axC.grid(alpha=0.3)
    axC.legend(fontsize=7, loc="upper right"); axC.set_title("a lidar scan in a mapped room (people not in the map)")

    o, LG, LM, bg, bm = a6["x"]
    sc = lambda L: (L - L.max()) / (L.max() - L.min())
    axD.plot(100 * o, sc(LG), color="#d1242f", lw=1.4, label=f"plain Gaussian: best at {100 * bg:+.0f} cm")
    axD.plot(100 * o, sc(LM), color="#2457d6", lw=1.4, label=f"beam model: best at {100 * bm:+.0f} cm")
    axD.axvline(0, color="#1b1f24", lw=0.8)
    axD.set_xlabel("x offset from the true pose (cm)"); axD.set_ylabel("log-likelihood, scaled to its own range")
    axD.set_ylim(-1.05, 0.08); axD.grid(alpha=0.3); axD.legend(fontsize=7, loc="lower center")
    axD.set_title("scoring the scan against the map")

    Nf = 150

    def update(i):
        k = int((i + 1) / Nf * 3000)
        for ln, y in lines:
            ln.set_data(t[:k], y[:k] / D2R)
        m = int((i + 1) / Nf * NB)
        keep = np.flatnonzero(a6["kind"][:m] != 2)
        beams.set_offsets(hits[keep]); beams.set_color(cols[a6["kind"][keep]])
        for r, j in zip(rays, ray_idx):
            r.set_visible(j < m)
        return []

    anim = FuncAnimation(fig, update, frames=Nf, interval=40, blit=False, repeat=not args.save)
    if args.save:
        print(f"saving {args.save} ...")
        anim.save(args.save, writer=PillowWriter(fps=25))
        print("done")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=7, help="random seed")
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run_all(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
