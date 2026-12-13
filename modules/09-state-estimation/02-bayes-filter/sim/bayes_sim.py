"""Lesson 9.2 simulation: the Bayes filter.

A robot drives along a circular corridor 10 m long (100 cells of 10 cm) with three doors. It knows the
map but not where it starts. Each step it commands a 20 cm move (and slips: 10, 20 or 30 cm) and a door
sensor reports "door" or "no door" (it sees a door 80 % of the time it's beside one, and imagines one 10 %
of the time it isn't). In five acts:

  1. Bayes' rule by hand: is this door open? Repeated readings, log-odds, and a rare feature;
  2. the histogram filter localising the robot from a uniform belief: many peaks, then one;
  3. wrong models: what an overconfident sensor or motion model does, over 300 runs;
  4. the kidnapped robot: teleported mid-run, and a little uniform probability that lets the filter recover;
  5. why grids don't scale: cell counts for real problems.

Usage
-----
    python bayes_sim.py
    python bayes_sim.py --seed 3
    python bayes_sim.py --save bayes.gif
    python bayes_sim.py --headless
"""

from __future__ import annotations

import argparse
import math
import sys

import numpy as np

N = 100
DOORS = np.zeros(N, bool)
for a, b in ((8, 15), (28, 35), (61, 68)):
    DOORS[a:b] = True
U = 2
TRUE_SLIP = np.array([0.1, 0.8, 0.1])       # moves 1, 2 or 3 cells when 2 are commanded
TRUE_HIT, TRUE_FALSE = 0.8, 0.1


def predict(b, u, k):
    m = len(k) // 2
    return sum(kj * np.roll(b, u + j - m) for j, kj in enumerate(k))


def lik(z, hit, false):
    p1 = np.where(DOORS, hit, false)
    return p1 if z else 1 - p1


def entropy(b):
    p = b[b > 0]
    return float(-np.sum(p * np.log2(p)))


def near(b, c, w=4):
    return float(np.sum(b[(c + np.arange(-w, w + 1)) % N]))


def circ_err(a, b):
    d = (a - b) % N
    return min(d, N - d)


def simulate(rng, T, x0=None, kidnap=None):
    """The true path and the sensor readings."""
    x = int(rng.integers(N)) if x0 is None else x0
    xs, zs = [], []
    for t in range(T):
        x = (x + U - 1 + int(rng.choice(3, p=TRUE_SLIP))) % N
        if kidnap and t == kidnap[0]:
            x = (x + kidnap[1]) % N
        xs.append(x)
        zs.append(int(rng.random() < (TRUE_HIT if DOORS[x] else TRUE_FALSE)))
    return np.array(xs), np.array(zs)


def run_filter(zs, kernel, hit, false, eps=0.0):
    b = np.full(N, 1 / N)
    priors, posts = [], []
    for z in zs:
        b = predict(b, U, kernel)
        if eps:
            b = (1 - eps) * b + eps / N
        priors.append(b)
        b = b * lik(z, hit, false)
        b /= b.sum()
        posts.append(b)
    return np.array(priors), np.array(posts)


# ----------------------------------------------------------------------------- the acts
def run_all(args):
    rng = np.random.default_rng(args.seed)
    default = args.seed == 2
    print("Lesson 9.2: the Bayes filter")
    print(f"   corridor: {N} cells of 10 cm, circular, doors at cells 8-14, 28-34, 61-67;  commanded move {U} cells,"
          f" true move 1/2/3 cells with {TRUE_SLIP.tolist()};  door sensor: hit {TRUE_HIT}, false alarm {TRUE_FALSE}")

    # 1. Bayes' rule
    print("\n1. is the door open?  prior 0.5;  the sensor says \"open\" with probability 0.6 if it is, 0.3 if it isn't")
    print("   readings so far                                P(open)    log-odds")
    l, act1 = 0.0, []
    for k, z in enumerate("ooooocc", 1):
        l += math.log(0.6 / 0.3) if z == "o" else math.log(0.4 / 0.7)
        p = 1 / (1 + math.exp(-l))
        act1.append(p)
        seq = " ".join("open" if c == "o" else "closed" for c in "ooooocc"[:k])
        print(f"   {seq:44s}  {p:6.3f}    {l:+6.2f}")
    rare = 0.01 * 0.9 / (0.01 * 0.9 + 0.99 * 0.05)
    print(f"   a rare feature (1 % of places) seen by a detector with 90 % hits and 5 % false alarms: P = {rare:.3f}")

    # 2. one localisation run
    T = 60
    xs, zs = simulate(rng, T)
    priors, posts = run_filter(zs, TRUE_SLIP, TRUE_HIT, TRUE_FALSE)
    print(f"\n2. the histogram filter from a uniform belief ({math.log2(N):.2f} bits), with the true models")
    print("   step   truth   saw door   best guess   error    entropy    P(within ±4 cells of truth)   peaks above 2 %")
    act2 = []
    for t in range(T):
        b = posts[t]
        mp = int(np.argmax(b))
        peaks = int(np.sum((b > np.roll(b, 1)) & (b >= np.roll(b, -1)) & (b > 0.02)))
        act2.append((entropy(b), near(b, xs[t]), circ_err(mp, xs[t]), peaks))
        if t in (0, 4, 9, 14, 19, 24, 29, 39, 49, 59):
            print(f"   {t + 1:4d}   {xs[t]:4d}     {'yes' if zs[t] else 'no ':3s}        {mp:4d}       {circ_err(mp, xs[t]):3d}      {act2[-1][0]:5.2f} bits    {act2[-1][1]:6.3f}                        {peaks}")
    t_loc = next((t for t in range(T) if all(a[1] > 0.5 for a in act2[t:])), None)
    print(f"   localised (more than half the probability within ±4 cells of the truth, from then on) after step {None if t_loc is None else t_loc + 1}")

    # 3. wrong models
    models = [("true models", TRUE_SLIP, TRUE_HIT, TRUE_FALSE),
              ("overconfident sensor (hit 0.99, false 0.001)", TRUE_SLIP, 0.99, 0.001),
              ("overconfident motion (always exactly 2 cells)", np.array([1.0]), TRUE_HIT, TRUE_FALSE),
              ("cautious: both a bit wider", np.array([0.2, 0.6, 0.2]), 0.7, 0.2)]
    runs, T3 = 300, 80
    print(f"\n3. wrong models: {runs} runs of {T3} steps each, starting anywhere")
    print("   filter's models                                    localised at the end   ever >90 % sure of a wrong place   median steps to localise")
    act3 = {}
    sims = [simulate(np.random.default_rng(1000 + r), T3) for r in range(runs)]
    for name, k, h, f in models:
        ok, tl, cw = 0, [], 0
        for xs3, zs3 in sims:
            _, po = run_filter(zs3, k, h, f)
            good = [near(po[t], xs3[t]) > 0.5 for t in range(T3)]
            ok += good[-1]
            maps = po.argmax(axis=1)
            cw += any(near(po[t], maps[t]) > 0.9 and circ_err(maps[t], xs3[t]) > 6 for t in range(T3))
            first = next((t for t in range(T3) if all(good[t:])), None)
            if first is not None:
                tl.append(first + 1)
        act3[name] = (ok / runs, cw / runs, float(np.median(tl)) if tl else np.nan)
        print(f"   {name:50s}     {100 * ok / runs:5.1f} %              {100 * cw / runs:5.1f} %                        {act3[name][2]:5.1f}")

    # 4. kidnapping
    runs4, T4, tk = 200, 90, 40
    print(f"\n4. the kidnapped robot: carried {45 * 10} cm forward at step {tk + 1}; {runs4} runs. Adding ε/n everywhere after each prediction:")
    print("   ε          localised before the kidnap   recovered by the end   median steps to recover   P(truth) before the kidnap")
    act4 = {}
    sims4 = [simulate(np.random.default_rng(5000 + r), T4, kidnap=(tk, 45)) for r in range(runs4)]
    for eps in (0.0, 1e-4, 1e-2, 0.1):
        before, rec, steps, pb = 0, 0, [], []
        for xs4, zs4 in sims4:
            _, po = run_filter(zs4, TRUE_SLIP, TRUE_HIT, TRUE_FALSE, eps)
            good = [near(po[t], xs4[t]) > 0.5 for t in range(T4)]
            before += good[tk - 1]
            pb.append(near(po[tk - 1], xs4[tk - 1]))
            first = next((t for t in range(tk, T4) if all(good[t:])), None)
            if first is not None:
                rec += 1; steps.append(first - tk + 1)
        act4[eps] = (before / runs4, rec / runs4, float(np.median(steps)) if steps else np.nan, float(np.mean(pb)))
        print(f"   {eps:<8g}   {100 * act4[eps][0]:5.1f} %                       {100 * act4[eps][1]:5.1f} %                 "
              f"{act4[eps][2]:5.1f}                     {act4[eps][3]:5.3f}")

    # 5. scaling
    print("\n5. a grid needs one number per cell:")
    rows = [("this corridor (10 m at 10 cm)", N),
            ("a 20 × 20 m floor at 10 cm, heading at 1°", 200 * 200 * 360),
            ("the same at 5 cm and 0.5°", 400 * 400 * 720),
            ("a 6-joint arm at 1° per joint", 360**6)]
    for name, c in rows:
        print(f"   {name:46s} {c:>22,d} cells")
    print("   ... so the next lessons keep the Bayes filter but change the representation: a Gaussian (9.3, 9.4) or samples (9.5)")

    if args.headless:
        assert act1[4] == np.float64(act1[4]) and abs(act1[4] - 32 / 33) < 1e-9 and rare < 0.2
        assert act2[0][0] < math.log2(N) and max(a[1] for a in act2[-30:]) > 0.95 and act2[-1][1] > 0.5
        assert any(a[3] >= 2 for a in act2[:15])                         # multimodal before it settles
        r = act3
        tm, os_, om, ca = (r[k] for k in r)
        assert tm[0] > 0.95 and ca[0] > 0.95 and om[0] < tm[0]
        assert os_[1] > 3 * tm[1] and om[1] > tm[1] and ca[1] < tm[1]    # overconfidence: sure and wrong
        assert ca[2] >= tm[2]                                             # caution costs time
        assert act4[1e-2][1] > act4[0.0][1] + 0.1 and act4[0.1][0] < 0.5 and act4[0.1][3] < act4[0.0][3]
        if default:
            assert t_loc is not None and t_loc < 40
        print("\nheadless checks passed")
        return 0

    animate(dict(xs=xs, zs=zs, priors=priors, posts=posts, act2=act2, act3=act3, act4=act4), args)
    return 0


# ----------------------------------------------------------------------------
def animate(d, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(13.5, 7.6))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.5, 1.4, 1.2], hspace=0.5, wspace=0.42, left=0.05, right=0.97, top=0.9, bottom=0.07)
    axW = fig.add_subplot(gs[0, :]); axB = fig.add_subplot(gs[1, :]); axE = fig.add_subplot(gs[2, 0]); axF = fig.add_subplot(gs[2, 1])
    fig.suptitle("Lesson 9.2: the Bayes filter in a corridor with three doors", fontsize=12, fontweight="bold")
    cells = np.arange(N)

    axW.bar(cells, DOORS * 1.0, width=1.0, color="#9aa2ad", alpha=0.6)
    robot, = axW.plot([], [], "v", color="#1b1f24", ms=11)
    seen = axW.text(0.01, 0.6, "", transform=axW.transAxes, fontsize=9)
    axW.set_xlim(-0.5, N - 0.5); axW.set_ylim(0, 1.6); axW.set_yticks([]); axW.set_title("the corridor: doors in grey, the robot ▼")

    pri = axB.bar(cells, np.zeros(N), width=1.0, color="#d9822b", alpha=0.35, label="after predicting (prior)")
    post = axB.bar(cells, np.zeros(N), width=0.6, color="#2457d6", label="after the door sensor (posterior)")
    tline = axB.axvline(0, color="#1b1f24", lw=1, ls="--", label="truth")
    axB.set_xlim(-0.5, N - 0.5); axB.set_ylim(0, 0.3); axB.set_xlabel("cell (10 cm each)"); axB.set_ylabel("belief")
    axB.legend(fontsize=7, loc="upper right"); stepT = axB.set_title("")

    H = [a[0] for a in d["act2"]]; M = [a[1] for a in d["act2"]]
    eH, = axE.plot([], [], color="#7a4cc2", lw=1.5, label="entropy (bits)")
    axE2 = axE.twinx()
    eM, = axE2.plot([], [], color="#2a9d6f", lw=1.5, label="P(within ±2 cells of truth)")
    axE.set_xlim(0, len(H)); axE.set_ylim(0, 7); axE2.set_ylim(0, 1.05)
    axE.set_xlabel("step"); axE.set_ylabel("entropy (bits)", color="#7a4cc2"); axE2.set_ylabel("probability near truth", color="#2a9d6f")
    axE.grid(alpha=0.3); axE.set_title("uncertainty falls as doors go by")

    names = list(d["act3"])
    vals = [100 * d["act3"][k][1] for k in names]
    short = ["true models", "overconfident\nsensor", "overconfident\nmotion", "cautious"]
    axF.barh(short[::-1], vals[::-1], color=["#2a9d6f", "#d1242f", "#d1242f", "#2457d6"][::-1])
    for i, v in enumerate(vals[::-1]):
        axF.text(v + 1, i, f"{v:.0f} %", va="center", fontsize=8)
    axF.set_xlim(0, 60); axF.set_xlabel("runs that were ever >90 % sure of a wrong place (%)"); axF.set_title("wrong models: overconfidence is confidently wrong")
    axF.grid(alpha=0.3, axis="x")

    T = len(d["xs"])

    def update(i):
        t = min(i // 2, T - 1)
        x = d["xs"][t]
        robot.set_data([x], [1.25])
        seen.set_text(f"step {t + 1}: sensor says {'DOOR' if d['zs'][t] else 'no door'}")
        b = d["priors"][t] if i % 2 == 0 else d["posts"][t]
        for r, v in zip(pri, d["priors"][t]):
            r.set_height(v)
        for r, v in zip(post, d["posts"][t] if i % 2 else np.zeros(N)):
            r.set_height(v)
        tline.set_xdata([x, x])
        axB.set_ylim(0, max(0.12, 1.1 * b.max()))
        stepT.set_text(f"step {t + 1}: {'predict (orange), then' if i % 2 == 0 else ''} update (blue)")
        eH.set_data(np.arange(1, t + 2), H[: t + 1]); eM.set_data(np.arange(1, t + 2), M[: t + 1])
        return []

    anim = FuncAnimation(fig, update, frames=2 * T, interval=250, blit=False, repeat=not args.save)
    if args.save:
        print(f"saving {args.save} ...")
        anim.save(args.save, writer=PillowWriter(fps=4))
        print("done")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=2, help="random seed for act 2")
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run_all(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
