# 7.2 Trapezoidal and S-curve velocity profiles

Lesson 7.1's polynomials are smooth, but they waste time. A quintic reaches the robot's speed limit for only an instant at mid-move and its acceleration limit for only two instants. Everywhere else the motors could have pushed harder. Industrial controllers mostly use something simpler: accelerate as hard as allowed, cruise as fast as allowed, brake as hard as allowed. That is the **trapezoidal velocity profile**. Smooth its corners by also limiting jerk and you get the **S-curve**, the profile in almost every servo drive and CNC controller.

This lesson builds both. It sizes them to the limits, synchronises several axes, and puts a number on what smoothness costs in time. Then it comes back to 7.1's springy payload with a new idea. Instead of making the move smoother everywhere, shape the command so that the vibration it excites cancels itself. This is **input shaping**.

> **Learning objectives.** By the end of this lesson you can:
> - compute the phases and duration of the fastest trapezoidal move, including the triangular case
> - fit a trapezoid to a given duration, and synchronise several axes so they move in a straight line
> - compute a jerk-limited S-curve, and explain why its extra time is exactly one jerk phase
> - explain an S-curve as a filtered trapezoid, and tune its jerk time to cancel a vibration mode
> - design ZV and ZVD input shapers, and choose between them when the mode's frequency is uncertain

---

## 1. The trapezoid: bang, coast, bang

Move a distance $\Delta$ from rest to rest with $|\dot q| \le v_{max}$ and $|\ddot q| \le a_{max}$. The fastest way is to accelerate at $a_{max}$ until reaching $v_{max}$, cruise, and then brake at $a_{max}$. The velocity plot is a trapezoid:

$$t_a = \frac{v_{max}}{a_{max}}, \qquad t_c = \frac{|\Delta|}{v_{max}} - t_a, \qquad T = 2t_a + t_c = \frac{|\Delta|}{v_{max}} + \frac{v_{max}}{a_{max}}.$$

The distance is the trapezoid's area, $v_{max}(t_a + t_c)$. Each ramp covers $\tfrac12 v_{max} t_a = v_{max}^2 / 2a_{max}$. When the move is shorter than the two ramps together, $|\Delta| < v_{max}^2/a_{max}$, the axis never reaches $v_{max}$. The trapezoid loses its top and becomes a **triangle**:

$$t_a = \sqrt{|\Delta| / a_{max}}, \qquad t_c = 0, \qquad v_{peak} = a_{max} t_a = \sqrt{a_{max}|\Delta|} < v_{max}.$$

Position is piecewise quadratic. It is a parabola while accelerating, a straight line while cruising, and a mirrored parabola while braking:

$$q(t) = \begin{cases} \tfrac12 a t^2 & 0 \le t < t_a \\ \tfrac12 a t_a^2 + v(t - t_a) & t_a \le t < t_a + t_c \\ \Delta - \tfrac12 a (T - t)^2 & t_a + t_c \le t \le T \end{cases}$$

That is why textbooks also call it *linear segments with parabolic blends* (LSPB). Here is the simulation's 90° move within 180 °/s and 400 °/s², against the fastest polynomials that respect the same limits:

| Profile | Duration | Peak velocity | Peak acceleration | Peak jerk |
|---------|----------|---------------|-------------------|-----------|
| Trapezoid | **0.950 s** | 180.0 °/s | 400.0 °/s² | infinite (steps in $\ddot q$) |
| Cubic | 1.162 s | 116.2 °/s | 400.0 °/s² | 689 °/s³ |
| Quintic | 1.140 s | 148.1 °/s | 400.0 °/s² | 3647 °/s³ |

The trapezoid sits on the acceleration limit for 0.45 s, cruises for 0.05 s and brakes for 0.45 s. The quintic takes 20 % longer to do the same job. With constant acceleration and a constant torque limit, the trapezoid is in fact the minimum-time profile. Its weakness is the last column. The acceleration jumps from 0 to $a_{max}$ instantly, four times per move, so the jerk is infinite at those instants.

## 2. Fixing the duration, and moving axes together

Sometimes the duration is given, for example to match a conveyor or another axis, and you need the profile that takes exactly $T$. Fix $a_{max}$ and solve for the cruise speed. From $|\Delta| = v(T - v/a)$:

$$v = \frac{aT - \sqrt{a^2T^2 - 4a|\Delta|}}{2}.$$

Take the smaller root; the larger one is a triangle that overshoots. When $T < 2\sqrt{|\Delta|/a}$ the square root is imaginary, because not even a triangle at full acceleration is fast enough.

**Synchronising axes.** If each joint ran its own fastest trapezoid, the joints would finish at different times and the hand would follow a dog-leg path. Instead, make every axis follow one shared profile $s(t)$ that runs from 0 to 1, scaled to its own distance: $q_i(t) = \Delta_i\, s(t)$. Axis $i$'s limits then limit $s$ itself, to $\dot s \le v_{max,i}/|\Delta_i|$ and $\ddot s \le a_{max,i}/|\Delta_i|$. So $s$ is simply the fastest trapezoid of length 1 within the tightest of these:

$$V = \min_i \frac{v_{max,i}}{|\Delta_i|}, \qquad A = \min_i \frac{a_{max,i}}{|\Delta_i|}, \qquad v_i = |\Delta_i|\,\dot s_{peak}, \quad a_i = |\Delta_i|\,\ddot s_{peak}.$$

Every axis now covers the same *fraction* of its move at every instant. In joint space the motion is a straight line, just like 7.1's synchronised polynomials. Here is 7.1's six-joint move again:

| Joint | Move | Own fastest $T$ | Cruise speed and acceleration at the common $T$ |
|-------|------|-----------------|-----------------------------------------------|
| 1 | 120° | 1.117 s | 100.0 % of its limits |
| 2 | −45° | 0.671 s | 37.5 % |
| 3 | 80° | 0.894 s | 66.7 % |
| 4 | 170° | 0.922 s | 70.8 % |
| 5 | −30° | 0.387 s | 12.5 % |
| 6 | 200° | 1.006 s | 83.3 % |

Joint 1 sets the common time, 1.117 s, its own fastest time. 7.1's synchronised quintics needed 1.316 s, 18 % longer. The joints' fractions of their moves agree to $10^{-15}$ at every instant.

A tempting shortcut is to copy the slowest axis's own $t_a$ and $T$ to every other axis. It works here, because these joints' limits are in proportion. It fails when the axes differ. Take a gantry moving (1.15, 0.7) m with X limited to 0.5 m/s and 1.5 m/s², and Y to 0.25 m/s and 1.0 m/s². Y is slower on its own, at 3.050 s. Copying Y's short acceleration phase asks X for 110 % of its acceleration. The shared profile takes 3.074 s and keeps both axes within their limits. The common time can be longer than every axis's own fastest time.

## 3. The S-curve: limiting jerk

To remove the infinite jerk, make the acceleration ramp up and down at a limited rate, $|\dddot q| \le j_{max}$. The acceleration plot becomes a trapezoid instead of a rectangle, the velocity's corners round off into an S, and the move has seven segments:

| Segment | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---------|---|---|---|---|---|---|---|
| Jerk | $+j$ | 0 | $-j$ | 0 | $-j$ | 0 | $+j$ |
| Duration | $T_j$ | $T_a - 2T_j$ | $T_j$ | $T_v$ | $T_j$ | $T_a - 2T_j$ | $T_j$ |
| What happens | acceleration builds | constant $a_{max}$ | acceleration fades | cruise | braking builds | constant $-a_{max}$ | braking fades |

When the move is long enough to reach both $a_{max}$ and $v_{max}$:

$$T_j = \frac{a_{max}}{j_{max}}, \qquad T_a = T_j + \frac{v_{max}}{a_{max}}, \qquad T_v = \frac{|\Delta|}{v_{max}} - T_a, \qquad T = 2T_a + T_v.$$

Shorter moves drop phases. If $v_{max} j_{max} < a_{max}^2$, the velocity limit arrives before the acceleration limit. Then segments 2 and 6 vanish and $T_j = \sqrt{v_{max}/j_{max}}$. If $T_v$ comes out negative, the move is too short to cruise. The peak velocity then solves $v^2 + v\,a^2/j - a|\Delta| = 0$. If that velocity is too small even to reach $a_{max}$, the profile is pure jerk, with $T_j = (|\Delta|/2j)^{1/3}$. In every case the distance is $v_{peak}(T_a + T_v)$, the same "area under the velocity" as the trapezoid. Evaluate the profile by integrating the piecewise-constant jerk exactly, one segment at a time.

**The price of smoothness.** Here is the same 90° move with tighter and tighter jerk limits:

| $j_{max}$ (°/s³) | Duration | Jerk phase $T_j$ | Reaches $a_{max}$? | Extra time |
|------------------|----------|-------------------|--------------------|-----------|
| 10 000 000 | 0.950 s | 0.0 ms | yes | 0.0 % |
| 40 000 | 0.960 s | 10 ms | yes | 1.1 % |
| 16 000 | 0.975 s | 25 ms | yes | 2.6 % |
| 8 000 | 1.000 s | 50 ms | yes | 5.3 % |
| 4 000 | 1.054 s | 100 ms | yes | 10.9 % |
| 2 000 | 1.170 s | 200 ms | yes | 23.1 % |
| 1 000 | 1.423 s | 356 ms | no (356 °/s²) | 49.8 % |

Moderate jerk limits are cheap. Look at the top four rows: while the S-curve still cruises, the extra time is exactly $T_j$. There's a neat reason for this, and it's the key to the rest of the lesson.

### An S-curve is a filtered trapezoid

Take a trapezoid's acceleration, a rectangle pulse of width $v/a$, and smear it with a **moving average** of length $T_j$. Each instant of the result is the average of the last $T_j$ seconds of the original. A rectangle averaged this way gains sloped sides of duration $T_j$, and that is exactly the S-curve's acceleration pulse: segments 1–3. So

$$\ddot q_{S}(t) = \frac{1}{T_j}\int_{t - T_j}^{t} \ddot q_{trap}(\tau)\,d\tau,$$

exactly, for the trapezoid with the same $a_{max}$ and $v_{max}$. Every pulse starts at the same moment as the trapezoid's, keeps its area (the velocity change), and ends $T_j$ later. That is where the exact "extra time = $T_j$" comes from. In frequency terms, a moving average of length $T_j$ multiplies every frequency $f$ in the command by

$$\left|\frac{\sin(\pi f T_j)}{\pi f T_j}\right|,$$

which is **zero at $f = 1/T_j$**, and at its multiples. An S-curve whose jerk phase lasts exactly one period of a vibration mode puts no energy into that mode. A short jerk phase barely filters anything at the mode's frequency.

## 4. Why it matters: vibration

Back to 7.1's payload on a spring, $\ddot y + 2\zeta\omega_n\dot y + \omega_n^2 y = -\ddot x(t)$, at 5 Hz with $\zeta = 0.02$. The stage carries it 0.2 m, within 0.5 m/s and 4 m/s². How much ringing is left once the stage has stopped?

| Command | Move time | Jerk phase | Residual vibration |
|---------|-----------|------------|--------------------|
| Trapezoid | 0.525 s | — | 1.515 mm |
| S-curve, $j = 80$ m/s³ | 0.575 s | 50 ms | 1.365 mm |
| S-curve, $j = 12.5$ m/s³ (tuned) | 0.800 s | 200 ms = 1 period | **0.001 mm** |
| Trapezoid + ZV shaper | 0.625 s | — | 0.003 mm |
| Trapezoid + ZVD shaper | 0.725 s | — | 0.002 mm |

In theory the tuned S-curve and both shapers leave exactly zero. The few micrometres they show here are the simulation's time step. A "smooth" S-curve with a 50 ms jerk phase removes only 10 % of the ringing. Smoothness by itself is not the point. With the jerk phase tuned to the 200 ms period, the ringing practically disappears, as the filter argument predicts. But this costs time: the tuned S-curve's lower jerk also lowers the peak acceleration it reaches (2.5 of the 4 m/s²).

## 5. Input shaping

The last two rows reach the same goal another way. Hit an undamped oscillator with an impulse and it rings. Hit it with a second, equal impulse half a period later and the second ringing is exactly out of phase with the first, so the two cancel. With damping, the first ringing has decayed a little by then, so the second impulse is made a little smaller. That is the **zero-vibration (ZV) shaper**. With $\omega_d = \omega_n\sqrt{1-\zeta^2}$ and $K = e^{-\zeta\pi/\sqrt{1-\zeta^2}}$:

$$A = \frac{[1,\ K]}{1 + K}, \qquad t = \left[0,\ \frac{\pi}{\omega_d}\right].$$

The amplitudes sum to 1. **Convolve** any command with these impulses. This means running it twice, once scaled by $A_1$ and once by $A_2$ and delayed by half a period, and adding the two. Every part of the command now arrives in cancelling pairs, so the whole command leaves no vibration in that mode. The move still ends in the same place, and it takes half a period longer, 100 ms here.

ZV has one weakness: it cancels exactly one frequency. Convolving ZV with itself gives the **ZVD shaper**, which also has zero slope at that frequency, so small errors in $\omega_n$ barely matter:

$$A = \frac{[1,\ 2K,\ K^2]}{(1+K)^2}, \qquad t = \left[0,\ \frac{\pi}{\omega_d},\ \frac{2\pi}{\omega_d}\right].$$

It costs a full period instead of half. The difference shows when the payload doesn't ring at the frequency you designed for:

| Actual frequency | Error | Trapezoid | Tuned S-curve | ZV shaper | ZVD shaper |
|------------------|-------|-----------|---------------|-----------|------------|
| 3.5 Hz | −30 % | 27.35 mm | 4.88 mm | 11.63 mm | 5.28 mm |
| 4.0 Hz | −20 % | 20.53 mm | 1.63 mm | 6.17 mm | 1.91 mm |
| 4.5 Hz | −10 % | 9.73 mm | 0.20 mm | 1.50 mm | 0.22 mm |
| 5.0 Hz | 0 | 1.51 mm | 0.001 mm | 0.007 mm | 0.004 mm |
| 5.5 Hz | +10 % | 5.59 mm | 0.11 mm | 0.83 mm | 0.13 mm |
| 6.0 Hz | +20 % | 5.98 mm | 0.46 mm | 1.86 mm | 0.54 mm |
| 6.5 Hz | +30 % | 4.02 mm | 0.64 mm | 1.82 mm | 0.78 mm |

All three still beat the plain trapezoid everywhere. With a 20 % error, ZV leaves 1.9 mm while ZVD and the tuned S-curve leave about 0.5 mm. A real robot's modes shift with pose and payload, so robust shapers such as ZVD, or still more robust ones, are the common choice in practice. Shaping also works on *any* command, including a joystick or a teleoperation stream. The S-curve trick only applies to planned moves.

**Picking a profile, in practice.** Use a trapezoid when speed matters and the mechanism is stiff. Use an S-curve with a modest jerk limit as the general default, since it costs little time and saves the gearboxes from shocks. When a known, lightly damped mode rings, filter for it: tune the S-curve's jerk time to the period, or shape the command with ZVD.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the Profile Lab](tool.html) (works on the course website). **Profiles**: a trapezoid, an S-curve and a quintic within the same limits, with position, velocity, acceleration and jerk plotted together and linked to a moving axis; drag the limits and watch the phases appear and disappear. **Shaping** compares a trapezoid, an S-curve and ZV- and ZVD-shaped commands carrying a springy payload. You can set the frequency the command was designed for apart from the payload's real one. **Sync**: move an XY gantry to a goal you drag, with each axis on its own fastest profile or synchronised, and see the hand's path.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Using the cruise formula on a short move | Negative cruise time, a profile that overshoots | Check $\lvert\Delta\rvert < v_{max}^2/a_{max}$ first: it's a triangle |
| Timing each axis separately | Axes finish at different times; a dog-leg path | Synchronise: one shared profile $s(t)$ within the tightest $v_{max,i}/\lvert\Delta_i\rvert$ and $a_{max,i}/\lvert\Delta_i\rvert$ |
| Copying the slowest axis's timing to axes with different limits | Another axis silently exceeds its acceleration limit | Use the shared-profile method, which checks every axis |
| Assuming any S-curve stops vibration | Still ringing after a "smooth" move | Make the jerk phase match the mode's period, or shape the command |
| Designing a ZV shaper for a frequency you don't know well | Shaping works on the bench, rings in the field | Measure the mode; use ZVD (or more robust) shapers |
| Shaping and forgetting the delay | Moves take longer than planned; timing elsewhere breaks | Add the shaper's last impulse time to the move's duration |
| Jerk limit so low the S-curve never reaches $a_{max}$ | Moves suddenly much slower | Check which phases exist; raise $j_{max}$ or accept the time |

---

## Check your understanding

<details>
<summary>1. A joint moves 60° within 90 °/s and 360 °/s². What is the fastest trapezoid's duration? How does it compare to 7.1's fastest cubic (1.0 s)?</summary>

$v_{max}^2/a_{max} = 22.5° < 60°$, so it reaches cruise. $t_a = 90/360 = 0.25$ s, $t_c = 60/90 - 0.25 = 0.417$ s, and $T = 0.917$ s, about 8 % faster than the cubic.

</details>

<details>
<summary>2. The same joint, with the same limits, moves only 10°. What does the profile look like?</summary>

$10° < 22.5°$, so it's a triangle. $t_a = \sqrt{10/360} = 0.167$ s, $T = 0.333$ s, and the peak velocity is only $360 \times 0.167 = 60$ °/s, never reaching the 90 °/s limit.

</details>

<details>
<summary>3. Adding a jerk limit to a cruising trapezoid makes it exactly $T_j = a/j$ longer. Why exactly that?</summary>

The S-curve's acceleration is the trapezoid's acceleration passed through a moving average of length $T_j$. Averaging over the last $T_j$ seconds stretches every pulse by $T_j$ and leaves its area, the velocity change, unchanged. The whole move therefore ends $T_j$ later.

</details>

<details>
<summary>4. A gripper rings at 8 Hz with almost no damping. Write down its ZV and ZVD shapers. How much time does each add?</summary>

With $\zeta \approx 0$, $K = 1$ and half a period is 62.5 ms. ZV: amplitudes $[0.5, 0.5]$ at $[0, 62.5]$ ms, adding 62.5 ms. ZVD: $[0.25, 0.5, 0.25]$ at $[0, 62.5, 125]$ ms, adding 125 ms.

</details>

<details>
<summary>5. You only know the payload's frequency to within ±20 %. Which command do you pick, going by the simulation?</summary>

ZVD or a tuned S-curve. At a 20 % error they leave about 0.5 mm, against 1.9 mm for ZV and 6 mm for the plain trapezoid. ZVD adds a full period to the move. It works with any command, so choose it if the motion comes from elsewhere, for example a teleoperator.

</details>

---

## Your turn

### 1. Run the simulation
```bash
python modules/07-trajectory/02-velocity-profiles/sim/profiles_sim.py
```

It prints all five acts and animates three payloads side by side: a trapezoid, the tuned S-curve and a ZV-shaped trapezoid. It also plots the profiles, the deflection over time, and how each command copes with a frequency error. Try:

```bash
# a floppier payload: the tuned S-curve and the shapers retune themselves
python modules/07-trajectory/02-velocity-profiles/sim/profiles_sim.py --fn 3

# a different hand-picked jerk limit in act 4
python modules/07-trajectory/02-velocity-profiles/sim/profiles_sim.py --jmax 400

# just the numbers
python modules/07-trajectory/02-velocity-profiles/sim/profiles_sim.py --headless
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/07-trajectory/02-velocity-profiles
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `trapezoid_times` | The phases of the fastest trapezoid, and the triangle case |
| 2 | `trapezoid_eval` | Position, velocity and acceleration along it |
| 3 | `trapezoid_for_duration` | The cruise speed that takes exactly $T$ |
| 4 | `sync_axes` | Several axes on one timing: a straight line in joint space |
| 5 | `scurve_times` | The seven segments of a jerk-limited profile |
| 6 | `scurve_eval` | Integrating piecewise-constant jerk |
| 7 | `zv_shaper` | Two impulses that cancel a mode |
| 8 | `zvd_shaper` | Three impulses, robust to frequency errors |
| 9 | `shape` | Convolving a command with a shaper |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- L. Biagiotti and C. Melchiorri, *Trajectory Planning for Automatic Machines and Robots*, Springer: trapezoidal and double-S profiles with every case, and trajectories as filters.
- M. W. Spong, S. Hutchinson and M. Vidyasagar, *Robot Modeling and Control*, Wiley: Chapter on trajectory planning, LSPB and minimum-time trajectories.
- K. M. Lynch and F. C. Park, *Modern Robotics*, Cambridge University Press (free online): Chapter 9.2, on trapezoidal and S-curve time scaling.
- N. C. Singer and W. P. Seering, "Preshaping command inputs to reduce system vibration", *ASME Journal of Dynamic Systems, Measurement, and Control*, 1990: the paper behind ZV and ZVD shapers.
- W. Singhose, "Command shaping for flexible systems: a review of the first 50 years", *International Journal of Precision Engineering and Manufacturing*, 2009.

**Previous:** [7.1 Point-to-point: cubic and quintic polynomials](../01-polynomials/) · **Next:** [7.3 Splines through waypoints](../03-splines/)
