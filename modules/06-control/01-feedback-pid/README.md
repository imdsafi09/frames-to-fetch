# 6.1 Feedback and PID

Module 5 worked out how a robot moves when torques are applied to it. Control turns that around: which torques make the robot move the way we want? This lesson starts with one joint and the most widely used controller in robotics, and in all of engineering: **PID**. Nearly every servo motor, drone, industrial arm and quadruped runs PID loops somewhere, often at a few kilohertz, right next to the motor.

PID fits in one line, but making it work on a real joint takes more: choosing gains from the dynamics, knowing when the loop goes unstable, and handling the details that decide whether the joint is crisp or noisy: gravity, torque limits, encoder resolution and sample rate.

> **Learning objectives.** By the end of this lesson you can:
> - explain why feedback works where open-loop commands fail
> - choose PD gains by placing the closed-loop poles, and predict overshoot and settling time from ζ and ωn
> - read stability from the poles, and from Routh–Hurwitz without computing them
> - explain why a constant load leaves a PD loop short of its target, and how the integral term fixes it
> - implement a discrete PID controller with derivative on the measurement, a derivative filter and anti-windup
> - judge how fast a control loop must be sampled

---

## 1. Why feedback

The plant in this lesson is a single robot joint: a link on a motor that we command in torque, as in Lesson 5.1. With $J$ the inertia the joint sees (the link plus the motor's rotor, reflected through the gearbox), $b$ the viscous friction, and $\tau_{\text{load}}$ everything else (gravity, a payload, contact):

$$
J\ddot\theta + b\dot\theta = \tau + \tau_{\text{load}} .
$$

The numbers used throughout: $J = 0.05$ kg·m², $b = 0.1$ N·m·s/rad, a 1 kg link with its centre of mass 0.2 m from the joint, so gravity pulls with $\tau_{\text{load}} = -mgl_c\cos\theta$, up to 1.96 N·m with the link horizontal. The motor delivers at most ±5 N·m.

**Open loop** means computing the torque from a model and hoping: to hold the link horizontal, command exactly 1.96 N·m. Get the mass 10% wrong, or pick up a payload, and the link drifts away, with nothing to notice. **Closed loop** means measuring the angle with an encoder, comparing it with the setpoint $r$, and letting the error

$$
e = r - \theta
$$

decide the torque. Whatever the cause of an error (a wrong model, a disturbance, a payload), the controller sees it and pushes against it. That robustness to what we don't know is the whole point of feedback.

In the Laplace domain the joint is the transfer function from torque to angle

$$
P(s) = \frac{\Theta(s)}{T(s)} = \frac{1}{s\,(Js + b)} ,
$$

and a controller $C(s)$ that computes the torque from the error closes the loop. The closed-loop behaviour is set by the roots of $1 + C(s)P(s) = 0$: the **closed-loop poles**.

---

## 2. P and PD control: a spring and a damper

**Proportional control**, $\tau = K_p e$, acts like a torsional spring of stiffness $K_p$ pulling the link towards the setpoint. With only the joint's little friction to damp it, the link overshoots and rings.

**PD control** adds a damper. The derivative of the error is $\dot e = \dot r - \dot\theta$; for a constant setpoint it's just $-\dot\theta$:

$$
\tau = K_p\,(r - \theta) - K_d\,\dot\theta .
$$

Put it into the joint's equation (no load for now) and the closed loop is a mass–spring–damper:

$$
J\ddot\theta + (b + K_d)\,\dot\theta + K_p\,\theta = K_p\, r ,
\qquad\text{characteristic polynomial}\quad J s^2 + (b + K_d)\,s + K_p .
$$

Compare with the standard second-order form $s^2 + 2\zeta\omega_n s + \omega_n^2$, and the gains follow from the **natural frequency** $\omega_n$ (how fast) and the **damping ratio** $\zeta$ (how much it rings) that we want (exercise 1):

$$
K_p = J\,\omega_n^2, \qquad K_d = 2\zeta\omega_n J - b .
$$

This is **pole placement**: choose where the poles should be, and solve for the gains. For $\omega_n = 10$ rad/s and $\zeta = 0.7$ the joint needs $K_p = 5.0$ N·m/rad and $K_d = 0.60$ N·m·s/rad.

**What ζ and ωn mean for a step.** For $\zeta < 1$ the step response overshoots by a fraction, peaks at a time, and settles into a 2% band after roughly (exercise 2)

$$
\text{overshoot} = e^{-\zeta\pi/\sqrt{1-\zeta^2}}, \qquad
t_{\text{peak}} = \frac{\pi}{\omega_n\sqrt{1-\zeta^2}}, \qquad
t_{\text{settle}} \approx \frac{4}{\zeta\omega_n} .
$$

The simulation checks these on a 1 rad step of the joint (no gravity, no torque limit), $\omega_n = 10$ rad/s:

| ζ | Overshoot, formula / simulated | Peak time | Settling time (2%) |
|---|---|---|---|
| 0.3 | 37.2% / 37.5% | 0.33 s / 0.33 s | 1.33 s / 1.12 s |
| 0.5 | 16.3% / 16.3% | 0.36 s / 0.36 s | 0.80 s / 0.80 s |
| 0.7 | 4.6% / 4.5% | 0.44 s / 0.44 s | 0.57 s / 0.59 s |
| 1.0 | 0 / 0 | none | 0.40 s / 0.59 s |

Overshoot and peak time are exact; the settling formula follows the decay envelope, so it's only an estimate, cautious at low damping and too short near $\zeta = 1$. $\zeta \approx 0.7$ is a popular choice: fast, with a few percent of overshoot.

**Poles in the s-plane.** The poles of the PD loop are $s = -\zeta\omega_n \pm j\,\omega_n\sqrt{1-\zeta^2}$ (exercise 3). Their distance from the origin is $\omega_n$, the cosine of their angle from the negative real axis is $\zeta$, their real part sets how fast the response decays, and their imaginary part how fast it oscillates. Poles in the left half-plane decay; a single pole in the right half-plane makes the loop unstable.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the PID Tuner](tool.html) (works on the course website). **Step response**: tune $K_p$, $K_i$ and $K_d$ and lift the link against gravity, with a torque limit and anti-windup you can turn off. **Poles**: drag the poles in the s-plane and watch the gains and the step response follow, then add integral gain until a pole crosses into the right half-plane. **Practical**: an encoder's resolution, a derivative filter and the sample rate, and what each does to the torque.

---

## 3. Steady-state error and the integral

Now let gravity in. With a constant load $\tau_{\text{load}}$ the PD loop settles where its spring balances the load, short of the target by

$$
e_{\text{ss}} = -\frac{\tau_{\text{load}}}{K_p} .
$$

Stiffer gains shrink the error but never remove it. For our joint the "load" is gravity, which depends on the angle; lifting the link from −30° to +30°, PD stops 22.3° short, where $K_p \times 22.3° = 1.94$ N·m equals $mgl_c\cos(7.7°)$.

**Integral action** removes it. Add a torque proportional to the accumulated error:

$$
\tau = K_p\, e + K_i \int_0^t e\,dt' + K_d\,\dot e .
$$

As long as any error remains, the integral keeps growing, and with it the torque; the loop can only come to rest when $e = 0$, with the integral term holding exactly the torque the load needs. The same move with each controller, $K_p = 5$, $K_d = 0.6$, $K_i = 10$:

| Controller | Overshoot | Rise time (10–90%) | Settling time (2%) | Left short by |
|---|---|---|---|---|
| P | 12.4% | 0.16 s | never | 22.2°, and still ringing |
| PD | 0 | never reaches 90% | never | 22.3° |
| PID | 5.7% | 0.27 s | 0.89 s | 0.00° |
| PD + gravity feed-forward | 2.9% | 0.23 s | 0.62 s | 0.00° |

The last row takes another route: it adds the gravity torque at the target, $\tau_{ff} = mgl_c\cos r$, computed from a model, to the PD torque. When the model is right, feed-forward is faster and cleaner than waiting for an integral to build up; when it's wrong, the integral mops up what's left. Real robot controllers use both. Lesson 6.3 builds on this, with the full gravity model $g(q)$ of a multi-joint arm.

---

## 4. Integral gain and stability

The integral adds a third pole. The closed-loop characteristic polynomial becomes a cubic:

$$
J s^3 + (b + K_d)\,s^2 + K_p\,s + K_i = 0 .
$$

You can find its roots numerically (exercise 3), but the **Routh–Hurwitz criterion** says whether they're all in the left half-plane straight from the coefficients (exercise 4). A cubic $a_3s^3 + a_2s^2 + a_1s + a_0$ with $a_3 > 0$ is stable exactly when every coefficient is positive and

$$
a_2\,a_1 > a_3\,a_0 \quad\Longrightarrow\quad (b + K_d)\,K_p > J\,K_i .
$$

Too much integral gain destabilises the loop: here, anything above $K_i = 0.7 \times 5 / 0.05 = 70$. The simulation steps the joint at four integral gains:

| $K_i$ | Closed-loop poles | Error after 8 s |
|---|---|---|
| 10 | −5.51 ± 6.07j, −2.98 | $3.5 \times 10^{-12}$ rad |
| 35 | −1.62 ± 7.90j, −10.75 | $1.9 \times 10^{-7}$ rad |
| 60 | −0.36 ± 9.50j, −13.28 | $4.4 \times 10^{-3}$ rad |
| 80 | **+0.32** ± 10.45j, −14.64 | 1.9 rad, growing |

As $K_i$ grows, the complex pair slides towards the imaginary axis: the response rings longer and longer, and past 70 it grows instead of decaying. A good starting point is a small $K_i$, with the third pole slower than the PD pair: it then slowly removes the steady error without disturbing the response much.

---

## 5. Measuring a step response

Controllers are compared on a few numbers read off a step response (exercise 5):

- **Overshoot**: how far past the target the response goes, as a fraction of the step.
- **Rise time**: from 10% to 90% of the step, a measure of speed.
- **Settling time**: when the response enters a band around the target (2% of the step here) and stays there.
- **Steady-state error**: what's left at the end.

These pull against each other. A faster rise usually costs overshoot, and removing steady-state error with an integral can cost settling time. Tuning means choosing among them for the task: a pick-and-place arm wants a short settling time, a camera gimbal wants no overshoot.

---

## 6. PID in practice

A controller running on a microcontroller works in discrete time: every $\Delta t$ (1 ms here) it reads the encoder, computes a torque and holds it until the next sample (exercise 6):

$$
e_k = r_k - y_k, \qquad
I_k = I_{k-1} + e_k\,\Delta t, \qquad
u_k = K_p\, e_k + K_i\, I_k - K_d\,\frac{y_k - y_{k-1}}{\Delta t} .
$$

Four details separate a textbook PID from one that works on a robot.

**Derivative on the measurement.** If the derivative acts on the error, a step in the setpoint makes $\dot e$ infinite for one sample, a torque spike called **derivative kick**. Using $-\dot y$ instead gives the same damping without the kick, which is why the formula above differentiates $y$, not $e$.

**Filtering the derivative.** An encoder measures in counts: a 4096-count encoder has a resolution of 5.3 arc-minutes, and one count arriving within a 1 ms sample looks like a velocity of 1.53 rad/s. Multiplied by $K_d$, every count becomes a torque spike, and the motor buzzes. A first-order low-pass filter on the derivative (exercise 7), $\tau_f\dot d + d = \dot y$, spreads each spike over about $\tau_f$. The joint holding still at +30° with each filter:

| Filter $\tau_f$ | Torque chatter at rest (standard deviation) | Overshoot |
|---|---|---|
| none | 0.657 N·m | 4.9% |
| 2 ms | 0.169 N·m | 5.2% |
| 5 ms | 0.082 N·m | 4.6% |
| 10 ms | 0.040 N·m | 3.7% |
| 20 ms | 0.023 N·m | 2.7% |

A few milliseconds of filtering cut the chatter by a factor of 8 and barely touch the response, because the loop (oscillating with a period of about 0.9 s) is far slower than the filter. Too much filtering, though, delays the damping and eventually destabilises the loop.

**Saturation and integrator windup.** A motor has a torque limit. During a big move it saturates; the error stays large for a long time, and the integral keeps accumulating, or **winds up**. When the link finally arrives, the stored integral drives it far past the target, and it takes the opposite error for just as long to unwind. **Anti-windup** stops this. The simplest form is conditional integration (exercise 8): don't integrate while the output is saturated and the error would push it further into the limit. A 150° move (−90° to +60°) with the torque limited to ±3 N·m and $K_i = 15$:

| | Overshoot | Highest angle | Settling time |
|---|---|---|---|
| without anti-windup | 81.5% | 182.3° | 3.76 s |
| with anti-windup | 14.4% | 81.6° | 1.56 s |

Without anti-windup the arm swings right over the top. Exercise 9 puts the pieces together into a closed-loop simulation.

**Sample rate.** Sampling and holding delays the torque by about half a sample period, and delay eats damping. A stiffer PD loop ($\omega_n = 20$ rad/s, $K_p = 20$, $K_d = 1.30$) sampled ever more slowly, on a 10° step:

| Sample period | $\omega_n\,\Delta t$ | Overshoot | Settling time |
|---|---|---|---|
| 1 ms | 0.02 | 4.4% | 0.29 s |
| 10 ms | 0.20 | 2.7% | 0.24 s |
| 20 ms | 0.40 | 0.2% | 0.12 s |
| 30 ms | 0.60 | 10.6% | 0.41 s |
| 40 ms | 0.80 | 30.8% | 2.50 s |
| 50 ms | 1.00 | unstable | |

Up to about 20 ms the loop barely notices (the coarser finite-difference derivative even adds a little damping); beyond that the delay takes over. A common rule is to sample 20 to 30 times faster than the loop's natural frequency. Joint controllers run at 1 to 10 kHz, which leaves room for much stiffer gains than these.

**Tuning by hand.** Without a model, a common recipe is: raise $K_p$ until the response is fast but rings; add $K_d$ until the ringing is damped; then add a small $K_i$ to remove the steady error, and stop before the overshoot grows. Classic rules such as Ziegler–Nichols (find the $K_p$ at which the loop oscillates steadily, then scale from it) give aggressive starting points that usually need softening. With a model, pole placement as in Section 2 gets you there directly.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Derivative on the error | A torque spike every time the setpoint jumps | Differentiate the measurement: $-K_d\,\dot y$ |
| Raw finite-difference derivative of an encoder | Buzzing motor, hot driver, torque chatter | Low-pass filter the derivative (a few ms) |
| No anti-windup with a torque limit | Big overshoot after long moves, slow recovery | Conditional integration or back-calculation |
| Integral gain too high | Slow oscillation that grows, or rings for seconds | Keep $K_i$ well below $(b + K_d)K_p/J$; add it last |
| Integral used to fight a known load | Slow, overshooting response to every move | Feed-forward the model (gravity), let the integral fix the rest |
| Gains tuned at one sample rate, run at another | A loop that was fine is suddenly oscillating | Sample 20–30× faster than ωn; retune if the rate changes |
| Forgetting that $\Delta t$ appears in the discrete gains | Wildly different behaviour after changing the loop rate | Keep $\Delta t$ explicit: $K_i\,\Delta t$, $K_d/\Delta t$ |

---

## Check your understanding

<details>
<summary>1. A PD-controlled joint with J = 0.02 kg·m² and b = 0.05 N·m·s/rad should respond with ωn = 20 rad/s and ζ = 0.7. Which gains, and what overshoot should you expect?</summary>

$K_p = J\omega_n^2 = 0.02 \times 400 = 8$ N·m/rad and $K_d = 2\zeta\omega_n J - b = 2 \times 0.7 \times 20 \times 0.02 - 0.05 = 0.51$ N·m·s/rad. The overshoot is $e^{-0.7\pi/\sqrt{0.51}} \approx 4.6\%$.

</details>

<details>
<summary>2. The same arm holds a 0.5 N·m payload torque under PD with Kp = 8 N·m/rad. How far does it sag? What happens if you double Kp?</summary>

$0.5 / 8 = 0.0625$ rad, about 3.6°. Doubling $K_p$ halves the sag to 1.8°, but it never reaches zero, and the stiffer loop is faster and needs more damping to keep the same $\zeta$. Only an integral term (or feed-forward of the known load) removes the sag.

</details>

<details>
<summary>3. With Kp = 8 and Kd = 0.51 on that joint, what is the largest Ki that keeps the loop stable?</summary>

Routh–Hurwitz: $(b + K_d)K_p > J K_i$, so $K_i < (0.05 + 0.51) \times 8 / 0.02 = 224$ N·m/(rad·s). In practice you'd use a small fraction of that.

</details>

<details>
<summary>4. Why does a long move against a torque limit overshoot so much more with an integral term than without one?</summary>

While the motor is saturated, the error stays large and the integral accumulates it, although the extra torque can't be delivered. When the link reaches the target, the integral still holds all that accumulated error and keeps pushing, carrying the link past the target until an opposite error has unwound it. Anti-windup stops the integral from growing while the output is saturated.

</details>

<details>
<summary>5. A controller runs at 100 Hz on a loop with ωn = 20 rad/s. Is that fast enough? What would you expect at 20 Hz?</summary>

At 100 Hz, $\omega_n\Delta t = 0.2$: about 30 samples per natural period ($2\pi/\omega_n \approx 0.31$ s), comfortably fast. At 20 Hz, $\omega_n\Delta t = 1$: the hold's delay of about 25 ms is a large part of the loop's dynamics, and in the simulation that loop goes unstable.

</details>

---

## Your turn

### 1. Run the simulation
The simulation places the poles of the joint, checks the step-response formulas, lifts the link with P, PD, PID and feed-forward, pushes the integral gain past the stability limit, and tests windup, encoder noise and sample rate.

```bash
python modules/06-control/01-feedback-pid/sim/pid_joint_sim.py
```

Predict **before** you run it: how far short of +30° will PD stop? What happens to a 150° move without anti-windup? Then experiment:

```bash
# more integral gain: faster droop removal, but watch the overshoot
python modules/06-control/01-feedback-pid/sim/pid_joint_sim.py --ki 30

# a weaker motor: everything saturates longer
python modules/06-control/01-feedback-pid/sim/pid_joint_sim.py --umax 2.5

# just the numbers
python modules/06-control/01-feedback-pid/sim/pid_joint_sim.py --headless
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/06-control/01-feedback-pid
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `pd_gains` | Pole placement for a PD-controlled joint |
| 2 | `second_order_specs` | Overshoot, peak time and settling time from ζ and ωn |
| 3 | `closed_loop_poles` | The roots of the closed-loop characteristic polynomial |
| 4 | `is_stable` | Routh–Hurwitz for the PID loop |
| 5 | `step_metrics` | Overshoot, rise time, settling time, steady-state error |
| 6 | `pid_step` | A discrete PID with the derivative on the measurement |
| 7 | `filtered_derivative` | Low-pass filtering the derivative |
| 8 | `pid_step_antiwindup` | Torque limit and conditional integration |
| 9 | `simulate_joint` | The closed loop: controller and joint together |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- K. J. Åström and R. M. Murray, *Feedback Systems: An Introduction for Scientists and Engineers*, Princeton University Press (free online): Chapters 10–11 on PID and its implementation.
- K. J. Åström and T. Hägglund, *Advanced PID Control*, ISA, 2006: derivative filtering, windup, tuning rules.
- G. F. Franklin, J. D. Powell and A. Emami-Naeini, *Feedback Control of Dynamic Systems*, Pearson: poles, Routh–Hurwitz, and the step-response specifications.
- K. M. Lynch and F. C. Park, *Modern Robotics*, Cambridge University Press, 2017: Chapter 11 (robot control), from a single joint to the whole arm.

**Previous:** [5.4 Physics engines: PyBullet / MuJoCo basics](../../05-dynamics/04-physics-engines/) · **Next:** [6.2 State space, stability, LQR](../02-state-space-lqr/)
