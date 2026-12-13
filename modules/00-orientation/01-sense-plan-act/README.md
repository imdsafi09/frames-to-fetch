# 0.1 What a robot is: sense, plan, act

A dishwasher runs a fixed program: it doesn't care where the plates are. A robot vacuum does care where the sofa is. It finds out, decides where to go, moves, and finds out again. That loop is what makes a machine a robot:

- **Sense:** measure the world and the robot itself (wheel encoders, cameras, lidar, force sensors);
- **Plan:** decide what to do, from the measurements and from what the robot knows (a map, a model, a goal);
- **Act:** move (motors, wheels, joints, grippers), which changes the world and so the next measurements.

This lesson runs that loop on the simplest robot there is, shows what each part buys, and then maps the course onto it. Every lesson after this one makes one part of the loop better.

> **Learning objectives.** By the end of this lesson you can:
> - say what makes a machine a robot, and draw the sense–plan–act loop
> - explain why a robot that doesn't keep sensing drifts away from its plan
> - describe what the sensing rate, latency and controller gain each do to a feedback loop
> - say when reacting is enough and when a robot has to plan
> - find your way around this course: which module answers which question, and what each lesson needs first

---

## 1. The loop

Here is the loop as code. It runs on every robot in this course, from a two-link arm to the capstone's mobile manipulator:

```python
while not reached(goal):
    z = sense()                  # measure: noisy, and a little late
    estimate = update(z)         # what the robot believes about itself and the world
    command = plan(estimate)     # what to do about it
    act(command)                 # move: never quite as commanded
```

The robot in this lesson is a wheeled base described by its **pose** $(x, y, \theta)$ and driven by a **command** $(v, \omega)$: a forward speed and a turning rate (Lesson 8.1 derives this "unicycle" model). Each step of $\Delta t$ moves it

$$x \leftarrow x + v\,\Delta t \cos\theta, \qquad y \leftarrow y + v\,\Delta t \sin\theta, \qquad \theta \leftarrow \theta + \omega\,\Delta t .$$

The simplest plan is to head for the goal: turn in proportion to the heading error $e$, and drive in proportion to the distance $d$:

$$e = \operatorname{wrap}\!\big(\operatorname{atan2}(\Delta y, \Delta x) - \theta\big),$$

$$\omega = k_\omega\, e, \qquad v = \min(v_\text{max},\, k_v d)\, \max(0, \cos e).$$

The $\cos e$ factor stops the robot driving away from a goal behind it while it turns. $\operatorname{wrap}$ keeps the angle in $(-\pi, \pi]$, so that the robot turns the short way round. Forgetting it is the most common bug in robotics code.

The real robot in the simulation differs from this model, as real robots do. Its turning is biased by 0.03 rad/s, as if one wheel were a little bigger than the other, and its wheels slip by about 5 %. Its pose sensor, like a motion-capture system or GPS, has a few centimetres of noise.

---

## 2. Why keep sensing

The robot drives a square tour of a room, 3 m by 2 m, two ways (20 runs each):
- **Open loop:** work out every command in advance from the model (turn this far, drive this far) and play them back without looking;
- **Closed loop:** sense 10 times a second and steer with the controller above.

| Loop | Error at the corners (mean) | Back at the start (mean, worst) |
|---|---|---|
| Open loop: every command planned first | 85.1 cm | 128.2 cm, 139.1 cm |
| Closed loop: sense at 10 Hz | 9.0 cm | 9.2 cm, 12.6 cm |

The open-loop plan is exactly right for the model and wrong for the robot: a small turning bias bends every straight leg, and the errors build up corner by corner. **Feedback** turns "drive 3 m" into "drive until you are there". The remaining error is the size of the sensor's noise plus the 8 cm at which the robot counts a corner as reached.

This is the first theme of the whole course: **models are never exact, so robots measure and correct.** Modules 1–5 build the models; Modules 6–12 measure and correct.

---

## 3. How often, how late, how hard

Closing the loop raises three questions. The simulation answers each with 20 runs of the tour.

**How often to look.** Between measurements the robot predicts its pose from its model, and the prediction drifts:

| Sensing rate | Time for the tour | Mean distance from the ideal path |
|---|---|---|
| 0.2 Hz | 24.5 s | 6.5 cm |
| 0.5 Hz | 24.6 s | 3.3 cm |
| 1 Hz | 24.6 s | 2.6 cm |
| 10 Hz | 23.7 s | 2.1 cm |
| 50 Hz | 23.3 s | 1.7 cm |

Faster sensing helps until the drift between looks is smaller than the sensor's own noise; after that it buys little. Combining a model's prediction with noisy measurements properly is what Module 9 (state estimation) is about.

**How old the measurement is.** Every measurement takes time to make, send and process. If the robot treats a measurement of where it *was* as where it *is*, it corrects errors it has already corrected:

| Latency | Time for the tour | Mean distance from the path | Tours completed |
|---|---|---|---|
| 0 s | 23.7 s | 2.1 cm | 20 of 20 |
| 0.3 s | 23.9 s | 3.4 cm | 20 of 20 |
| 0.6 s | 66.9 s | 10.0 cm | 20 of 20 |
| 1.0 s | – | 319 cm | **0 of 20** |

At 0.6 s the robot overshoots each corner, turns back and overshoots again. At 1 s it never settles at all. Latency, more than noise, is what makes feedback loops unstable (Module 6). The fix is to predict the old measurement forward to the present, which is why every message in ROS carries a time stamp (Module 14).

**How hard to correct.** With the sensor's noise doubled, try different turning gains $k_\omega$:

| $k_\omega$ | Mean distance from the path | Heading-rate wiggle |
|---|---|---|
| 0.5 | 19.3 cm | 0.75 |
| 1 | 10.2 cm | 1.66 |
| 3 | 2.2 cm | 4.97 |
| 10 | 1.6 cm | 14.6 |
| 30 | 1.4 cm | 32.8 |

"Wiggle" is how much the turning command jumps around per second. A gentle controller is smooth but swings wide at the corners. A stiff one follows the path closely but passes the sensor's noise straight to the motors, and real motors and gearboxes don't like that. Every controller in this course is a choice on this trade-off, and Module 6 shows how to make it on purpose.

---

## 4. React or plan

Between the robot and its goal stands a U-shaped obstacle, open towards the robot.

- **React:** steer along the sum of a pull towards the goal and a push away from anything within 0.7 m (a potential field, Lesson 11.4). No map is needed and it responds instantly.
- **Plan:** search a grid of the room, with the obstacles grown by the robot's size, for a path to the goal (Lessons 11.1 and 11.2), then follow its corners with the same controller.

| Approach | Reached | Time | Path length |
|---|---|---|---|
| React | **no**: stuck inside the U | 60 s (gave up) | 2.29 m |
| Plan | yes | 17.1 s | 6.58 m |

The reactive robot drives straight into the U, where pulling forwards and pushing back cancel out. The planner sees the way round because it looks at the whole map, but it needs that map, and it takes time to search. Real robots do both, in layers: a planner every second or so, a reactive controller many times a second underneath it, and a safety layer (a bumper, a watchdog) under that. The capstone (15.1) is built exactly this way.

---

## 5. A map of this course

The course follows the loop. Foundations first, then each part of the loop, then putting them together:

| Modules | Question | Part of the loop |
|---|---|---|
| 0 Orientation | How does a robot work, and how do I run this course? | – |
| 1 Spatial representations | Where is everything, and in whose coordinates? | the language of all three |
| 2–4 Arm kinematics, Jacobians, statics | Where is the hand, how do I put it somewhere, how fast and how hard? | act |
| 5 Dynamics | What forces does motion take? | act (the model) |
| 6 Control | How do I make the robot do what I ask, despite errors? | act (feedback) |
| 7 Trajectory generation | How should it move from here to there? | plan |
| 8 Mobile robot kinematics | How do wheels move a robot, and how far can I trust them? | act |
| 9 State estimation | Where am I, given noisy sensors? | sense |
| 10 Mapping and SLAM | What does the world look like, and where am I in it? | sense |
| 11 Motion planning | How do I get there without hitting anything? | plan |
| 12 Perception | What do the cameras and depth sensors see? | sense |
| 13 Advanced control and learning | How do I plan ahead with constraints, or learn what I can't model? | plan and act |
| 14 Robotics software | How do real robots run all of this at once? | the loop itself |
| 15 Capstone | All of it, on one robot | everything |

You don't have to go in order. Two tracks through the course:
- **Manipulators:** 0 → 1 → 2 → 3 → 4 → 5 → 6 → 7, then 13.
- **Mobile robots:** 0 → 1 → 8 → 9 → 10 → 11 → 12, then 14.

Both meet at the capstone (15.1). The interactive tool below draws the full map, with what each module needs first.

---

## 6. How each lesson works

Every lesson has the same parts:
- **Theory** (this page): the ideas and the mathematics, written for engineering students. Linear algebra and calculus are assumed. Each idea is shown working on a robot, with numbers from the simulation.
- **An interactive tool**, embedded in the page on the course website: drag, slide and break things until the idea makes sense.
- **A simulation** (`sim/*_sim.py`): runs the lesson's experiments, prints the tables quoted in the text, and animates the robot. `--headless` prints and checks without the animation, and `--seed` repeats an experiment with different random numbers.
- **Exercises** (`exercises.py`): small functions to fill in. `pytest` checks them, and `solutions.py` has reference answers to compare with once you have tried.

Lesson 0.2 sets up the tools to run all of this; Lesson 0.3 covers the NumPy you will need.

---

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the Loop Lab](tool.html) (works on the course website). **Loop**: the robot drives the tour while the loop's three stages light up as they run; switch sensing off, and set the sensing rate, latency, noise and gain. **React or plan**: click to put the goal anywhere and compare the reactive robot with the planner. **Course map**: every module with what it needs first and what it leads to; click one to see its lessons.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---|---|---|
| Not wrapping angle differences | The robot spins the long way round, or circles the goal forever | Wrap to $(-\pi, \pi]$ every time angles are subtracted |
| Trusting the model without measuring | Errors that grow with every metre | Close the loop |
| Treating an old measurement as current | Overshoot, oscillation, instability | Time-stamp measurements and predict them forward |
| Turning the gain up to fix tracking | Jittery motors that amplify sensor noise | Filter the measurement, or accept some tracking error |
| A purely reactive robot | Stuck in corners and U-shapes | Add a planner above the reactive layer |
| Reading the course strictly in order | Slow going on the topic you actually need | Follow a track; the course map shows what each module needs |

---

## Check your understanding

<details>
<summary>1. A robot arm in a factory replays the same recorded motion all day. Is it a robot in the sense of this lesson?</summary>

Partly. It senses its own joints, and its motor controllers close the loop on joint angle, so it does follow its program accurately. It doesn't sense the world, though: if a part arrives 2 cm out of place, the arm misses it. Many industrial robots work like this, and it is why factories spend so much on fixtures that put every part in exactly the same place. Add a camera that finds the part, and the arm closes the loop on the world too.

</details>

<details>
<summary>2. The open-loop robot's error grew corner by corner, but the closed-loop robot's didn't. Why doesn't feedback let errors add up?</summary>

In open loop, each leg starts where the previous one ended, so its error is added to everything before. In closed loop, each step aims at the goal from where the robot is measured to be now. The past error is corrected instead of carried forward. What remains is the error of the current measurement and the arrival tolerance, which don't add up from leg to leg.

</details>

<details>
<summary>3. Why did a 1 s latency stop the robot from ever finishing, when 0.3 s was harmless?</summary>

In 1 s the robot turns up to 2.5 rad and drives 0.5 m. When a measurement that old arrives, the robot reacts to an error that it has already corrected, so it over-corrects. The next old measurement shows the over-correction, and the robot swings back. Once the delay is comparable to the time the controller takes to correct an error (here a few tenths of a second, set by $k_\omega = 3$), each correction lands too late and the swings grow instead of dying out. At 0.3 s the delay is still short compared with that time.

</details>

<details>
<summary>4. Why not always use the highest gain, since it tracks the path best?</summary>

Because the gain multiplies everything in the error, the sensor's noise included. At $k_\omega = 30$ the turning command jumped about 40 times as much as at $k_\omega = 0.5$. On a real robot that heats the motors, wears the gears and shakes the payload, and a stiff loop also tolerates less latency. Good controllers are as stiff as they need to be, and no stiffer.

</details>

<details>
<summary>5. The reactive robot needs no map. Why not just make reacting smarter?</summary>

People have tried: wall following, random escapes, remembering where it has been (the "Bug" algorithms and Lesson 11.4's escapes). These work in simple worlds. But a robot that only looks at its surroundings can't tell a U-shaped trap from a corridor that leads somewhere without exploring it. Deciding well needs information from beyond the robot's immediate surroundings, and a map is that information. In practice both are used: plan with the map, react to what the map doesn't know.

</details>

---

## Your turn

### 1. Run the simulation
```bash
python modules/00-orientation/01-sense-plan-act/sim/loop_sim.py
```

It prints all five experiments (about 3 s) and then animates the open- and closed-loop tours and the reactive and planned robots. Lesson 0.2 explains how to set up Python if this is your first time.

Try:

```bash
# just the numbers
python modules/00-orientation/01-sense-plan-act/sim/loop_sim.py --headless

# other random slips and noise
python modules/00-orientation/01-sense-plan-act/sim/loop_sim.py --seed 2

# save the animation
python modules/00-orientation/01-sense-plan-act/sim/loop_sim.py --save loop.gif
```

Then open `loop_sim.py` and change the robot's `bias` and `slip`, the sensor's noise, or the obstacle, and see which experiments change their story.

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/00-orientation/01-sense-plan-act
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `wrap_angle` | Angles that go round |
| 2 | `unicycle_step` | Act: one step of motion |
| 3 | `sense` | Sense: a noisy measurement |
| 4 | `go_to_goal` | Plan: head for the goal |
| 5 | `reached` | Knowing when to stop |
| 6 | `run_loop` | The loop itself |
| 7 | `open_loop_plan` | Everything decided in advance |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- K. M. Lynch and F. C. Park, *Modern Robotics: Mechanics, Planning, and Control*, Cambridge University Press, 2017, chapter 1 (free online at modernrobotics.org).
- R. Siegwart, I. R. Nourbakhsh and D. Scaramuzza, *Introduction to Autonomous Mobile Robots*, 2nd ed., MIT Press, 2011, chapter 1.
- R. A. Brooks, "A robust layered control system for a mobile robot", *IEEE Journal of Robotics and Automation*, 2(1), 1986: the classic argument for reacting over planning.
- E. Gat, "On three-layer architectures", in *Artificial Intelligence and Mobile Robots*, MIT Press, 1998: how planning and reacting were reconciled.

**Previous:** [course home](../../../) · **Next:** [0.2 Toolchain setup](../02-toolchain/)
