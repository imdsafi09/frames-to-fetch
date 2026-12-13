# 5.4 Physics engines: PyBullet / MuJoCo basics

So far in this module, every simulation integrated equations written out by hand. That works for a two-link arm in a plane. A humanoid with thirty joints, two feet that touch and leave the ground, and hands that grasp objects needs a **physics engine**: a library that reads a description of the robot and its world, works out the dynamics, finds the contacts, and steps everything forward in time.

This lesson opens one up. It uses **MuJoCo**, the engine behind much of today's robot-learning research, checks it against the equations of Lessons 5.1 to 5.3, and shows where an engine has to make choices of its own: above all, contact and friction. The exercises build the core pieces of an engine in a few lines of numpy each, so the settings you'll tune in MuJoCo or PyBullet stop being magic numbers.

> **Learning objectives.** By the end of this lesson you can:
> - describe what a physics engine does in each time step
> - write a robot model in MJCF (MuJoCo) and know its URDF (PyBullet, ROS) counterpart
> - check an engine's dynamics against your own equations, and choose its integrator and time step
> - explain penalty, impulse and constraint-based contact, and what MuJoCo's `solref` does
> - model Coulomb friction and its cone, and recognise the slip that soft contacts allow
> - turn contact forces into joint torques with $J^T f$, and compare with the engine's own numbers

---

## 1. What a physics engine does

Every time step, an engine does four things:

1. **Kinematics.** From the joint positions, compute where every body and collision shape is (Module 2).
2. **Collision detection.** Find the pairs of shapes that touch. A cheap broad phase (bounding boxes) discards far-apart pairs; a narrow phase computes, for each touching pair, the contact point, the normal and the penetration depth.
3. **Dynamics and constraints.** Compute the mass matrix and the bias forces (Lessons 5.1 and 5.2), then the contact and friction forces that keep bodies from passing through each other: the hard part.
4. **Integration.** Turn accelerations into new velocities and positions (Lesson 5.3).

**Two ways to describe a mechanism.** MuJoCo and the multibody part of PyBullet use **generalized coordinates**: the state is the joint angles $q$, so a joint can never come apart, and the equations are exactly the $M(q)\ddot q + c = \tau + J^T f$ of Lesson 5.2 with contact forces added. Many game engines use **maximal coordinates** instead: every body is a free rigid body with six degrees of freedom, and each joint is a **constraint** enforced by forces. Exercise 7 computes such a constraint force, the tension in a pendulum's rod, with a Lagrange multiplier. Because the integrator only satisfies the constraint approximately, the joint slowly drifts apart unless it's corrected: exercise 8 adds **Baumgarte stabilisation**, which makes the constraint error obey $\ddot C + 2\beta\dot C + \beta^2 C = 0$ and pulls it back.

---

## 2. Describing a robot: MJCF and URDF

An engine reads the robot from a model file. MuJoCo's format is **MJCF**. Here is the two-link arm of Lessons 5.1 and 5.2, in a vertical plane with gravity along $-z$ ([`sim/two_link_arm.xml`](sim/two_link_arm.xml), shortened):

```xml
<mujoco model="two-link arm">
  <option timestep="0.001" integrator="implicitfast"/>
  <worldbody>
    <geom name="table" type="box" pos="0.55 0 -0.13" size="0.25 0.2 0.05"/>
    <body name="link1">
      <joint name="j1" type="hinge" axis="0 -1 0"/>
      <inertial pos="0.18 0 0" mass="3.0" diaginertia="0.001 0.05 0.05"/>
      <geom type="capsule" fromto="0 0 0 0.4 0 0" size="0.025"/>
      <body name="link2" pos="0.4 0 0">
        <joint name="j2" type="hinge" axis="0 -1 0"/>
        <inertial pos="0.14 0 0" mass="2.0" diaginertia="0.001 0.02 0.02"/>
        <geom name="tip" type="sphere" pos="0.3 0 0" size="0.02"/>
      </body>
    </body>
  </worldbody>
  <actuator><motor joint="j1"/><motor joint="j2"/></actuator>
</mujoco>
```

- A **body** is a rigid link. Bodies nest: link 2 is placed 0.4 m along link 1, in link 1's frame (the kinematic chain of Module 2).
- A **joint** gives a body its freedom relative to its parent. The hinge axis is along $-y$, so a positive angle lifts the link from $+x$ towards $+z$, the same convention as $q$ in Lessons 5.1 and 5.2.
- **inertial** sets the mass, centre of mass and principal moments (Lesson 5.1). If it's left out, MuJoCo computes them from the geoms, assuming uniform density.
- A **geom** is a collision shape: sphere, capsule, box, cylinder, plane or mesh. Collision shapes are usually simpler than the visual mesh, because simple shapes make collision detection fast.
- An **actuator** maps a control input to a joint force: here, plain torque motors.

**URDF**, the format of ROS and PyBullet, says the same things in different words: `<link>` holds the `<inertial>`, `<visual>` and `<collision>` elements, and `<joint>` connects a parent link to a child link with an origin and an axis. MuJoCo can load URDF files too.

**Loading and stepping** take a few lines (MuJoCo 3 and 4):

```python
import mujoco
model = mujoco.MjModel.from_xml_path("two_link_arm.xml")   # constant: masses, geometry, options
data = mujoco.MjData(model)                                 # changing: qpos, qvel, ctrl, contacts...
data.qpos[:] = [0.5, -1.0]
data.ctrl[:] = [10.0, 2.0]          # motor torques (N·m)
mujoco.mj_step(model, data)         # one time step
```

**Check the engine against your own equations.** At 200 random states, MuJoCo's mass matrix (`mj_fullM`) agrees with Lesson 5.2's closed-form $M(q)$ to $3 \times 10^{-16}$ kg·m², its bias forces (`qfrc_bias`) with $C\dot q + g$ to $8 \times 10^{-15}$ N·m, and its inverse dynamics (`mj_inverse`) with $M\ddot q + C\dot q + g$ to $7 \times 10^{-15}$ N·m. The engine and the equations are the same physics. Checks like these, on a simple case you can work out by hand, catch most modelling mistakes: a wrong axis, a misplaced centre of mass, an inertia given about the wrong point.

---

## 3. The time step and the integrator

MuJoCo offers the integrators of Lesson 5.3, and a time step you choose (the default is 2 ms):

| `integrator` | What it is |
|---|---|
| `Euler` (the default) | Semi-implicit Euler, with joint damping treated implicitly |
| `RK4` | The classic fourth-order Runge–Kutta method |
| `implicit`, `implicitfast` | Semi-implicit Euler with the velocity-dependent forces treated implicitly, for stability with damping and fast rotation |

The simulation releases the arm straight out and lets it swing freely for 10 s. The largest energy error, as a fraction of the energy it swings with:

| Integrator | $\Delta t$ = 1 ms | $\Delta t$ = 10 ms |
|---|---|---|
| Euler | $5.5 \times 10^{-2}$ | 1.4 |
| RK4 | $6.9 \times 10^{-6}$ | $9.4 \times 10^{-3}$ |
| implicit | $6.9 \times 10^{-2}$ | 0.44 |
| implicitfast | $5.5 \times 10^{-2}$ | 1.4 |

As Lesson 5.3 warned, semi-implicit Euler doesn't keep an arm's energy well, because its kinetic energy depends on the configuration. Engines use it anyway, because once contacts and friction appear, they dominate the error, and the first-order methods handle them more robustly. RK4 is the choice for smooth, contact-free motion.

---

## 4. Contact

When two bodies touch, the engine must find a normal force $f_n$ that stops them from passing through each other. Ideally it satisfies a **complementarity** condition: the gap is never negative, the force is never pulling, and force appears only where the gap is zero,

$$
\text{gap} \ge 0, \qquad f_n \ge 0, \qquad f_n \cdot \text{gap} = 0 .
$$

Engines handle this in one of three ways.

**Penalty contact** lets the bodies overlap by a small depth $d$ and pushes them apart with a spring and damper (exercise 1):

$$
f_n = \max(0,\ k\,d + c\,\dot d) .
$$

It's simple and every contact is independent. Exercise 3 builds a whole engine step from it: gravity, a penalty contact and friction, integrated with semi-implicit Euler. The catch is the stiffness: a stiff spring keeps the overlap small but needs a time step well below $1/\omega$, $\omega = \sqrt{k/m}$ (Lesson 5.3). For a linear spring–damper with damping ratio $\zeta$, the contact lasts $\pi/\omega_d$ and the ball comes back with restitution $e = e^{-\zeta\pi/\sqrt{1 - \zeta^2}}$ (exercise 6).

**Impulse-based contact** treats a collision as instantaneous: the normal velocity jumps from $v_n$ to $-e\,v_n$, and friction removes up to $\mu$ times the normal impulse from the sliding velocity (exercise 4). Many game engines work this way: there's no overlap and no stiffness limit, but resting contact, where nothing is colliding, needs extra care.

**Constraint-based contact** solves for all the contact forces of a step together, so that the complementarity conditions hold at the end of the step. PyBullet solves such a problem by iteration; MuJoCo solves a convex version of it, as **soft** constraints.

**MuJoCo's soft contacts.** Each contact in MuJoCo behaves like a spring and damper chosen by `solref = (timeconst, dampratio)`: a natural frequency $1/(\text{timeconst}\cdot\text{dampratio})$ and a damping ratio equal to `dampratio` (exercise 5; a second parameter, `solimp`, scales the result). The default is (0.02, 1), critically damped. The simulation drops a 1 kg ball from 0.5 m with a 1 ms step:

| `solref` | Sinks on impact | Bounces to | Sinks at rest |
|---|---|---|---|
| (0.02, 1), the default | 21.5 mm | 0 | 0.37 mm |
| (0.01, 1) | 15.7 mm | 0 | 0.23 mm |
| (0.005, 1) | 12.8 mm | 0 | 0.17 mm |
| (0.002, 1) | 11.1 mm | 0 | 0.13 mm |

The default contact is soft: on impact the ball sinks into the floor by 2 cm. A smaller time constant makes it stiffer, but MuJoCo's guidance is to keep the time step at most half the time constant, so stiffer contacts cost smaller steps. For a robot standing still, the resting penetration of a fraction of a millimetre rarely matters; for a fast impact, or a precision assembly task, it can.

**A bouncy contact and the time step.** Negative values set the stiffness and damping directly: `solref = (−100000, −20)` is a stiff, lightly damped spring, $\omega$ = 316 rad/s. The ball bounces to 0.41 m with a 1 ms step, but with 4 ms it bounces to 0.48 m, and with 8 ms MuJoCo throws it 4.4 m into the air. Semi-implicit Euler is stable only for $\Delta t < 2/\omega$ = 6.3 ms, exactly Lesson 5.3's limit. Exploding simulations are almost always a stiffness that's too high for the time step.

---

## 5. Friction

**Coulomb friction** says a contact can push sideways with a force $f_t$ up to $\mu f_n$: below that the bodies stick, at that limit they slide. In 3D the allowed forces form a **friction cone**, $\lVert f_t\rVert \le \mu f_n$. Two approximations are common:

- **Regularised friction** (exercise 2) replaces the jump at zero sliding speed with a steep, smooth curve, $f_t = -\mu f_n\, v_t / \sqrt{\lVert v_t\rVert^2 + \varepsilon^2}$. It's easy to integrate, but a "sticking" body creeps slowly.
- **Cone constraints**: the solver keeps the force inside the cone, projecting it back onto the cone whenever an iteration leaves it (exercise 9). MuJoCo offers the exact circular (`elliptic`) cone or a `pyramidal` approximation, the default, built from planes.

The simulation puts a 1 kg box on a slope with $\mu = 0.5$ (friction angle $\arctan 0.5 = 26.6°$), using the elliptic cone:

| Slope | Expected acceleration | MuJoCo | Moved in 1 s |
|---|---|---|---|
| 15° | 0, sticks | 0.000 m/s² | 0.1 mm |
| 25° | 0, sticks | 0.000 m/s² | 0.2 mm |
| 30° | 0.657 m/s² | 0.632 m/s² | 657 mm |
| 40° | 2.548 m/s² | 2.521 m/s² | 2562 mm |

Below the friction angle it holds; above it, it slides with an acceleration within 4% of $g(\sin\theta - \mu\cos\theta)$. Because friction in MuJoCo is also a soft constraint, a sticking box creeps a little: 0.1 mm in a second at 24° with the elliptic cone and `impratio = 10`, but 4.4 mm with the default pyramidal cone and `impratio = 1`. For grasping and walking, where things should stay put, the elliptic cone with a large `impratio` is worth its extra cost.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the Contact Lab](tool.html) (works on the course website). **Bounce**: drop a ball on a MuJoCo-style soft floor, tune `timeconst`, `dampratio` and the time step, and watch the penetration, the contact force and the bounce, up to the point where the step is too large and the simulation explodes. **Friction**: tilt a slope under a box, change $\mu$, and watch the contact force stay inside the friction cone until the box slides. **Constraint**: a pendulum in maximal coordinates, whose rod stretches as the integrator drifts, until Baumgarte stabilisation pulls it back.

---

## 6. From contact forces to joint torques

A contact force $f$ at a point of the robot acts on the joints through that point's Jacobian, exactly as in Lesson 4.3:

$$
\tau_{\text{contact}} = J^T f .
$$

That's how an engine adds contacts to the equations of motion, $M\ddot q + C\dot q + g = \tau + J^T f$, and how a robot controller can push on the world with a chosen force: command $\tau = g(q) + J^T F$, the gravity torques plus the joint torques for the force $F$ you want to apply.

The simulation does just that. The arm holds its tip on the table and commands $\tau = g(q) + J^T(0, -20\ \text{N})$, to push straight down with 20 N. The contact force MuJoCo finds on the tip is $(-0.00, +20.00)$ N, and its generalized force $J^T f = (9.914, 2.987)$ N·m equals MuJoCo's own constraint force `qfrc_constraint` to every digit printed. Lesson 6.4 builds force control on exactly this.

---

## 7. MuJoCo, PyBullet and others

| | MuJoCo | PyBullet |
|---|---|---|
| Install | `pip install mujoco` | `pip install pybullet` (may need a compiler on some platforms) |
| Model format | MJCF (also loads URDF) | URDF, SDF, MJCF (partial) |
| Coordinates | Generalized | Generalized for robots (Featherstone), maximal for free bodies |
| Contact | Soft, convex constraints, `solref`/`solimp` | Constraint solver (iterative LCP) |
| Default time step | 2 ms | 1/240 s |
| Strengths | Speed, accurate contacts, derivatives, used widely in robot learning | Many ready-made robot models, simple API, long history |

The same tasks in PyBullet's API (shown for reference; this course's checks run MuJoCo only):

| Task | MuJoCo | PyBullet |
|---|---|---|
| Start, load a model | `m = mujoco.MjModel.from_xml_path(f)`; `d = mujoco.MjData(m)` | `p.connect(p.DIRECT)`; `robot = p.loadURDF(f)` |
| Gravity, time step | in the model's `<option>` | `p.setGravity(0, 0, -9.81)`; `p.setTimeStep(dt)` |
| Apply joint torques | `d.ctrl[:] = tau` (motor actuators) | `p.setJointMotorControl2(robot, j, p.TORQUE_CONTROL, force=t)`, after disabling the default velocity motors |
| Step | `mujoco.mj_step(m, d)` | `p.stepSimulation()` |
| Read joint state | `d.qpos`, `d.qvel` | `p.getJointState(robot, j)` |
| Inverse dynamics | `mujoco.mj_inverse(m, d)` → `d.qfrc_inverse` | `p.calculateInverseDynamics(robot, q, qd, qdd)` |
| Contacts | `d.contact[:d.ncon]`, `mujoco.mj_contactForce` | `p.getContactPoints(robot)` |

Other engines you'll meet: Drake (rigorous multibody dynamics and optimisation), Isaac Sim and Gazebo (full robot simulators built on engines), and GPU engines such as MuJoCo's MJX for running thousands of simulations in parallel for learning. Whatever the engine, the questions are the ones in this lesson: are the inertias right, is the time step small enough for the stiffest contact, how soft are the contacts, and how does friction behave when things should stick?

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Inertia left to be computed from collision shapes | Wrong dynamics, especially for hollow or heavy-cored parts | Give `<inertial>` from CAD |
| Joint axis or sign different from your equations | Gravity torques with the wrong sign; controller fights the arm | Check one pose against hand-computed $g(q)$, as in Section 2 |
| Contacts stiffer than the time step allows | Objects jitter, explode or fly away | Keep `timestep` ≤ `timeconst`/2, or soften the contact |
| Expecting rigid contact | Objects sink a centimetre on impact; feet sink into the floor | It's soft by design; stiffen `solref` and shrink the step if it matters |
| Pyramidal cone, default `impratio`, for grasps | Held objects slowly slide out of the gripper | Elliptic cone and `impratio` ≈ 10 |
| Detailed visual meshes used for collision | Slow simulation, jittery contacts | Simple collision shapes: boxes, capsules, convex hulls |
| PyBullet torque control with the default motors on | Commanded torques seem to have no effect | Disable the velocity motors first (`VELOCITY_CONTROL`, `force=0`) |

---

## Check your understanding

<details>
<summary>1. Why can't a joint come apart in MuJoCo, while it can drift in a maximal-coordinate engine?</summary>

In generalized coordinates the state is the joint angles themselves, so the links are connected by construction: there is no variable that describes a separation. In maximal coordinates every body has its own position, and the joint is a constraint enforced by forces; the integrator satisfies it only approximately each step, and the errors accumulate unless a stabilisation term such as Baumgarte's pulls them back.

</details>

<details>
<summary>2. A 2 kg object rests on a penalty contact of stiffness 10⁵ N/m. How far does it sink, and what largest time step does semi-implicit Euler allow?</summary>

It sinks until $k d = m g$: $d = 2 \times 9.81 / 10^5 \approx 0.2$ mm. With $\omega = \sqrt{k/m} = \sqrt{5 \times 10^4} \approx 224$ rad/s, the stability limit is $2/\omega \approx 9$ ms; for accuracy, a few times smaller.

</details>

<details>
<summary>3. With MuJoCo's default contacts a dropped ball doesn't bounce. Why, and how would you make it bounce?</summary>

The default `solref = (0.02, 1)` has a damping ratio of 1: a critically damped spring, which never springs back. Lower `dampratio` (for example 0.1), or give a stiffness and a small damping directly with negative `solref` values, and keep the time step small enough for the stiffness.

</details>

<details>
<summary>4. A box rests on a 25° slope with μ = 0.5, yet in the simulation it moves a few millimetres a second. Is the engine wrong?</summary>

Not exactly: it's the price of soft friction constraints (or of regularised friction), which can't produce an exact zero sliding speed. The creep shrinks with the elliptic cone and a larger `impratio`, or with MuJoCo's no-slip solver option. Whether it matters depends on the task: over a minute it's a visible slide.

</details>

<details>
<summary>5. A controller commands τ = g(q) + Jᵀ F with F = (0, −20) N. What force does the table feel, and why doesn't the arm move?</summary>

The table is pushed down with 20 N, and pushes up on the tip with 20 N. Gravity is balanced by $g(q)$, and the remaining torque $J^T F$ is balanced by the contact's generalized force $J^T f$ with $f = -F$. With everything balanced and the tip unable to move into the table, the arm stays still.

</details>

---

## Your turn

### 1. Run the simulation
The simulation checks MuJoCo's arm against Lesson 5.2, compares its integrators, drops a ball onto soft and stiff floors, slides a box down slopes, and presses the arm on a table. It needs MuJoCo (`pip install mujoco`).

```bash
python modules/05-dynamics/04-physics-engines/sim/physics_engine_sim.py
```

Predict **before** you run it: how far does a ball sink into MuJoCo's default floor? At which slope does a box with μ = 0.5 start to slide? Then experiment:

```bash
# less friction: the box slides on gentler slopes
python modules/05-dynamics/04-physics-engines/sim/physics_engine_sim.py --mu 0.3

# push harder on the table
python modules/05-dynamics/04-physics-engines/sim/physics_engine_sim.py --push 40

# look at the arm model in 3D: run this, then drag sim/two_link_arm.xml onto the window
python -m mujoco.viewer
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/05-dynamics/04-physics-engines
```

The exercises need only numpy. Two extra tests compare with MuJoCo and are skipped if it isn't installed.

| # | Function | Concept |
|---|----------|---------|
| 1 | `penalty_contact_force` | A spring–damper contact that only pushes |
| 2 | `regularized_friction` | Smoothed Coulomb friction |
| 3 | `particle_step` | One engine step: gravity, contact, friction, semi-implicit Euler |
| 4 | `impulse_collision` | Restitution and friction as an instantaneous impulse |
| 5 | `solref_to_spring` | MuJoCo's `solref` as stiffness and damping |
| 6 | `bounce_from_damping` | Restitution and contact time of a spring–damper |
| 7 | `rod_constraint_force` | A joint as a constraint: the Lagrange multiplier |
| 8 | `constrained_pendulum_step` | Baumgarte stabilisation against drift |
| 9 | `project_friction_cone` | Projecting a force onto the friction cone |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- E. Todorov, T. Erez and Y. Tassa, "MuJoCo: A physics engine for model-based control," IROS 2012; and the MuJoCo documentation, chapters "Computation" (the soft-contact model, `solref`, `solimp`) and "Modeling" (MJCF).
- E. Coumans and Y. Bai, *PyBullet Quickstart Guide*: the PyBullet API.
- D. Stewart and J. Trinkle, "An implicit time-stepping scheme for rigid body dynamics with inelastic collisions and Coulomb friction," *International Journal for Numerical Methods in Engineering* 39, 1996: constraint-based contact.
- T. Erez, Y. Tassa and E. Todorov, "Simulation tools for model-based robotics: comparison of Bullet, Havok, MuJoCo, ODE and PhysX," ICRA 2015.

**Previous:** [5.3 Numerical integration: Euler, semi-implicit Euler, RK4, energy drift](../03-numerical-integration/) · **Next:** [6.1 Feedback and PID](../../06-control/01-feedback-pid/)
