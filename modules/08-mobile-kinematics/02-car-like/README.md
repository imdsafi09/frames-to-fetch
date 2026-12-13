# 8.2 Car-like (Ackermann / bicycle) model

A differential-drive robot steers by running its wheels at different speeds, so it can turn on the spot. A car can't. Its rear wheels are fixed, its front wheels steer through a limited angle, and it must roll forward or back to turn at all. Cars, delivery vans, tractors, forklifts and outdoor robots all work this way, and so does every self-driving vehicle.

This lesson builds the model that nearly all car planning and control starts from: the **kinematic bicycle model**. It also covers the steering geometry that makes a real car's four wheels agree with it. Then it looks at the car's defining limitation, its **minimum turning radius**, and at what that costs: wide turns, three-point turns, and shortest paths that look nothing like straight lines.

> **Learning objectives.** By the end of this lesson you can:
> - find a car's turning radius and turning centre from its steering angle, and set the two front wheels with Ackermann geometry
> - write and integrate the kinematic bicycle model about the rear axle or the centre of gravity, and say how the two differ
> - explain off-tracking, and work out how wide a turning car sweeps
> - limit the steering angle for speed, and the steering rate for a real steering system
> - find the shortest forward-only path between two poses (a Dubins path) and explain why it is often long

---

## 1. Where a car turns about

The rear wheels of a car point straight ahead and can't slide sideways. So, as for the differential drive in Lesson 8.1, the turning centre must lie on the line through the **rear axle**. The front wheels can't slide sideways either, so the centre must also lie on the line through each front wheel's axle. For one steered front wheel at angle $\delta$, a wheelbase $L$ ahead of the rear axle, the two lines meet at a distance

$$R = \frac{L}{\tan\delta}$$

to the side of the rear axle's midpoint. That is the **turning radius**, positive when turning left. A tighter turn needs a bigger angle, and the steering lock sets the tightest. The simulation's car has $L = 2.7$ m and 35° of lock, so its minimum turning radius is $R_{min} = 2.7/\tan 35° = 3.86$ m. It can never turn tighter than that, at any speed.

### Ackermann steering

A real car has *two* front wheels, a track width $w$ apart, and each needs its own axle line to pass through the same centre. The inner wheel is closer to the centre, so it must steer more:

$$\tan\delta_{in} = \frac{L}{R - w/2}, \qquad \tan\delta_{out} = \frac{L}{R + w/2}.$$

A linkage that does this, at least approximately, is called **Ackermann steering**. It's in nearly every car. With the simulation's car ($w = 1.6$ m):

| Bicycle angle $\delta$ | Radius $R$ | Left wheel | Right wheel | Parallel steering: slip on left, right tyre |
|-----|-----|-----|-----|-----|
| 5° | 30.86 m | 5.13° | 4.87° | −0.13°, +0.13° |
| 10° | 15.31 m | 10.54° | 9.51° | −0.54°, +0.49° |
| 20° | 7.42 m | 22.19° | 18.19° | −2.19°, +1.81° |
| 30° | 4.68 m | 34.86° | 26.24° | −4.86°, +3.76° |
| 35° | 3.86 m | 41.46° | 30.11° | −6.46°, +4.89° |

The last column shows what happens if both wheels simply turn to the same angle (**parallel steering**). Each tyre then points a few degrees away from the direction it actually travels, so it must slip sideways by that angle. The tyres scrub, squeal and wear, and the car fights itself, worst at full lock in a car park. On a gentle motorway curve the difference is a fraction of a degree. That's why racing cars, which mostly turn gently at high speed, sometimes use less Ackermann than road cars.

## 2. The kinematic bicycle model

Ackermann geometry means the four wheels behave like two: one rear wheel on the centre line and one front wheel at the bicycle angle $\delta$. Merge each axle's wheels into one and you have the **bicycle model**. With the pose $(x, y, \theta)$ of the rear axle's midpoint and its speed $v$:

$$\dot x = v\cos\theta, \qquad \dot y = v\sin\theta, \qquad \dot\theta = \frac{v\tan\delta}{L}.$$

It's Lesson 8.1's unicycle with turn rate $\omega = v\tan\delta/L$. All of that lesson's tools apply directly. For example, with $v$ and $\delta$ held over a step, the exact step is an arc (exercise 3). The difference is in the inputs. The unicycle could choose $\omega$ freely, even with $v = 0$. The car's turn rate is proportional to its speed: stopped, it can't turn at all, and it turns at most $|v|/R_{min}$. Reversing with the wheel turned left swings the nose to the *right*, as every driver learns.

### Which point?

The rear-axle midpoint is special: it moves straight along the heading. Every other point of the car circles the same centre at its own radius. Control and vehicle-dynamics texts often use the **centre of gravity** instead, a distance $l_r$ ahead of the rear axle. It doesn't move along the heading but at a **slip angle** $\beta$ to it:

$$\beta = \arctan\frac{l_r\tan\delta}{L}, \qquad \dot x = v\cos(\theta + \beta), \quad \dot y = v\sin(\theta + \beta), \quad \dot\theta = \frac{v\cos\beta\tan\delta}{L},$$

where $v$ is now the speed of the CG. Both forms describe the same motion; only the reference point changes. The simulation integrates them separately for 6 s and they agree to $2 \times 10^{-13}$ m. Mixing them up does cause errors: using the rear-axle equations with the CG's position puts the car on the wrong circle.

| $\delta$ | Rear axle | CG ($l_r = 1.5$ m), slip $\beta$ | Front axle | Off-tracking | Outer front corner | Swept width |
|-----|-----|-----|-----|-----|-----|-----|
| 10° | 15.31 m | 15.39 m, 5.6° | 15.55 m | 0.24 m | 16.61 m | 2.19 m |
| 20° | 7.42 m | 7.57 m, 11.4° | 7.89 m | 0.48 m | 9.06 m | 2.55 m |
| 35° | 3.86 m | 4.14 m, 21.3° | 4.71 m | 0.85 m | 5.96 m | 3.01 m |

The front axle runs on a wider circle than the rear, $\sqrt{R^2 + L^2}$ against $R$. The rear wheels **cut inside** the front ones by the difference, the **off-tracking**. That's why a long lorry swings wide at a junction and its rear wheels still clip the kerb. The car body also overhangs both axles. On full lock, the 1.8 m-wide car sweeps a band 3.01 m wide, from its inner rear wheel to its outer front corner. A planner that checks only the car's footprint at each pose, and not the band it sweeps between poses, will find gaps the car can't drive through.

## 3. Steering at speed

The bicycle model assumes the tyres roll where they point. They do when the turn is gentle. A tyre makes sideways force by slipping a little, and the force needed grows with the **lateral acceleration** $v^2/R = v^2\tan\delta/L$. Above about 4 m/s² (0.4 g), the slip angles stop being small and the kinematic model goes wrong. A *dynamic* bicycle model with tyre forces takes over there; it's covered in vehicle dynamics courses. Well before the tyres saturate, a comfortable passenger ride also limits it. So the usable steering angle shrinks quickly with speed:

$$\delta \le \min\!\Big(\delta_{max},\ \arctan\frac{L\,a_{lat,max}}{v^2}\Big).$$

| Speed | Largest $\delta$ | Smallest radius |
|-------|-----------------|-----------------|
| 2 m/s (7 km/h) | 35.00° (the lock) | 3.9 m |
| 5 m/s (18 km/h) | 23.36° | 6.2 m |
| 10 m/s (36 km/h) | 6.16° | 25.0 m |
| 15 m/s (54 km/h) | 2.75° | 56.2 m |
| 20 m/s (72 km/h) | 1.55° | 100.0 m |
| 30 m/s (108 km/h) | 0.69° | 225.0 m |

At motorway speed a car steers well under a degree at the road wheels. A planner for a fast vehicle must use the speed-dependent radius, not the mechanical lock.

The steering itself also takes time. The simulation's steering turns the road wheels at most 28.6°/s, so lock to lock takes 2.4 s. Since the curvature is $\tan\delta/L$, curvature can't jump either, and a path that switches instantly from straight to a full-lock arc can't be driven exactly. Section 5 shows the cost.

## 4. Turning around

Turning round on full lock, a U-turn, needs room. The simulation's car starts 0.3 m from the kerb and needs a street **11.12 m** wide to U-turn in one sweep, keeping 0.1 m from both kerbs. On the way its tail swings out *toward* the kerb it started at, to 0.22 m, before the car pulls away. In a narrower street the driver goes forward on full left lock until the front nears the far kerb, then reverses on full right lock until the back nears the near kerb, and repeats:

| Street width | Moves | Longest move |
|-------------|-------|--------------|
| 12 m | 1 (a U-turn) | 12.1 m |
| 10 m | 2 | 7.2 m |
| 8 m | 3 | 5.2 m |
| 7 m | 3 (a three-point turn) | 5.6 m |
| 6 m | 7 | 3.4 m |
| 5.5 m | 11 | 3.6 m |

Below about 5.2 m the moves become so short that the car barely turns between them (25 moves at 5.2 m, 55 at 5.1 m), and at 5.0 m it can't turn round at all. There's a neat fact hidden in the table: **every** one of these manoeuvres drives exactly $\pi R_{min} = 12.1$ m in total. On full lock each metre turns the car by $1/R_{min}$ radians, forward or back, and it has to turn by $\pi$. Narrow streets don't make the car drive further. They chop the same distance into more pieces, and each change of direction costs time.

## 5. Shortest paths for a car

Lesson 8.1's robot could reach any pose by turning on the spot and driving straight. A car can't, so what is the shortest path from one pose to another? For a car that only drives forward, **Dubins** proved in 1957 that the answer is always one of six simple shapes. Each is made of at most three pieces, all either straight (S) or turning at the minimum radius (L for left, R for right):

$$\text{LSL},\quad \text{RSR},\quad \text{LSR},\quad \text{RSL},\quad \text{RLR},\quad \text{LRL}.$$

The CSC words leave the start's turning circle along a tangent line and join the goal's circle. LSL and RSR use an outer tangent, LSR and RSL a crossing one. The CCC words link the two circles through a third circle of the same radius, and only help when the poses are close together. Each word's three lengths follow from the geometry of those tangents. Compute all six (exercise 7) and keep the shortest (exercise 8). From $(0, 0, 0°)$ with $R_{min} = 3.86$ m:

| Goal | Shortest path | Pieces (m) | Length | Straight-line distance |
|------|------|------|------|------|
| (15, 0, 0°) | LSL | 0, 15.00, 0 | 15.00 m | 15.00 m |
| (12, 6, 0°) | LSR | 2.11, 9.35, 2.11 | 13.58 m | 13.42 m |
| (8, 8, 90°) | LSL | 3.03, 5.86, 3.03 | 11.92 m | 11.31 m |
| (0, 7, 180°) | RLR | 1.18, 14.47, 1.18 | 16.82 m | 7.00 m |
| (2, 3, 0°) | LSL | 3.79, 3.61, 20.44 | 27.83 m | 3.61 m |
| (−6, 0, 0°) | LSL | 12.11, 6.00, 12.11 | 30.23 m | 6.00 m |
| (3, 3, 180°) | RLR | 4.00, 18.02, 1.90 | 23.92 m | 4.24 m |

Far goals cost little more than the straight line. Near goals can cost a great deal. A parking space 3.6 m away, beside and a little ahead of the car, needs a 27.8 m loop for a car that can't reverse. Allowing reverse gives the **Reeds–Shepp** paths, with a few dozen shapes, and they are much shorter in exactly these cases. Path planners for cars (Module 11) use one or the other as their "straight line" between poses.

### Driving a Dubins path

Dubins paths switch instantly between straight and full lock, which a real steering wheel can't do. The simulation drives the path to (12, 6, 0°) open-loop: it commands each piece's steering angle for that piece's duration, with the steering rate limited to 28.6°/s:

| Speed | Miss at the end | Heading error |
|-------|-----------------|---------------|
| 0.5 m/s | 0.14 m | +4.2° |
| 1 m/s | 0.29 m | +8.4° |
| 2 m/s | 1.46 m | +12.3° |
| 5 m/s | 4.38 m | +4.8° |

The faster the car goes, the more distance passes while the wheel turns, and the further the car strays. There are two cures, and real systems use both. Plan **continuous-curvature paths**, which ramp the curvature through clothoid pieces like the smooth splines of Lesson 7.3. And **close the loop**: measure where the car is and correct, which is path following in Lesson 8.4. (At 5 m/s this path also breaks the speed limit of Section 3: its 3.86 m radius needs 6.5 m/s² sideways.)

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the Car Lab](tool.html) (works on the course website). **Steering**: turn the steering and see each wheel's axle line meet at the turning centre, or miss it with parallel steering. The circles of the rear axle, CG, front axle and outer corner show off-tracking and the swept width. **Turn around**: make the street narrower and watch the U-turn become a three-point turn and then a many-point turn. **Dubins**: drag the start and goal poses and see all six Dubins paths, with the shortest highlighted.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Using the CG's position in the rear-axle equations (or the reverse) | The simulated car drifts onto the wrong circle | Pick a reference point and use its equations: the slip angle $\beta$ appears only for points other than the rear axle |
| Steering both front wheels to the same angle in a simulation of a real car | Unexplained tyre slip and drift at low speed | Ackermann angles, or simply use the bicycle model |
| Planning with the mechanical lock at any speed | Paths the car can't follow without skidding | The speed-dependent limit $\arctan(L a_{lat}/v^2)$ |
| Commanding the steering angle as if it changes instantly | Open-loop paths miss, more at speed | Model the steering rate, plan continuous curvature, and close the loop |
| Checking collisions only at the car's poses | Planned gaps the car's swept band doesn't fit through | Check the swept area, including off-tracking and overhangs |
| Forgetting that reversing flips the turn direction | The car turns the wrong way when backing up | $\dot\theta = v\tan\delta/L$ with negative $v$ |

---

## Check your understanding

<details>
<summary>1. A car with a 3 m wheelbase steers its bicycle wheel to 20°. What is the rear axle's turning radius, and what angles do the front wheels need if they are 1.6 m apart?</summary>

$R = 3/\tan 20° = 8.24$ m. Inner wheel: $\arctan(3/(8.24 - 0.8)) = 22.0°$. Outer wheel: $\arctan(3/(8.24 + 0.8)) = 18.4°$.

</details>

<details>
<summary>2. Why can't a car turn on the spot like a differential-drive robot?</summary>

Its turn rate is $v\tan\delta/L$: proportional to its speed, with $\delta$ limited by the steering lock. At $v = 0$ it can't turn at all, and the tightest circle is $R_{min} = L/\tan\delta_{max}$.

</details>

<details>
<summary>3. The rear axle of a car with L = 2.7 m turns on a 5 m circle. How far inside the front axle's path do the rear wheels run?</summary>

The front axle's radius is $\sqrt{5^2 + 2.7^2} = 5.68$ m, so the off-tracking is 0.68 m.

</details>

<details>
<summary>4. What is the largest steering angle the simulation's car (L = 2.7 m) should use at 25 m/s, keeping lateral acceleration under 4 m/s²?</summary>

$\arctan(2.7 \times 4 / 625) = 0.99°$, a turning radius of 156 m.

</details>

<details>
<summary>5. The goal is 3 m directly to the car's left, facing the same way. Why is the forward-only shortest path so long?</summary>

The car can't move sideways, can't turn tighter than $R_{min}$, and can't reverse. It must loop away and come back round, so the shortest Dubins path is nearly a full circle plus the turns to leave and rejoin it. With reversing allowed (Reeds–Shepp), a parallel-parking-style manoeuvre is far shorter.

</details>

---

## Your turn

### 1. Run the simulation
```bash
python modules/08-mobile-kinematics/02-car-like/sim/car_sim.py
```

It prints all five acts and animates four panels:

- the Ackermann geometry, with every wheel's axle line through one centre
- the car on full lock, with the circles of its rear axle, front axle and corners
- a three-point turn in a 7 m street
- the six Dubins paths to one goal, and the shortest driven open-loop at 5 m/s

Try:

```bash
# turning round in a narrower street
python modules/08-mobile-kinematics/02-car-like/sim/car_sim.py --street 5.5

# just the numbers
python modules/08-mobile-kinematics/02-car-like/sim/car_sim.py --headless
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/08-mobile-kinematics/02-car-like
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `turning_radius` | The turning radius from the steering angle |
| 2 | `ackermann_angles` | The two front-wheel angles that share one centre |
| 3 | `bicycle_step` | The kinematic bicycle model, integrated exactly |
| 4 | `cg_rates` | The model about the centre of gravity, with the slip angle |
| 5 | `max_steer` | The steering limit at speed |
| 6 | `run_bicycle` | Driving with a steering-rate limit |
| 7 | `dubins_candidates` | The six Dubins words |
| 8 | `dubins_shortest` | The shortest forward-only path |
| 9 | `dubins_sample` | Points along a Dubins path |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- R. Rajamani, *Vehicle Dynamics and Control*, Springer: Chapter 2, on the kinematic and dynamic bicycle models and when each applies.
- K. M. Lynch and F. C. Park, *Modern Robotics*, Cambridge University Press (free online): Chapter 13, on car-like robots and their constraints.
- S. M. LaValle, *Planning Algorithms*, Cambridge University Press (free online): Sections 13.1 and 15.3, on car models and the Dubins and Reeds–Shepp curves.
- L. E. Dubins, "On curves of minimal length with a constraint on average curvature", *American Journal of Mathematics*, 1957: the original result.

**Previous:** [8.1 Differential drive and the unicycle model](../01-differential-drive/) · **Next:** [8.3 Odometry and dead reckoning](../03-odometry/)
