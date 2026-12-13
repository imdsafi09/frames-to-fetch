# 1.4 Quaternions

Open the attitude estimator of almost any drone autopilot, the pose message of almost any ROS topic, or the transform of almost any object in a game engine, and you'll find four numbers where you might expect three or nine. Those four numbers are a **unit quaternion**.

Lesson 1.3 ended with a dilemma. Three numbers (Euler angles, the rotation vector) always have a singularity somewhere. Nine numbers (a rotation matrix) have none, but carry six constraints that numerical error keeps breaking. Quaternions sit in between: **four numbers, one constraint, no singularity**. They compose with a cheap product, interpolate smoothly (SLERP), and are restored by a single normalisation. In return you must handle one strange property, the **double cover**: $q$ and $-q$ are the same rotation. Most quaternion bugs you'll meet come from forgetting that.

> **Learning objectives.** By the end of this lesson you can:
> - multiply quaternions by hand and explain why the product does not commute
> - build the quaternion for an axis–angle rotation, and explain *why* it uses half the angle
> - rotate vectors and compose rotations with quaternions, and convert to and from rotation matrices robustly
> - handle the double cover: compare orientations correctly, and fix sign flips in a sequence
> - interpolate between two orientations with SLERP, and through many keyframes without jerks
> - integrate a gyro with quaternions
> - recognise the convention traps (component order, Hamilton vs JPL) before they bite

---

## 1. Quaternion algebra

In 1843 William Rowan Hamilton was looking for a way to multiply 3D vectors the way complex numbers multiply 2D ones. The answer needed **three** imaginary units and **four** numbers. He carved the rules into a Dublin bridge:

$$
i^2 = j^2 = k^2 = ijk = -1.
$$

From these follow $ij = k,\ jk = i,\ ki = j$, but $ji = -k,\ kj = -i,\ ik = -j$: **order matters**, exactly as it does for 3D rotations. A quaternion is

$$
q = w + x\,i + y\,j + z\,k = (w,\ \mathbf v), \qquad w \in \mathbb R \text{ (scalar part)},\quad \mathbf v = (x, y, z) \text{ (vector part)}.
$$

### The product
Multiplying out $(a + \mathbf u)(b + \mathbf v)$ term by term with the rules above collapses into a formula you already know the pieces of:

$$
\boxed{\;(a,\ \mathbf u) \otimes (b,\ \mathbf v) = \big(ab - \mathbf u\cdot\mathbf v,\ \ a\mathbf v + b\mathbf u + \mathbf u \times \mathbf v\big)\;}
$$

The dot product and the cross product both live inside it. The cross product is the only term that changes sign when you swap the factors, so **$p \otimes q \ne q \otimes p$ unless their vector parts are parallel**. The product is associative, and costs 16 multiplications.

### Conjugate, norm, inverse

$$
q^* = (w,\ -\mathbf v), \qquad
\lVert q\rVert^2 = q \otimes q^* = w^2 + x^2 + y^2 + z^2, \qquad
q^{-1} = \frac{q^*}{\lVert q\rVert^2}.
$$

The norm is multiplicative, $\lVert p \otimes q\rVert = \lVert p\rVert\,\lVert q\rVert$, so the product of two **unit** quaternions is again a unit quaternion. For a unit quaternion the inverse is just the conjugate, the same way $R^{-1} = R^{\mathsf T}$ for a rotation matrix.

---

## 2. Unit quaternions are rotations

A rotation by angle $\theta$ about the unit axis $\hat{\mathbf k}$ is the unit quaternion

$$
\boxed{\;q = \Big(\cos\tfrac{\theta}{2},\ \ \sin\tfrac{\theta}{2}\,\hat{\mathbf k}\Big)\;}
$$

and it rotates a vector $\mathbf p$ with the **sandwich product**, treating $\mathbf p$ as the pure quaternion $(0, \mathbf p)$:

$$
(0,\ \mathbf p') = q \otimes (0,\ \mathbf p) \otimes q^*.
$$

### Why half the angle?
Split $\mathbf p$ into a part along the axis and a part perpendicular to it, $\mathbf p = \mathbf p_\parallel + \mathbf p_\perp$, and write $q = c + s\hat{\mathbf k}$ with $c = \cos\frac\theta2,\ s = \sin\frac\theta2$.

- **The parallel part** commutes with $q$, because the cross product of parallel vectors is zero. So $q\,\mathbf p_\parallel\,q^* = \mathbf p_\parallel\,q\,q^* = \mathbf p_\parallel$. It doesn't move. ✓
- **The perpendicular part** anticommutes with $\hat{\mathbf k}$: the dot product is zero, so $\hat{\mathbf k}\,\mathbf p_\perp = \hat{\mathbf k}\times\mathbf p_\perp = -\,\mathbf p_\perp\,\hat{\mathbf k}$. Moving $q$ past $\mathbf p_\perp$ therefore conjugates it, $q\,\mathbf p_\perp = \mathbf p_\perp\,q^*$, and so
$$
q\,\mathbf p_\perp\,q^* = q\,q\,\mathbf p_\perp = q^2\,\mathbf p_\perp, \qquad q^2 = \cos\theta + \sin\theta\,\hat{\mathbf k}.
$$
That gives $q^2\mathbf p_\perp = \cos\theta\,\mathbf p_\perp + \sin\theta\,(\hat{\mathbf k}\times\mathbf p_\perp)$: a rotation of $\mathbf p_\perp$ by the **full** angle $\theta$. ✓

The sandwich applies $q$ twice to the part that moves. Each copy carries half the angle. Put the two parts back together and you get Rodrigues' formula from Lesson 1.2, term for term.

### Composition
Rotating by $q_2$ and then by $q_1$ (both in the same fixed frame) is $q_1 \otimes (q_2 \otimes \mathbf p \otimes q_2^*) \otimes q_1^* = (q_1 \otimes q_2)\,\mathbf p\,(q_1 \otimes q_2)^*$. So quaternions chain **in the same order as rotation matrices**:

$$
q_{AC} = q_{AB} \otimes q_{BC} \quad\Longleftrightarrow\quad {}^{A}R_{C} = {}^{A}R_{B}\,{}^{B}R_{C}.
$$

### To and from a rotation matrix
Writing out the sandwich for $\mathbf p = \hat{\mathbf x}, \hat{\mathbf y}, \hat{\mathbf z}$ gives the columns of $R$:

$$
R(q) =
\begin{bmatrix}
1 - 2(y^2 + z^2) & 2(xy - wz) & 2(xz + wy) \\
2(xy + wz) & 1 - 2(x^2 + z^2) & 2(yz - wx) \\
2(xz - wy) & 2(yz + wx) & 1 - 2(x^2 + y^2)
\end{bmatrix}.
$$

Going back, the diagonal gives each component's square: $4w^2 = 1 + \operatorname{tr}R$, $4x^2 = 1 + r_{11} - r_{22} - r_{33}$, and so on. The textbook shortcut computes $w$ first and divides the off-diagonal differences by $4w$. That **fails for rotations near $180^\circ$**, where $w \to 0$. **Shepperd's method** fixes it: compute whichever of $w, x, y, z$ is largest from the diagonal, then the other three from sums or differences of off-diagonal pairs divided by it. The largest component is always at least $\frac12$, so the division is always safe. (Exercise 6.)

<!-- tool: tool.html height=720 -->
> **Interactive:** [Open the Quaternion Lab](tool.html) (runs on the course website)

In the **Half angles** tab, press *Spin 720°*. The aircraft returns to its starting attitude after $360^\circ$, but the quaternion only gets back to where it started after $720^\circ$.

---

## 3. The double cover: $q$ and $-q$

Replace $\theta$ by $\theta + 360^\circ$. The rotation is the same, but $\cos\frac\theta2$ and $\sin\frac\theta2$ both change sign. Equivalently, the sandwich $(-q)\,\mathbf p\,(-q)^* = q\,\mathbf p\,q^*$. **Every rotation has exactly two unit quaternions, $q$ and $-q$.** Geometrically, unit quaternions live on the 3-sphere $\lVert q\rVert = 1$ in 4D, and opposite points on it are the same orientation.

This is not a defect. It is the price of having no singularity, and the structure is real physics: spin-½ particles change sign under a $360^\circ$ turn, and Dirac's belt trick shows that a belt fixed at one end and turned $360^\circ$ can't be untwisted without turning the end, while $720^\circ$ can. But it has three practical consequences:

1. **Never compare quaternions component by component.** The angle between two orientations is
$$
\Delta\theta = 2\arccos\big|\,q_1 \cdot q_2\,\big|,
$$
where the absolute value takes care of the sign. (Exercise 7.)
2. **Logged quaternions can flip sign suddenly.** Converters usually return $w \ge 0$. Plotted over time, the components of a smooth motion then jump to their negatives whenever $w$ passes through zero. The orientation never jumped. Before you difference, filter, average or interpolate a sequence, flip signs so that neighbours have $q_{k-1}\cdot q_k \ge 0$. (Exercise 10.)
3. **Interpolation must choose a sign**, as the next section shows.

> **Convention traps.** The algebra above is the **Hamilton** convention, used by Eigen, ROS, SciPy and this course. Some aerospace software (notably NASA JPL's) uses a convention with $ij = -k$, which reverses the order of every product: copy a formula from the wrong family and your rotations come out transposed. The **storage order** varies too. This course writes $[w, x, y, z]$. ROS messages, Eigen's `coeffs()` and SciPy's `as_quat()` (by default) store $[x, y, z, w]$, while Eigen's *constructor* takes $(w, x, y, z)$. Whenever quaternions cross an interface, check both conventions with one non-trivial test rotation.

---

## 4. SLERP: interpolating between two orientations

Lesson 1.3 interpolated along the geodesic $R_0\exp\!\big(s\log(R_0^{\mathsf T}R_1)\big)$. With quaternions the geodesic is a great-circle arc on the 3-sphere, and it has a closed form. With $\cos\Omega = q_0\cdot q_1$:

$$
\boxed{\;\operatorname{slerp}(q_0, q_1; s) = \frac{\sin\big((1-s)\Omega\big)}{\sin\Omega}\,q_0 + \frac{\sin(s\Omega)}{\sin\Omega}\,q_1, \qquad s \in [0, 1]\;}
$$

This is **s**pherical **l**inear int**erp**olation (Shoemake, 1985). It moves at constant angular speed about a single axis, and the body turns through $2\Omega$. Three details matter in practice:

- **Take the short way.** If $q_0\cdot q_1 < 0$, replace $q_1$ by $-q_1$ first. Same end orientation, but now $\Omega \le 90^\circ$, so the body turns through at most $180^\circ$. Skip this check and SLERP turns through $360^\circ - \Delta\theta$ instead of $\Delta\theta$.
- **Nearly equal inputs.** When $q_0\cdot q_1 \approx 1$, $\sin\Omega \approx 0$ and the formula is $0/0$. Fall back to the normalised linear interpolation below.
- **NLERP**, $\ \operatorname{normalise}\big((1-s)\,q_0 + s\,q_1\big)$, follows **exactly the same path** (it is the same great circle, seen through its chord) but not at constant speed. In the middle it turns faster than at the ends by a factor of $1/\cos^2(\Delta\theta/4)$: about 17% for a $90^\circ$ turn, and twice as fast for $180^\circ$. It is cheaper, and it is good enough for small steps, which is why game engines often use it for blending animations.

The **SLERP and the sign** tab lets you drag the end orientation, store $q_1$ as $-q_1$, and watch the three versions side by side.

---

## 5. Through many keyframes: smooth turn rates

A camera move, a robot wrist trajectory or an animation has many keyframes $q_0, q_1, \dots, q_n$. SLERP each consecutive pair and the orientation passes through every keyframe, but the camera turns at a constant rate about one axis until it reaches a keyframe, then **instantly** switches to a different rate about a different axis. The orientation is continuous; the angular velocity is not. On film that corner is a visible jerk. On a robot it's an impulse the motors can't deliver.

**SQUAD** (spherical quadrangle interpolation; Shoemake, 1987) is the classic fix. It blends two SLERPs, one between the keyframes and one between extra control points $s_i$ chosen so that the turn rate is continuous through each keyframe:

$$
s_i = q_i \otimes \exp\!\left(-\,\frac{\log(q_i^{*}\otimes q_{i+1}) + \log(q_i^{*}\otimes q_{i-1})}{4}\right),
$$

$$
\operatorname{squad}(h) = \operatorname{slerp}\big(\operatorname{slerp}(q_i, q_{i+1}; h),\ \operatorname{slerp}(s_i, s_{i+1}; h);\ 2h(1-h)\big), \qquad h \in [0, 1].
$$

Here $\exp$ and $\log$ are the quaternion versions of Lesson 1.3's maps. For a unit quaternion $q = \big(\cos\frac\theta2, \sin\frac\theta2\hat{\mathbf k}\big)$, $\log q = \frac{\theta}{2}\hat{\mathbf k}$: **half** the rotation vector, again. The keyframe signs must be made continuous first. For curves that are smoother still (continuous angular *acceleration*), see cumulative B-splines on quaternions (Kim, Kim and Shin, 1995).

### What the simulation measures
In this lesson's simulation, a drone films a statue through 7 keyframes, one every 2 s. The keyframes include a heading that crosses $\pm 180^\circ$, a crane shot looking down at about $80^\circ$, and a tilted finish. The keyframes are stored with $w \ge 0$, as converters return them. Between keyframes the camera needs at least $363^\circ$ of turning. At 60 frames per second:

| Method | Total turned | Peak turn rate | Largest frame-to-frame jump in turn rate | Statue in frame | Worst off-centre |
|--------|-------------:|---------------:|---------------------:|----------------:|-----------------:|
| Euler-angle lerp (wrapped) | 368° | 43°/s | 56°/s | 100% | 17° |
| SLERP, no sign check | **616°** | **153°/s** | **186°/s** | **87%** | **117°** |
| SLERP | 363° | 37°/s | 48°/s | 100% | 9° |
| SQUAD | 367° | 43°/s | **0.9°/s** | 100% | 5° |

Every method passes exactly through every keyframe, so a check at the keyframes alone would pass them all. In between:

- **SLERP without the sign check** turns $307^\circ$ the wrong way round on the one segment whose stored keyframes have $q_3\cdot q_4 = -0.89$, and loses the statue for 13% of the shot.
- **Plain SLERP** is the shortest move, but its turn rate jumps by up to $48^\circ$/s at keyframes. The jump doesn't shrink at higher frame rates, because it is a real discontinuity.
- **SQUAD** is slightly longer and its rate varies within a segment, but the rate is continuous. Its largest change between frames shrinks in proportion to the frame interval: $1.9^\circ$/s at 30 fps, $0.2^\circ$/s at 240 fps. It also keeps the statue closest to the centre.

---

## 6. Integrating a gyro with quaternions

The quaternion version of $\dot R = R\,[\boldsymbol\omega_b]_\times$ (Lesson 1.2) is

$$
\dot q = \tfrac12\, q \otimes (0,\ \boldsymbol\omega_b).
$$

The ½ is the half angle once more. If $\boldsymbol\omega_b$ is constant over a time step, the exact update is the quaternion counterpart of $R_{k+1} = R_k\exp([\boldsymbol\omega_b]_\times\Delta t)$:

$$
\boxed{\;q_{k+1} = q_k \otimes \Big(\cos\tfrac{\lVert\boldsymbol\omega\rVert\Delta t}{2},\ \ \sin\tfrac{\lVert\boldsymbol\omega\rVert\Delta t}{2}\,\frac{\boldsymbol\omega}{\lVert\boldsymbol\omega\rVert}\Big), \qquad\text{then } q_{k+1} \leftarrow \frac{q_{k+1}}{\lVert q_{k+1}\rVert}.\;}
$$

The body rate multiplies on the **right**, because $\boldsymbol\omega_b$ is measured in the body frame, just as in 1.2. Rounding error only ever breaks **one** constraint, $\lVert q\rVert = 1$, and dividing by the norm restores it exactly. Compare that with re-orthonormalising a matrix. (Exercise 9.)

---

## 7. Choosing between matrices and quaternions

| | Rotation matrix | Unit quaternion |
|---|---|---|
| Numbers / constraints | 9 / 6 | 4 / 1 |
| Singularities | none | none (but $q \equiv -q$) |
| Compose two rotations | 27 multiplications | 16 multiplications |
| Rotate one vector | 9 multiplications | about 18 (optimised) |
| Repair after rounding | re-orthonormalise (SVD or Gram–Schmidt) | divide by the norm |
| Interpolate | via log/exp | SLERP, NLERP, SQUAD |
| Read by a human | columns are the axes | hard to read: convert to axis–angle or Euler angles |

The common pattern is to **store and integrate as quaternions, and convert to a matrix when you need to transform many points**, for example a whole lidar scan. Show people Euler angles, and never integrate those.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Mixing $[w,x,y,z]$ and $[x,y,z,w]$ | Wild rotations; identity becomes a $180^\circ$ turn about $x$ | Check the storage order at every interface |
| Using a JPL formula in Hamilton code | Rotations come out inverted or composed in the wrong order | Stick to one convention and test a known case |
| Comparing $q_1 = q_2$ componentwise | "Different" quaternions that are the same orientation | Compare with $\lvert q_1\cdot q_2\rvert \approx 1$ |
| SLERP without the sign check | Occasional $300^\circ$+ spins between nearby orientations | If $q_0\cdot q_1 < 0$, negate $q_1$ |
| Averaging or filtering quaternions with mixed signs | Average near zero, nonsense directions | Make the signs continuous first |
| Using the full angle: $(\cos\theta, \sin\theta\,\hat{\mathbf k})$ | Every rotation comes out doubled | Use $\theta/2$ |
| Forgetting to normalise | Vectors slowly grow or shrink under $q\mathbf p q^*$ | Normalise after every update |
| $w = \frac12\sqrt{1+\operatorname{tr}R}$ then divide by $4w$ | NaN or garbage near $180^\circ$ | Shepperd's method |
| Piecewise SLERP for a smooth move | Jerks at every keyframe | SQUAD or a quaternion spline |

---

## Check your understanding

<details>
<summary>1. Compute (0, 1, 0, 0) ⊗ (0, 0, 1, 0) and the product in the other order. What rotations are these?</summary>

They are $i \otimes j = k = (0, 0, 0, 1)$ and $j \otimes i = -k$. With $\cos\frac\theta2 = 0$, each factor is a $180^\circ$ rotation: $i$ about $x$ and $j$ about $y$. Both products are $180^\circ$ about $z$ ($k$ and $-k$ are the same rotation). So here the two orders give the same rotation, even though the quaternions differ by a sign. In general the orders give different rotations.

</details>

<details>
<summary>2. A log file shows q = (0.02, 0, 0, 0.9998) followed by q = (0.02, 0, 0, −0.9998). Did the robot spin?</summary>

No. The angle between them is $2\arccos\lvert q_1\cdot q_2\rvert = 2\arccos\lvert 0.0004 - 0.9996\rvert = 2\arccos(0.9992) \approx 4.6^\circ$. Both are yaw rotations of about $\pm 177.7^\circ$: the robot turned through the $180^\circ$ heading, and the converter's $w \ge 0$ rule put the two values on opposite sides of the sphere.

</details>

<details>
<summary>3. Why is NLERP's path the same as SLERP's, but not its speed?</summary>

The chord from $q_0$ to $q_1$ lies in the plane through the origin that contains both. Normalising projects each point of the chord radially onto the sphere, which lands on the great circle in that same plane, so the path is the same. Equal steps along the chord, though, are not equal steps of arc: points near the middle of the chord are closer to the centre, so the projection stretches them out. Hence the faster middle.

</details>

<details>
<summary>4. Your filter gives 2,000 quaternions per second. Would you rotate a 100,000-point lidar scan with the sandwich product, or convert first?</summary>

Convert once to a matrix (about 30 operations), then apply 9 multiplications per point. The sandwich product costs roughly twice as much per point. Quaternions win for storing, composing, integrating and interpolating, and matrices win for transforming many vectors.

</details>

<details>
<summary>5. Why must the keyframe signs be made continuous before SQUAD, even though SLERP can fix signs itself?</summary>

SQUAD's control points use $\log(q_i^*\otimes q_{i\pm1})$, and its outer SLERP blends the inner results without a sign check (a check there could flip the blend mid-segment and create a jump). Both assume that neighbouring keyframes are already on the same side of the sphere. With a flipped neighbour, $\log$ describes the long way round (a turn of more than $180^\circ$, nearly $360^\circ$ for close keyframes), and the spline loops around with it.

</details>

---

## Your turn

### 1. Run the simulation
A drone camera films a statue through 7 keyframes. The same keyframes are interpolated four ways: Euler-angle lerp, SLERP without the sign check, SLERP, and SQUAD.

```bash
python modules/01-spatial-math/04-quaternions/sim/camera_path_sim.py
```

Predict **before** you run it: which segment will SLERP-without-the-check get wrong, and why does it have to be that one? (Hint: the run prints each pair's $q_i\cdot q_{i+1}$.) Then experiment:

```bash
# just the two good methods: watch the corners in the turn-rate plot
python modules/01-spatial-math/04-quaternions/sim/camera_path_sim.py --methods slerp,squad

# does a higher frame rate remove SLERP's jumps? does it change SQUAD's?
python modules/01-spatial-math/04-quaternions/sim/camera_path_sim.py --fps 240 --headless
```

Try changing a keyframe in `KEYS` near the top of the file, for example moving the crane shot to straight above the statue, and predict the result before you run it.

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/01-spatial-math/04-quaternions
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `q_mul` | The Hamilton product |
| 2 | `q_conj` | Conjugate = inverse of a unit quaternion |
| 3 | `q_from_axis_angle` | The half-angle form |
| 4 | `q_rotate` | The sandwich product, and composition order |
| 5 | `q_to_R` | Quaternion → rotation matrix |
| 6 | `R_to_q` | Shepperd's method, robust at $180^\circ$ |
| 7 | `q_angle_between` | Distance under the double cover |
| 8 | `slerp` | Short way, constant speed, stable near $\Omega = 0$ |
| 9 | `q_integrate` | Exact gyro update with normalisation |
| 10 | `make_continuous` | Fixing sign flips in a sequence |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- J. Solà, "Quaternion kinematics for the error-state Kalman filter", 2017 (arXiv:1711.02508). The standard robotics reference; also explains Hamilton vs JPL carefully.
- K. Shoemake, "Animating rotation with quaternion curves", *SIGGRAPH* 1985. Introduced SLERP to graphics, and the spline idea behind SQUAD.
- H. Sommer et al., "Why and How to Avoid the Flipped Quaternion Multiplication", 2018 (arXiv:1801.07478). On the convention mess.
- M.-J. Kim, M.-S. Kim and S. Y. Shin, "A General Construction Scheme for Unit Quaternion Curves with Simple High Order Derivatives", *SIGGRAPH* 1995. Smoother quaternion splines.
- J. Diebel, "Representing Attitude: Euler Angles, Unit Quaternions, and Rotation Vectors", Stanford, 2006.

**Previous:** [1.3 Euler angles, gimbal lock, axis–angle](../03-euler-angles/) · **Next:** [1.5 Homogeneous transforms in 3D: SE(3)](../05-se3/)
