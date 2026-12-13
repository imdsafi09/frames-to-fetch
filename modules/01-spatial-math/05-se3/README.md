# 1.5 Homogeneous Transforms in 3D and SE(3)

A mobile manipulator sees a part through the camera on its wrist and has to grasp it. The camera reports where the part is relative to the **camera**. The motors need it relative to the **arm's base**. The planner wants it in the **map**. Between those frames sit the base's pose in the map, five joint angles, a camera bracket and a lens convention. The robot gets every one of those links right, or it grasps thin air.

Lesson 1.1 built this machinery in 2D. Lessons 1.2–1.4 built 3D rotation. This lesson joins them: a **rigid transform in 3D** is a rotation plus a translation, packed into one $4\times 4$ matrix. With that one matrix type, and one naming habit, you can move points, chain any number of frames, invert links, and organise a whole robot as a **transform tree**, the way ROS's `tf2` does. You'll also see how a mistake of one degree in a single link turns into centimetres at the other end of the chain.

> **Learning objectives.** By the end of this lesson you can:
> - build, apply and invert $4\times 4$ homogeneous transforms, and treat points and directions correctly
> - chain transforms through a robot using the cancellation rule, and look up the transform between *any* two frames of a transform tree
> - convert between a camera's body frame and its optical frame
> - estimate how errors in a calibration angle or a timestamp grow along a chain (the lever arm)
> - interpolate between two poses, and say when the result follows a straight line and when it follows a screw

---

## 1. One matrix for rotation and translation

The pose of frame $\{B\}$ in frame $\{A\}$ is its orientation ${}^{A}R_{B}$ (the axes of $B$ written in $A$, Lesson 1.2) plus its origin ${}^{A}\mathbf t_{B}$. A point with coordinates ${}^{B}\mathbf p$ in $B$ has coordinates

$$
{}^{A}\mathbf p = {}^{A}R_{B}\,{}^{B}\mathbf p + {}^{A}\mathbf t_{B}
$$

in $A$. Appending a 1 to every point turns this affine map into a single matrix product, exactly as in 2D:

$$
\begin{bmatrix} {}^{A}\mathbf p \\ 1 \end{bmatrix} =
\underbrace{\begin{bmatrix} {}^{A}R_{B} & {}^{A}\mathbf t_{B} \\ \mathbf 0^{\mathsf T} & 1 \end{bmatrix}}_{{}^{A}T_{B}\ \in\ SE(3)}
\begin{bmatrix} {}^{B}\mathbf p \\ 1 \end{bmatrix}.
$$

The set of all such matrices is the **special Euclidean group** $SE(3)$. It has 6 degrees of freedom (3 for rotation, 3 for translation), though the matrix holds 16 numbers. The bottom row is always $[0\ 0\ 0\ 1]$. It holds no information, but it lets every operation be a matrix product.

In code, keep the same naming habit as Lesson 1.1: `T_A_B` is ${}^{A}T_{B}$, the **pose of B in A**, which **maps B-coordinates to A-coordinates**.

### Points vs directions
A **point** (a position) gets a homogeneous 1 and is rotated *and* translated. A **direction** (a velocity, a surface normal, an axis, the difference of two points) gets a 0, so the translation drops out:

$$
T\begin{bmatrix}\mathbf p\\1\end{bmatrix} = \begin{bmatrix}R\mathbf p + \mathbf t\\1\end{bmatrix}, \qquad
T\begin{bmatrix}\mathbf v\\0\end{bmatrix} = \begin{bmatrix}R\mathbf v\\0\end{bmatrix}.
$$

A typical bug transforms a point-cloud's normals with the full transform: every normal comes out pointing somewhere near the sensor's position. (Exercises 3 and 4.)

---

## 2. Chaining and inverting

### Composition
If you know the pose of $B$ in $A$ and of $C$ in $B$, the pose of $C$ in $A$ is their product, and adjacent frame names **cancel**:

$$
\boxed{\;{}^{A}T_{C} = {}^{A}T_{B}\;{}^{B}T_{C}
= \begin{bmatrix} {}^{A}R_{B}\,{}^{B}R_{C} & {}^{A}R_{B}\,{}^{B}\mathbf t_{C} + {}^{A}\mathbf t_{B} \\ \mathbf 0^{\mathsf T} & 1\end{bmatrix}\;}
$$

The rotations multiply. The translation of $C$ is first rotated into $A$'s axes, then added to $B$'s origin. Products don't commute, so the order is meaningful. As in 1.1:

- $T\,M$ (**post-multiply**) applies the motion $M$ in the **moving** frame: "move 10 cm along the *tool's* $z$".
- $M\,T$ (**pre-multiply**) applies it in the **fixed** frame: "move 10 cm *up*" (world $z$), and any rotation in $M$ swings the body **about the world origin**.

### Inversion
Solving ${}^{A}\mathbf p = R\,{}^{B}\mathbf p + \mathbf t$ for ${}^{B}\mathbf p$ gives

$$
\boxed{\;({}^{A}T_{B})^{-1} = {}^{B}T_{A} = \begin{bmatrix} R^{\mathsf T} & -R^{\mathsf T}\mathbf t \\ \mathbf 0^{\mathsf T} & 1\end{bmatrix}\;}
$$

It's cheap, and exact: no general matrix inverse is needed. The new translation is $-R^{\mathsf T}\mathbf t$, **not** $-\mathbf t$: the vector from $B$ back to $A$'s origin has to be written in $B$'s axes. (Exercise 2.)

**Relative poses** follow directly. If you know two frames in the world, then ${}^{A}T_{B} = ({}^{W}T_{A})^{-1}\,{}^{W}T_{B}$. "Where is the part relative to the gripper?" is exactly this. (Exercise 5.)

---

## 3. Transform trees

A real robot has dozens of frames. ROS names the standard ones in REP 105: `map`, `odom`, `base_link`, then one frame per link down each arm (`shoulder`, `elbow`, …, `tool0`), plus every sensor (`camera_link`, `camera_optical_frame`, `imu_link`) and every detected object. Each frame stores its pose relative to **one parent** only:

```
map ── odom ── base_link ─┬─ arm_base ── shoulder ── elbow ── wrist ── tool0 ── camera_link ── camera_optical_frame ── tag
                          ├─ lidar
                          └─ imu_link
```

Because each frame has exactly one parent, the frames form a **tree**, and there is exactly one path between any two of them. To find ${}^{X}T_{Y}$ for any two frames:

1. Walk up from $X$ to the root, multiplying the parent links: that's ${}^{\text{root}}T_{X}$. Do the same for $Y$.
2. Then ${}^{X}T_{Y} = ({}^{\text{root}}T_{X})^{-1}\;{}^{\text{root}}T_{Y}$.

(A library stops at the lowest common ancestor instead of the root, but the result is the same.) This is the core of ROS's `tf2`, and it is Exercise 7. Two practical points come with it:

- **Static vs dynamic links.** A camera bracket never moves, so it is published once. Joint and odometry links change many times a second, so they are published with **timestamps**, and a lookup asks for the tree *at a given time*.
- **Use the measurement's timestamp.** If an image was taken 50 ms before the current joint state, and the arm is turning at $30^\circ$/s, using the current joints puts the camera $1.5^\circ$ off. At 1 m that is about 26 mm. Lookups take a time argument for exactly this reason.

<!-- tool: tool.html height=720 -->
> **Interactive:** [Open the Transform Tree tool](tool.html) (runs on the course website)

In the **Tree** tab, pick any two frames. The tool highlights the path between them, shows each link's matrix, and shows the product. Move a joint and watch which transforms change and which stay fixed.

---

## 4. Camera frames: body vs optical

Robotics frames (REP 103) are $x$ **forward**, $y$ **left**, $z$ **up**. Image-processing libraries (OpenCV, every camera driver's intrinsics) use the **optical** convention: $z$ **forward** along the lens, $x$ **right** in the image, $y$ **down**. Both describe the same camera, so the link between them is a fixed rotation. Its columns are the optical axes written in body coordinates:

$$
{}^{\text{body}}T_{\text{optical}} =
\begin{bmatrix}
0 & 0 & 1 & 0\\
-1 & 0 & 0 & 0\\
0 & -1 & 0 & 0\\
0 & 0 & 0 & 1
\end{bmatrix}
\qquad
\begin{array}{l}
x_{\text{opt}} = \text{right} = -y_{\text{body}}\\
y_{\text{opt}} = \text{down} = -z_{\text{body}}\\
z_{\text{opt}} = \text{forward} = x_{\text{body}}
\end{array}
$$

A tag detector or a depth image gives positions in the **optical** frame. Leave out this link, and a tag 0.5 m in front of the camera appears 0.5 m *above* it. (Exercise 8.)

---

## 5. The lever arm: small angles, big distances

Every link in a chain is known only approximately. The camera bracket is calibrated to perhaps a few tenths of a degree, the joint encoders have resolution limits, and timestamps are not perfectly synchronised. How does an angle error in one link show up at the end?

Suppose a link is rotated by a small error $\delta$, and the point of interest is a distance $d$ *beyond* that link. Then the point moves by about

$$
\lVert\Delta\mathbf p\rVert \approx d\,\delta \quad(\delta \text{ in radians}), \qquad\text{at most } 17.5\text{ mm per metre per degree.}
$$

It is less when part of the rotation is about the line towards the point, because turning about the line of sight doesn't move the point. A rotation error early in a chain is multiplied by everything downstream: that is the **lever arm**. A translation error, by contrast, passes through unchanged.

### What the simulation measures
In this lesson's simulation, a mobile manipulator parks by a table, and the camera on its wrist looks at a fiducial tag from 20 arm poses at 0.25–1.0 m. The detections have realistic noise: about 2 mm sideways, 0.5% of the distance in depth, and $0.5^\circ$. Each view gives an estimate of the tag's position in the world, computed with five versions of the chain:

| Chain | Mean error | Worst | Rotation error | Average of all 20 views |
|-------|-----------:|------:|---------------:|------------------------:|
| correct | 7.6 mm | 16 mm | 0.8° | **0.5 mm** |
| mount calibrated $1^\circ$ off | 11.7 mm | 23 mm | 1.3° | **6.5 mm** |
| mount transform inverted (${}^{C}T_{E}$ for ${}^{E}T_{C}$) | 57 mm | 108 mm | 15.9° | 23 mm |
| optical-frame link forgotten | 0.91 m | 1.34 m | 120° | 0.76 m |
| product in reverse order | 1.9 m | 3.2 m | 78° | 1.5 m |

Three lessons hide in this table:

- **Noise averages out; a bias doesn't.** With the correct chain, the 20 views scatter by about 8 mm, but their average lands within 0.5 mm. The $1^\circ$ mount error leaves 6.5 mm that more views can't remove. Comparing each view against the correct chain on the same detection isolates the mount error's effect: 4.2 mm at 0.32 m, 12.9 mm at 0.86 m, about 14 mm per metre. That is just under the $17.5$ mm/m bound, because part of that $1^\circ$ is about the line of sight.
- **Some bugs look plausible.** Reading the bracket's transform backwards costs "only" a few centimetres here, because the camera sits just 7 cm from the wrist. That is small enough to blame on noise, and large enough to miss a grasp. The views disagree with each other by 58 mm, though, and that disagreement is the giveaway.
- **Gross bugs are easy to spot, if you look.** Skipping the optical frame or reversing the order puts the tag metres away.

**Check consistency, not just plausibility.** Observe the same thing from several poses. If the chain is right, the estimates agree to within the sensor noise. Hand-eye calibration (Module 12, with camera calibration) turns this idea into an algorithm for *finding* ${}^{E}T_{C}$.

---

## 6. Interpolating a pose

Moving a gripper from pose $T_0$ to pose $T_1$ needs poses in between. The simple, common choice handles the two parts separately. The rotation follows the geodesic from Lessons 1.3–1.4, and the origin follows a straight line:

$$
R(s) = R_0\exp\!\big(s\log(R_0^{\mathsf T}R_1)\big), \qquad \mathbf t(s) = (1-s)\,\mathbf t_0 + s\,\mathbf t_1.
$$

(Exercise 9.) The origin of the moving frame travels in a straight line, which is usually what you want for a tool tip.

There is a second natural choice. **Chasles' theorem** says that any rigid motion can be made as a **screw motion**: a rotation about a fixed line in space, combined with a translation along that same line. Interpolating along the screw, $T(s) = T_0\exp\!\big(s\log(T_0^{-1}T_1)\big)$ with the $SE(3)$ exponential, moves every point of the body along a helix about that line. For a door swinging on its hinge, the screw is exactly the hinge, so the screw path is the true motion of the door. The decoupled path would slide the door's centre straight across the room while turning it. The **Interpolation** tab shows both. Module 2.4 builds forward kinematics on screws.

---

## 7. Writing poses down

| Form | Numbers | Where you'll see it |
|------|---------|---------------------|
| $4\times 4$ matrix | 16 (6 DOF) | maths, kinematics, chaining many frames |
| position + quaternion | 7 | ROS `geometry_msgs/Pose` (quaternion stored $x, y, z, w$), most logs |
| position + roll–pitch–yaw | 6 | URDF `<origin xyz="…" rpy="…"/>` (fixed axes X, Y, Z: see Lesson 1.3), config files |
| position + rotation vector | 6 | optimisation, OpenCV's `rvec, tvec` |

Convert to matrices as soon as you read a pose, chain with matrices or quaternions, and convert back only for output.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Wrong multiplication order | Object metres away, or swinging with the robot | Name variables `T_A_B`; inner frames must cancel |
| Using ${}^{B}T_{A}$ where ${}^{A}T_{B}$ is needed (often a calibration file) | Errors of the size of the link: centimetres, plausible-looking | Say it aloud: "pose of B in A"; test with a known point |
| Inverting by negating ($R^{\mathsf T}$, $-\mathbf t$) | Correct only when $R = I$ | Use $-R^{\mathsf T}\mathbf t$ |
| Transforming normals or velocities as points | Directions pointing at the sensor | Use $w = 0$: rotate only |
| Forgetting the optical frame | Detections above or beside the camera instead of in front | Insert ${}^{\text{body}}T_{\text{optical}}$ |
| Looking up transforms at "now" instead of at the measurement time | Errors that grow with robot speed | Pass the measurement's timestamp |
| Trusting one view | Calibration errors go unnoticed | Compare several views: the spread reveals bias |
| `np.linalg.inv` on transforms | Slow, and tiny asymmetric errors build up | Use the closed-form inverse |

---

## Check your understanding

<details>
<summary>1. ᵂT_R places a robot at (2, 0, 0), facing world +y. A point is 1 m in front of the robot and 0.5 m above its origin. What are its world coordinates?</summary>

The point is ${}^{R}\mathbf p = (1, 0, 0.5)$. The robot's $x$ axis is world $+y$, so ${}^{W}\mathbf p = R\,{}^{R}\mathbf p + \mathbf t = (0, 1, 0.5) + (2, 0, 0) = (2, 1, 0.5)$.

</details>

<details>
<summary>2. Why does the inverse have translation −Rᵀt, and when does −t happen to be right?</summary>

$-\mathbf t$ is the vector from $B$'s origin to $A$'s origin, written in $A$'s axes. The inverse transform needs it written in $B$'s axes, which is $R^{\mathsf T}(-\mathbf t)$. The two agree only if $R = I$, or if $\mathbf t$ lies along the rotation axis.

</details>

<details>
<summary>3. In a tree with frames map → base → arm → camera and map → shelf, which links does lookup(camera, shelf) use?</summary>

All of them: ${}^{\text{camera}}T_{\text{shelf}} = ({}^{\text{map}}T_{\text{base}}\,{}^{\text{base}}T_{\text{arm}}\,{}^{\text{arm}}T_{\text{camera}})^{-1}\;{}^{\text{map}}T_{\text{shelf}}$. The path goes up from the camera to the common ancestor (map), then down to the shelf. The links on the way up are inverted.

</details>

<details>
<summary>4. A camera bracket is calibrated 0.2° off. How large is the error for an object 3 m away, and for one 0.3 m away?</summary>

At most $d\,\delta = 3 \times 0.0035 \approx 10$ mm at 3 m, and about 1 mm at 0.3 m. The same calibration is fine for close-range grasping and marginal for placing things across a room.

</details>

<details>
<summary>5. Twenty views of the same tag give estimates that scatter by 60 mm, but your detector is good to 5 mm. What do you suspect?</summary>

A systematic error in the chain, not noise. Because the camera's pose differs from view to view, a wrong link (an inverted mount, a missing optical frame, stale joint angles) maps the tag to a different place each time. Check the conventions of every link before tuning anything.

</details>

---

## Your turn

### 1. Run the simulation
A mobile manipulator looks at a tag from 20 arm poses, and turns each detection into a world position with five versions of the transform chain.

```bash
python modules/01-spatial-math/05-se3/sim/camera_on_arm_sim.py
```

Predict **before** you run it: which mistakes will put the tag metres away, and which only centimetres? Why does the inverted mount give a *small* error here? Then experiment:

```bash
# a better calibration: how small must the mount error be for 2 mm at 1 m?
python modules/01-spatial-math/05-se3/sim/camera_on_arm_sim.py --variants correct,calib-1deg --mount-error 0.1

# more views shrink the noise, but not the bias
python modules/01-spatial-math/05-se3/sim/camera_on_arm_sim.py --views 60 --headless
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/01-spatial-math/05-se3
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `make_T` | The $4\times 4$ layout |
| 2 | `T_inverse` | $[R^{\mathsf T},\ -R^{\mathsf T}\mathbf t]$ without a general inverse |
| 3 | `transform_points` | Points: rotate and translate |
| 4 | `transform_vectors` | Directions: rotate only |
| 5 | `relative_transform` | ${}^{A}T_{B}$ from two world poses |
| 6 | `pose_error` | Distance and angle between poses |
| 7 | `lookup` | A transform tree, like `tf2` |
| 8 | `T_body_optical` | Camera body vs optical frame |
| 9 | `interpolate_pose` | Geodesic rotation plus straight-line translation |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- K. M. Lynch and F. C. Park, *Modern Robotics*, Chapter 3 (rigid-body motions, including twists and screws).
- ROS REP 103 (units and coordinate conventions) and REP 105 (coordinate frames for mobile platforms).
- T. Foote, "tf: The transform library", *IEEE TePRA* 2013. The design of ROS's transform tree, including time handling.
- R. Y. Tsai and R. K. Lenz, "A new technique for fully autonomous and efficient 3D robotics hand/eye calibration", *IEEE Trans. Robotics and Automation*, 1989. Finding ${}^{E}T_{C}$ from many views.

**Previous:** [1.4 Quaternions](../04-quaternions/) · **Next:** [2.1 Joints, links and degrees of freedom](../../02-forward-kinematics/01-dof/)
