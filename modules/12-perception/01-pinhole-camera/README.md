# 12.1 The pinhole camera model and projection

The robots in Modules 8–11 sensed the world with wheel encoders, a compass and a laser scanner: sensors that return numbers in metres and radians. A camera returns something else: a grid of colours. It is cheap, light and information-rich, and it is how most robots recognise what they see. Using it starts with one question: **where in the image does a point in the world appear?**

The answer is the **pinhole camera model**, and it is all linear algebra you already know: a rigid transform (Lesson 1.5) followed by a division by depth. This lesson builds it, then uses it to see what an image keeps and what it throws away.

> **Learning objectives.** By the end of this lesson you can:
> - derive perspective projection from similar triangles
> - convert focal lengths to pixels and build the intrinsic matrix $K$
> - place a camera in the world with extrinsics $(R, t)$ and form $P = K [R \mid t]$
> - back-project a pixel to a ray, and explain why one image can't give depth
> - range objects on the floor from their pixel row, and predict how the error grows
> - find vanishing points and the horizon, and read the camera's pitch from them
> - model and remove radial lens distortion

---

## 1. The pinhole

Light from a point in the world passes through a tiny hole and lands on a screen behind it. Put the hole at the origin, looking along $z$, with the screen at distance $f$ behind it. A point at $(X, Y, Z)$ lands where the straight line through the hole meets the screen. By similar triangles:

$$
x = f\, \frac{X}{Z}, \qquad y = f\, \frac{Y}{Z}
$$

The real image is upside down. It is simpler to imagine the screen at distance $f$ *in front* of the hole instead: the same triangles, an image the right way up. Everything below uses that virtual image plane.

The division by $Z$ is the whole story of perspective. Twice as far away means half the size in the image, and parallel lines that recede converge.

## 2. From metres to pixels: the intrinsics

A sensor measures position in pixels, not millimetres. If each pixel is $\rho$ wide, the focal length in pixels is $f_x = f / \rho$. A 4 mm lens on a sensor with 2 µm pixels has $f_x = 2000$ px. Pixel coordinates also start at the top-left corner, not on the optical axis, so add the **principal point** $(c_x, c_y)$:

$$
u = f_x \frac{X}{Z} + c_x, \qquad v = f_y \frac{Y}{Z} + c_y
$$

With $u$ to the right and $v$ down, the camera frame has $x$ to the right, $y$ **down** and $z$ forward. This is the computer-vision convention (OpenCV, and ROS's "optical" frames). It is not the robot's own frame, where $x$ is forward and $z$ up.

In matrix form, with the **intrinsic matrix** $K$:

$$
\lambda \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = \underbrace{\begin{bmatrix} f_x & s & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}}_{K} \begin{bmatrix} X \\ Y \\ Z \end{bmatrix}, \qquad \lambda = Z
$$

$f_x \ne f_y$ if the pixels aren't square, and the skew $s$ is zero for every modern sensor. For a $W \times H$ image, $(c_x, c_y)$ is near the centre, $((W-1)/2, (H-1)/2)$ when pixel $(0, 0)$ is the centre of the top-left pixel. Lesson 12.2 measures $K$ for a real camera.

The **field of view** follows from $K$. With the principal point centred, the horizontal field of view is $2 \arctan\!\big(W / (2 f_x)\big)$. This lesson's camera has 640 × 480 pixels and $f_x = f_y = 500$ px, so it sees 65.2° across.

## 3. Where the camera is: the extrinsics

World points are given in the world frame. The **extrinsics** $(R, t)$ map them into the camera frame:

$$
X_c = R\, X_w + t
$$

This is the inverse of the camera's pose. If the camera sits at $C$ with orientation $R_{wc}$, then $R = R_{wc}^\top$ and $t = -R\, C$. Equivalently, $C = -R^\top t$.

The rows of $R$ are the camera's axes written in world coordinates. To point a camera at a target, take $z_c$ along the line of sight, $x_c = z_c \times \text{up}$ (to the right) and $y_c = z_c \times x_c$ (down). That is the exercise `look_at`.

## 4. Homogeneous coordinates: one matrix

Append a 1 to the world point and the whole chain is one $3 \times 4$ matrix, the **projection matrix**:

$$
\lambda \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = P \begin{bmatrix} X_w \\ 1 \end{bmatrix}, \qquad P = K\, [\, R \mid t \,]
$$

Dividing by the third coordinate, $\lambda$, is the only nonlinear step, and $\lambda$ is the point's depth $Z_c$. Scaling $P$ changes nothing, so it has 11 degrees of freedom: 5 intrinsic and 6 extrinsic. The camera centre is the one point $P$ sends to $(0, 0, 0)$: its null space, which the SVD finds.

**The simulation's camera.** A robot carries the camera 0.5 m above the floor, pitched 10° down, looking down a 3 m wide corridor with a 0.5 m box in it. Take the box's top front left corner, at world $(4.75, 0.65, 0.50)$ m:

| | |
|---|---|
| Camera frame | $(-0.650,\ -0.825,\ 4.678)$ m: left of centre, above the axis, 4.7 m ahead |
| Similar triangles | $u = 500 \cdot (-0.650) / 4.678 + 319.5 = 250.02$, $v = 151.34$ |
| $P = K[R \mid t]$ | $\lambda = 4.678$, $(u, v) = (250.02, 151.34)$; difference $6 \times 10^{-14}$ px |
| Null space of $P$ | camera centre $(0, 0, 0.5)$ m |

## 5. What a picture loses

Run the projection backwards. A pixel $(u, v)$ fixes only a direction: the **ray**

$$
X_w(s) = C + s\, R^\top K^{-1} \begin{bmatrix} u \\ v \\ 1 \end{bmatrix}, \quad s > 0
$$

and every point on it lands on the same pixel. In the simulation, six points along the ray through the box's corner, from 1.2 to 37 m away, all project to $(250.02, 151.34)$: they agree to $10^{-13}$ px. Scale the whole box about the camera centre, half as big and half as far, or 4 times as big and 4 times as far, and every corner stays on its pixel to $10^{-13}$ px.

**One image cannot tell size from distance.** Depth has to come from somewhere else:

- an object of known size: a person is about 1.7 m tall
- a known surface, such as the floor (next section)
- a second view from somewhere else (Lesson 12.3)
- a sensor that measures depth directly (Lesson 12.4)

## 6. Depth from the floor

A robot knows something useful: how high its camera is, and that most things stand on the floor. A point on the floor sits $h$ below the camera, so its ray meets the floor plane at a single point. Intersect the ray with $z = 0$ and the range follows. For a level camera the geometry is a single right triangle: the point's row is $v - c_y = f h / Z$ pixels below the horizon, so

$$
Z = \frac{f\, h}{v - c_y}, \qquad \left| \frac{\partial Z}{\partial v} \right| = \frac{Z^2}{f\, h}
$$

The error grows with the **square** of the distance. The simulation ranges an object's base straight ahead ($h = 0.5$ m, $f = 500$ px, pitch 10°) and perturbs what the robot believes:

| True range | Row $v$ | Row off by ±0.5 px | Pitch off by ±0.5° | Height off by 2 cm |
|---|---|---|---|---|
| 1 m | 388.2 | 1.00–1.00 m | 0.98–1.02 m | 1.04 m |
| 2 m | 274.8 | 1.99–2.01 m | 1.93–2.08 m | 2.08 m |
| 4 m | 214.4 | 3.97–4.03 m | 3.73–4.30 m | 4.16 m |
| 8 m | 183.2 | 7.88–8.13 m | 7.02–9.30 m | 8.32 m |
| 16 m | 167.4 | 15.51–16.52 m | 12.50–22.21 m | 16.64 m |
| 30 m | 159.9 | 28.34–31.86 m | 19.69–62.98 m | 31.20 m |

From 2 m to 16 m, eight times as far, the band from half a pixel grows from 0.017 to 1.0 m: about 60 times as wide, close to the $8^2 = 64$ the formula predicts for a level camera. A pitch error is worse still. The base of something 16 m away is only $\arctan(0.5/16) = 1.8°$ below the horizon, so a 0.5° tilt as the robot drives over a bump moves the estimate between 12.5 and 22 m. A height error, by contrast, scales every range by the same 4 %.

Floor ranging is very useful close up: it is how many robots judge where an obstacle's base is. Beyond a few metres it needs an accurate, constantly updated pitch. An IMU's gravity reading, or the horizon itself (next section), can provide one.

## 7. Vanishing points and the horizon

Lines that are parallel in the world are not parallel in the image: they meet at a **vanishing point**. A line through $X_0$ with direction $d$ has points $X_0 + s d$. As $s \to \infty$, the homogeneous point $(X_0 + s d, 1)$, divided by $s$, tends to $(d, 0)$: a point at infinity. Its image does not depend on $X_0$:

$$
\lambda\, \tilde{v} = K\, [\, R \mid t \,] \begin{bmatrix} d \\ 0 \end{bmatrix} = K R\, d
$$

Every line with direction $d$ vanishes at the same pixel, and the translation $t$ plays no part. Lines parallel to the image plane ($(R d)_z = 0$) stay parallel.

Every horizontal direction vanishes somewhere on one line, the **horizon**. For a camera pitched down by $\theta$, it is the row $v = c_y - f \tan\theta$.

In the simulation, 9 lines along the corridor (floor edges, tile lines and the walls' top edges) meet in the image at $(319.500, 151.337)$, exactly $K R d$ for $d = (1, 0, 0)$. Diagonal tile lines, direction $(1, 1, 0)$, meet at $(-188.2, 151.34)$: off the edge of the image, but on the same horizon row $239.5 - 500 \tan 10° = 151.34$.

Reverse it and the camera's pitch can be read off the image: $\theta = \arctan\!\big((c_y - v_{vp}) / f\big) = 10.0000°$. Each pixel of error in the vanishing point costs only 0.11°, so man-made scenes full of parallel lines make a good attitude sensor. Notice also that the box's top corner, at exactly the camera's height, lies on the horizon too. Anything level with the camera does.

## 8. Focal length against position

Change the focal length from the same place and every pixel just moves further from the principal point. In the simulation, doubling $f$ moves every point exactly twice as far, to $10^{-12}$ px. Zooming is cropping and enlarging, and nothing changes shape.

Perspective, how big near things are compared with far ones, depends only on **where** the camera is. The **dolly zoom** proves it: walk back while zooming in, so the box's front face stays 125 px wide, and watch the corridor's end wall, 12 m along:

| $f$ | Field of view | Camera to box | End wall | End wall ÷ box face |
|---|---|---|---|---|
| 250 px | 104.0° | 1 m | 73 px | 0.58 |
| 500 px | 65.2° | 2 m | 130 px | 1.04 |
| 1000 px | 35.5° | 4 m | 213 px | 1.71 |
| 2000 px | 18.2° | 8 m | 315 px | 2.52 |

The box looks the same in every image, while the background grows four times. From far away, near and far objects are at similar distances, so they shrink by similar factors and a long lens seems to flatten depth. Close up with a wide lens, near things loom. For a robot, a wide lens sees more of its surroundings but spends fewer pixels on each object (Section 10).

## 9. Lens distortion

Real lenses aren't pinholes, and wide-angle lenses especially bend rays more towards the edge of the image. The standard model (Brown–Conrady) distorts the **normalized** coordinates $x = X_c / Z_c$, $y = Y_c / Z_c$:

$$
\begin{aligned}
x_d &= x\, (1 + k_1 r^2 + k_2 r^4) + 2 p_1 x y + p_2 (r^2 + 2 x^2) \\
y_d &= y\, (1 + k_1 r^2 + k_2 r^4) + p_1 (r^2 + 2 y^2) + 2 p_2 x y
\end{aligned}
$$

with $r^2 = x^2 + y^2$, and then $(u, v) = K (x_d, y_d, 1)$. The radial terms $k_1, k_2$ dominate: $k_1 < 0$ is **barrel** distortion, which squeezes the edges in, and $k_1 > 0$ is pincushion. The tangential terms $p_1, p_2$ model a lens slightly tilted against the sensor.

The simulation gives its camera a wide-angle lens, $k_1 = -0.28$, $k_2 = 0.07$:

| | |
|---|---|
| The image corner ($r = 0.80$) | moves 59.9 px towards the centre |
| The floor line 1 m ahead, across the bottom of the image | bows by 19.3 px |
| The floor line 4 m ahead, nearer the middle | bows by 0.9 px |
| The floor's centre line, through the principal point | stays straight ($10^{-13}$ px) |

Radial distortion moves points along lines through the centre, so lines through the centre stay straight, and the bending grows quickly towards the edges.

There is no closed-form inverse. To **undistort** a pixel, iterate: start with $x = x_d$, then repeat $x \leftarrow (x_d - \text{tangential}(x)) / (1 + k_1 r^2 + k_2 r^4)$. The error at the image corner:

| Iterations | 1 | 2 | 3 | 5 | 10 | 20 |
|---|---|---|---|---|---|---|
| Error | 16 px | 4.6 px | 1.3 px | 0.1 px | $2 \times 10^{-4}$ px | $8 \times 10^{-10}$ px |

Each iteration cuts the error by a factor of about 3.5 here. Every geometric computation in this lesson, from rays to vanishing points, assumes undistorted pixels. So in practice the first step is to undistort the feature points, or remap the whole image once, with a lookup table built by this same iteration.

## 10. Pixel footprint

At distance $Z$, one pixel covers $Z / f_x$ metres. A person 0.45 m wide, straight ahead:

| Distance | One pixel covers | 640 px wide ($f$ = 500) | 1920 px wide ($f$ = 1500) |
|---|---|---|---|
| 1 m | 0.2 cm | 225 px | 675 px |
| 5 m | 1.0 cm | 45 px | 135 px |
| 10 m | 2.0 cm | 22.5 px | 67.5 px |
| 20 m | 4.0 cm | 11.2 px | 33.8 px |
| 50 m | 10.0 cm | 4.5 px | 13.5 px |

A detector that needs about 20 pixels across an object finds this person out to 11 m with the 640-pixel camera, and to 34 m with a 1920-pixel camera of the same field of view. To see further, a robot needs more pixels or a narrower lens.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the Camera Lab](tool.html) (works on the course website). **Project**: a corridor in 3D beside the camera's image; move the camera, change $f$, show the rays and the vanishing point, and try the dolly zoom. **Depth**: range a box on the floor from its pixel row, with the error band from pixel and pitch errors, and see how a bigger box further away gives the same image. **Lens**: bend a grid with $k_1$ and $k_2$, then undistort it.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Mixing the robot frame ($x$ forward, $z$ up) with the camera frame ($z$ forward, $y$ down) | The image shows the floor on the side, or upside down | A fixed rotation between them; build $R$ with the camera's axes as rows |
| Using the camera's pose as the extrinsics | Everything appears mirrored or in the wrong place | $X_c = R X_w + t$ is the pose **inverted**: $R = R_{wc}^\top$, $t = -R C$ |
| Focal length in millimetres in $K$ | Absurdly small images | $f_x = f / \text{pixel size}$, in pixels |
| Projecting points behind the camera | Ghost points mirrored through the centre | Drop (or clip) points with $Z_c \le 0$ |
| Forgetting to divide by $\lambda$ | Pixel coordinates in the thousands | $(u, v) = (\tilde u / \tilde w, \tilde v / \tilde w)$ |
| Ranging far objects from the floor with a nominal pitch | Errors of metres at 15 m | Measure pitch continuously; trust floor ranges only close up |
| Applying the pinhole model to distorted pixels | Rays and vanishing points off by pixels near the edges | Undistort first |

---

## Check your understanding

<details>
<summary>1. A 6 mm lens on a sensor with 3 µm pixels, 1280 × 1024 pixels. What is $f_x$, and the horizontal field of view?</summary>

$f_x = 6\ \text{mm} / 3\ \text{µm} = 2000$ px. The horizontal field of view is $2 \arctan(1280 / 4000) = 2 \times 17.7° = 35.5°$.

</details>

<details>
<summary>2. Why does $P = K[R \mid t]$ have 11 degrees of freedom, not 12?</summary>

$P$ is only defined up to scale: $kP$ gives the same pixels for every $k \ne 0$, because the scale cancels in the division by $\lambda$. So the 12 entries carry 11 independent numbers: 5 intrinsic ($f_x, f_y, c_x, c_y, s$) and 6 extrinsic (3 for rotation, 3 for translation).

</details>

<details>
<summary>3. A robot sees a ball 40 px wide. Can it tell how far away the ball is?</summary>

Only if it knows the ball's size. A ball of diameter $D$ at distance $Z$ is about $f D / Z$ pixels wide, so only the ratio $D / Z$ is measured. With a known $D$ (a regulation football), $Z = f D / 40$. Otherwise it needs another cue: where the ball touches the floor, a second view, or a depth sensor.

</details>

<details>
<summary>4. Why do parallel lines on the floor meet in the image, and where?</summary>

A line's points $X_0 + s d$ are, for large $s$, dominated by $s d$, and their projections tend to the image of the point at infinity $(d, 0)$, which is $K R d$, the same for every line with direction $d$. All horizontal directions vanish on the horizon, the row $c_y - f \tan\theta$ for a camera pitched down by $\theta$.

</details>

<details>
<summary>5. Ranging off the floor, the error at 16 m was about 60 times the error at 2 m. Why is it quadratic?</summary>

The row measures the angle below the horizon, which for a level camera is $\arctan(h / Z) \approx h / Z$. Its derivative with respect to $Z$ is $-h / Z^2$, so a fixed angular error $\delta$ (a fraction of a pixel, or a tilt) gives a range error $\delta Z^2 / h$. Far away, the angle hardly changes with distance, so a small angle error is a big distance error.

</details>

---

## Your turn

### 1. Run the simulation
```bash
python modules/12-perception/01-pinhole-camera/sim/camera_sim.py
```

It prints all seven acts (in well under a second) and animates three panels as the robot drives down the corridor:

- the world: the camera's frustum and the rays from the box's corners to the camera centre
- the camera's image, with the vanishing point and the horizon
- the range to the box from its base's pixel row, with the band from a 0.5° pitch error

Try:

```bash
# just the numbers
python modules/12-perception/01-pinhole-camera/sim/camera_sim.py --headless

# save the animation
python modules/12-perception/01-pinhole-camera/sim/camera_sim.py --save camera.gif
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/12-perception/01-pinhole-camera
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `to_homogeneous` | Append a 1 |
| 2 | `from_homogeneous` | Divide by the last coordinate |
| 3 | `intrinsics_from_sensor` | Focal length in pixels, $K$ |
| 4 | `look_at` | Extrinsics from a position and a target |
| 5 | `project` | World points to pixels and depths |
| 6 | `projection_matrix` | $P = K[R \mid t]$ |
| 7 | `camera_center` | The null space of $P$ |
| 8 | `back_project` | A pixel's ray |
| 9 | `ground_intersection` | Range from the floor |
| 10 | `vanishing_point` | $K R d$ |
| 11 | `field_of_view` | From $K$ and the image size |
| 12 | `distort` | Brown–Conrady radial and tangential |
| 13 | `undistort` | Fixed-point inversion |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- R. Hartley and A. Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed., Cambridge University Press, 2004, chapter 6.
- R. Szeliski, *Computer Vision: Algorithms and Applications*, 2nd ed., Springer, 2022, chapter 2.
- P. Corke, *Robotics, Vision and Control*, 3rd ed., Springer, 2023, chapter 13.
- D. C. Brown, "Decentering distortion of lenses", *Photogrammetric Engineering*, 1966.

**Previous:** [11.5 Local planning: the Dynamic Window Approach](../../11-motion-planning/05-dynamic-window/) · **Next:** [12.2 Camera calibration](../02-camera-calibration/)
