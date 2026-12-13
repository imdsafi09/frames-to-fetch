# 12.2 Camera calibration

Lesson 12.1 built the camera model: a lens with focal lengths $f_x, f_y$, a principal point $(c_x, c_y)$ and distortion coefficients $k_1, k_2$, placed in the world by $(R, t)$. Every formula there assumed these numbers were known. They aren't: the datasheet gives a nominal focal length, give or take a few percent; the sensor is never exactly centred behind the lens; and nobody prints a lens's distortion on the box.

**Calibration** measures them. Show the camera an object whose geometry you know exactly, a printed checkerboard, from several angles. Find the corners in each image. Then find the camera that would have produced exactly those pixels. This lesson builds the standard method piece by piece: a linear estimate, a closed form for the intrinsics, and a nonlinear refinement. It then finds out what makes a calibration good and how to tell when one isn't.

> **Learning objectives.** By the end of this lesson you can:
> - estimate a projection matrix from 3D–2D correspondences with the DLT, and split it into $K$, $R$ and $t$
> - explain why the DLT's points must be normalized, and what a linear method can't model
> - estimate the homography between a plane and its image
> - derive Zhang's constraints on the intrinsics from the homographies of a planar board
> - refine the full camera model by minimizing the reprojection error with Levenberg–Marquardt
> - choose views and a distortion model that make the calibration trustworthy, and read the reprojection error correctly

---

## 1. The DLT: a projection matrix from correspondences

Suppose you know the 3D positions $X_j$ of some points and have found their pixels $(u_j, v_j)$. The projection $\lambda (u, v, 1)^\top = P (X, 1)^\top$ hides the unknown scale $\lambda$. Eliminate it: $\lambda$ is the third row, $p_3^\top \tilde X$, so $u\, p_3^\top \tilde X = p_1^\top \tilde X$ and $v\, p_3^\top \tilde X = p_2^\top \tilde X$. Both are **linear** in the twelve entries of $P$:

$$
\begin{bmatrix} \tilde X^\top & 0^\top & -u\,\tilde X^\top \\ 0^\top & \tilde X^\top & -v\,\tilde X^\top \end{bmatrix}
\begin{bmatrix} p_1 \\ p_2 \\ p_3 \end{bmatrix} = 0
$$

Stack two rows per point into a matrix $A$ and solve $A p = 0$. With noise there is no exact solution, so take the $p$ with $\lVert p \rVert = 1$ that makes $\lVert A p \rVert$ smallest: the right singular vector of $A$ with the smallest singular value. This is the **Direct Linear Transform** (DLT). $P$ has 11 degrees of freedom (it is defined up to scale), so it needs at least 6 points, and they must not all lie in one plane: a plane's points leave a whole family of $P$'s that fit.

**Splitting $P$ into $K$, $R$, $t$.** The left $3 \times 3$ block is $M = K R$: an upper-triangular matrix times a rotation. That is an **RQ decomposition**, the mirror image of the QR decomposition, and numerical libraries provide it (or build it from QR by reversing the rows). Fix the signs so $K$ has a positive diagonal, scale so $K_{33} = 1$, and the last column gives $t = K^{-1} p_4$.

**The simulation's camera.** A 640 × 480 camera with $f_x = 520$, $f_y = 515$, $c = (325, 242)$ px and a wide-angle lens, $k_1 = -0.25$, $k_2 = 0.08$. Its corners are found with 0.3 px of noise on each axis, a realistic figure for a corner detector with sub-pixel refinement. Act 1 points it at a calibration rig: three faces of a 25 cm cube corner, 6 × 6 points each (91 in all), 0.9 m away.

With no noise and no distortion, the DLT recovers $K$ to $2 \times 10^{-12}$ px: it is exact. With noise, over 200 trials:

| Rig, lens | Median $\lvert f_x \text{ error} \rvert$ | Median $\lvert c_x \text{ error} \rvert$ | Condition number of $A$ |
|-----------|------|------|------|
| normalized, pinhole lens | 1.76 px | 1.51 px | 4.05 |
| not normalized, pinhole lens | 1.80 px | 1.49 px | $3.8 \times 10^4$ |
| not normalized, the rig in millimetres | 1.72 px | 1.40 px | $2.6 \times 10^5$ |
| normalized, the real (distorting) lens | 1.64 px | **10.67 px** | 4.04 |

**Normalization.** Without it, $A$ mixes entries near 1 (coordinates in metres) with entries near $10^5$ (pixels times metres), and its condition number depends on the units you happened to choose. Hartley's fix is to translate each set of points to its centroid and scale it so the average distance from the origin is $\sqrt 2$ (in 2D) or $\sqrt 3$ (in 3D), solve, and undo the transforms:

$$
P = T_{2}^{-1}\, \hat P\, T_{3}
$$

The condition number drops to about 4, whatever the units. Here, in double precision with an SVD, the unnormalized answers are barely worse; the difference shows with larger images, single precision, or less careful solvers. Normalizing is cheap insurance, and it makes the answer independent of whether the rig was measured in metres or millimetres.

**The lens matters far more.** A linear model can't bend rays. Faced with a wide-angle lens, the DLT fits the best pinhole camera it can, and the principal point comes out 10 px off. The DLT is a starting point, not the answer.

## 2. A flat board: homographies

A 3D rig has to be built and measured precisely. A flat checkerboard can be printed on a laser printer and glued to glass. Put the board in its own plane, $Z = 0$, and the projection loses a column:

$$
\lambda \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = K \begin{bmatrix} r_1 & r_2 & r_3 & t \end{bmatrix} \begin{bmatrix} X \\ Y \\ 0 \\ 1 \end{bmatrix} = \underbrace{K \begin{bmatrix} r_1 & r_2 & t \end{bmatrix}}_{H} \begin{bmatrix} X \\ Y \\ 1 \end{bmatrix}
$$

The map from the board's plane to the image is a $3 \times 3$ **homography** $H$, defined up to scale: 8 degrees of freedom, so 4 points. It is estimated exactly like the DLT, two rows per corner (now with 9 unknowns), with normalized coordinates. A 9 × 6 board gives 54 corners per view, plenty.

But one plane can't give $K$ on its own: $H$ has 8 numbers, and they must cover 6 for the pose and 4 or 5 for $K$.

## 3. Zhang's method: constraints on $K$

The columns of $H$ are $h_1 = s K r_1$, $h_2 = s K r_2$ (and $h_3 = s K t$), for an unknown scale $s$. The rotation's columns $r_1$ and $r_2$ are perpendicular unit vectors. Undo $K$:

$$
\begin{aligned}
r_1^\top r_2 = 0 \;&\Rightarrow\; h_1^\top K^{-\top} K^{-1} h_2 = 0 \\
\lVert r_1 \rVert = \lVert r_2 \rVert \;&\Rightarrow\; h_1^\top K^{-\top} K^{-1} h_1 = h_2^\top K^{-\top} K^{-1} h_2
\end{aligned}
$$

Each view of the board gives two equations on the symmetric matrix $B = K^{-\top} K^{-1}$. They are linear in $B$'s six distinct entries $b = (B_{11}, B_{12}, B_{22}, B_{13}, B_{23}, B_{33})$:

$$
h_i^\top B\, h_j = v_{ij}^\top b, \qquad
\begin{bmatrix} v_{12}^\top \\ (v_{11} - v_{22})^\top \end{bmatrix} b = 0
$$

with $v_{ij} = (h_{1i} h_{1j},\; h_{1i} h_{2j} + h_{2i} h_{1j},\; h_{2i} h_{2j},\; h_{3i} h_{1j} + h_{1i} h_{3j},\; h_{3i} h_{2j} + h_{2i} h_{3j},\; h_{3i} h_{3j})$, where $h_{ki}$ is entry $k$ of column $i$. Stack two rows per view, solve $V b = 0$ by the SVD again, and read $K$ off $B$ in closed form (the formulas are in Zhang's paper and in `solutions.py`). $b$ has 5 unknowns up to scale: 3 views, or 2 if you add the row $B_{12} = 0$ (zero skew, true of every modern sensor).

Then each view's pose follows from $K$: $r_1 = \lambda K^{-1} h_1$, $r_2 = \lambda K^{-1} h_2$, $r_3 = r_1 \times r_2$, $t = \lambda K^{-1} h_3$ with $\lambda = 1 / \lVert K^{-1} h_1 \rVert$, the sign chosen so the board is in front of the camera ($t_z > 0$). With noise, $[r_1\ r_2\ r_3]$ isn't quite a rotation; the SVD gives the nearest one.

**Tilt is essential.** A board facing the camera squarely, moved closer, makes the same image as the same board seen through a longer lens. With $r_1, r_2$ in the image plane, both constraints hold for any focal length; only foreshortening separates focal length from distance. Act 4 takes 10 views, tilted by at most a given angle, 25 trials each:

| Maximum tilt | Closed form failed | Median $\lvert f_x \text{ error} \rvert$, closed form | after refinement | Map error |
|------|------|------|------|------|
| 0° | 16 of 25 | 201 px | 82.5 px | 30.8 px |
| 5° | 3 | 308 px | 45.8 px | 18.3 px |
| 15° | 0 | 138 px | 5.7 px | 2.1 px |
| 30° | 0 | 41 px | 1.2 px | 0.77 px |
| 45° | 0 | 35 px | 1.1 px | 0.54 px |

"Failed" means $B$ came out with no valid $K$ (a negative under a square root). The **map error** is the measure that matters: where the calibrated model puts a ray, against where the true camera does, averaged over a grid covering the whole image (after aligning the two by the best rotation, which the poses absorb). Tilt the board by 30° or more.

## 4. Refinement: minimizing the reprojection error

The closed form minimizes an algebraic quantity, ignores the lens, and treats every view separately. On act 2's 12 views it gives:

| | $f_x$ | $f_y$ | $c_x$ | $c_y$ | $k_1$ | $k_2$ | Reprojection RMS | Map error |
|--|--|--|--|--|--|--|--|--|
| true | 520.00 | 515.00 | 325.00 | 242.00 | −0.250 | +0.080 | | |
| closed form (pinhole) | 510.52 | 498.93 | 265.17 | 260.09 | | | 2.86 px | 22.3 px (97 max) |
| refined, $k_1, k_2$ | 520.13 | 515.32 | 321.09 | 240.75 | −0.245 | +0.073 | 0.430 px | 0.37 px (0.97 max) |

The refinement minimizes what we actually care about, the **reprojection error**: the distance, in pixels, between each detected corner and where the model predicts it,

$$
E(\theta) = \sum_{i=1}^{N} \sum_{j=1}^{54} \bigl\lVert u_{ij} - \pi(K, k;\; R_i, t_i;\; X_j) \bigr\rVert^2
$$

over all the unknowns $\theta$ at once: $f_x, f_y, c_x, c_y$, the distortion, and every view's rotation (as a rotation vector) and translation. For 12 views that is $4 + 2 + 72 = 78$ unknowns, against $2 \times 54 \times 12 = 1296$ residuals. $\pi$ is Lesson 12.1's projection with distortion.

This is nonlinear least squares, solved by **Levenberg–Marquardt**. Linearize the residuals $r(\theta + \delta) \approx r + J \delta$ and solve

$$
(J^\top J + \mu\, \mathrm{diag}(J^\top J))\, \delta = -J^\top r
$$

With $\mu$ small this is a Gauss–Newton step (the minimum of the linearization); with $\mu$ large it is a short step downhill. If a step lowers $E$, accept it and shrink $\mu$ by 10; if not, reject it and grow $\mu$ by 10. Each view's pose only affects its own 108 residuals, so $J$ is mostly zeros: the sim builds it block by block.

Starting from the closed form, with $k = 0$, the RMS goes 2.86, 1.32, 0.547, 0.493, 0.432, 0.430 px, and stops after 7 iterations. It never goes up: LM only accepts steps that help.

Note $c_x$: 4 px off, yet the map error is 0.37 px. A camera with its principal point a little to the left and turned a little to the right makes almost the same images, and the views' poses soak up the difference. Comparing the parameters themselves exaggerates the error; comparing where rays land doesn't.

## 5. How many views, and where

Act 3 calibrates from more and more views (25 trials each, tilted up to 40°, all over the image):

| Views | Failed | Median $\lvert f_x \text{ error} \rvert$ | Median $\lvert c_x \text{ error} \rvert$ | Median map error |
|------|------|------|------|------|
| 2 | 5 | 9.59 px | 10.42 px | 4.40 px |
| 3 | 2 | 2.94 px | 3.56 px | 1.28 px |
| 5 | 0 | 1.75 px | 1.74 px | 0.89 px |
| 10 | 0 | 1.31 px | 2.37 px | 0.60 px |
| 20 | 0 | 0.82 px | 1.02 px | 0.42 px |

Two views is the bare minimum and fragile; from 10 or so the gains are slow. 15–25 views is the usual advice.

**Where the board was matters as much as how many times.** Act 5 compares distortion models, with 12 views spread over the whole image or kept near the centre (25 trials):

| Views | Model | Reprojection RMS | Map error RMS | Map error max (corners) |
|------|------|------|------|------|
| all over the image | pinhole | 1.482 px | 40.5 px | 124 px |
| | $k_1$ | 0.432 px | 1.84 px | 11.9 px |
| | $k_1, k_2$ | 0.405 px | **0.61 px** | 1.69 px |
| | $k_1, k_2, k_3$ | 0.405 px | 0.83 px | 3.07 px |
| only near the centre | pinhole | 0.587 px | 31.3 px | 94 px |
| | $k_1$ | 0.409 px | 4.22 px | 25.4 px |
| | $k_1, k_2$ | 0.409 px | 4.29 px | 26.8 px |
| | $k_1, k_2, k_3$ | 0.409 px | **67.0 px** | **504 px** |

Two lessons:

- **Too simple a model shows.** The pinhole's reprojection error is 1.5 px, well above the noise, and its residuals form a pattern: they point inward at the edges, the barrel distortion it can't express. $k_1, k_2$ brings the RMS down to the noise; $k_3$ adds nothing.
- **Too little coverage doesn't show.** Views only near the centre fit just as well: the reprojection error is the same 0.41 px. But the distortion polynomial is fitted where $r$ is small and extrapolated to the corners, where $r^6$ explodes. The extra freedom of $k_3$ makes the map 500 px wrong in the corners, and nothing in the fit warns you: **the reprojection error is measured only where the board was.** Hold the board in the corners and near the edges of the image too.

## 6. Reading the reprojection error

A calibration report gives one number: the reprojection RMS. What should it be? Act 6 varies the corner noise (12 views, 25 trials):

| Noise per axis $\sigma$ | Reprojection RMS | Ratio to $\sigma$ | Median $\lvert f_x \text{ error} \rvert$ | Map error |
|------|------|------|------|------|
| 0.1 px | 0.137 px | 1.37 | 0.43 px | 0.19 px |
| 0.3 px | 0.411 px | 1.37 | 1.31 px | 0.61 px |
| 1.0 px | 1.385 px | 1.39 | 2.52 px | 1.20 px |

Noise of $\sigma$ on each axis is a distance error of RMS $\sqrt 2\, \sigma$. The fit absorbs a little of it, $p$ unknowns out of $m$ residuals, so the expected RMS is

$$
\sqrt 2\, \sigma \sqrt{1 - p / m} = 1.414 \times \sqrt{1 - 78 / 1296}\; \sigma = 1.37\, \sigma
$$

exactly what was measured. So:

- The reprojection error measures the **corner detector's noise**, not the calibration's accuracy. A good calibration has it close to the noise you expect (a few tenths of a pixel with sub-pixel corners).
- Much larger means a wrong model (distortion missing), bad detections (a blurred view, a mis-ordered board), or a board that isn't flat.
- It can't be made zero, and a suspiciously small one with few views is a warning: the model may be fitting the noise.
- The calibration's own error, the map error, falls with more views and better coverage; the reprojection error doesn't.

## 7. What calibration buys

Act 7 locates a board 0.5 m away and 0.15 m to the side from a single image, by estimating its pose from its corners, with three different camera models:

Two boards, one in the centre of the image and one near a corner, 231 mm apart and turned 28.9° from each other. Locate both and measure between them: the separation and the relative angle don't depend on how the camera frame happens to be oriented, so they test the camera model alone.

| Camera model | Separation off by | Relative angle off by |
|------|------|------|
| nominal: $f = 500$ px from the datasheet, centred, no distortion | 4.7 mm | 19.8° |
| closed form only (act 2) | 3.1 mm | 21.5° |
| fully calibrated (act 2) | **0.3 mm** | **0.02°** |

Without the distortion model, the board near the corner is seen through the most bent part of the lens, and its orientation comes out 20° wrong. The closed form is no better than the datasheet: it too is a pinhole. That error goes straight into every map built and every object grasped. The full calibration is what makes the camera a measuring instrument.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the Calibration Lab](tool.html) (works on the course website). **Views**: drag and tilt a checkerboard in front of the camera, add views, and calibrate; see the residuals, $K$ against the truth, and the map error over the image. Try the face-on and centre-only presets, and change the distortion model. **Refine**: step Levenberg–Marquardt one iteration at a time from Zhang's closed form. **DLT**: estimate $P$ from a 3D rig, with and without normalization, in metres or millimetres, through a pinhole or the real lens.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| All views face-on | $f$ wildly wrong, or no solution | Tilt the board 30–45° in different directions |
| Views only in the centre of the image | Good reprojection error, bad undistortion at the edges | Cover the whole image, corners included |
| Too many distortion terms for the coverage | The undistorted image bends wildly at the edges | Use $k_1, k_2$ unless the views reach the corners and $k_3$ is needed |
| Judging the calibration by its reprojection error alone | Confidence in a calibration that is wrong away from the board | Check coverage, and the error on views not used in the fit |
| Unnormalized DLT | Results that change with the units | Normalize points to centroid 0, mean distance $\sqrt 2$ or $\sqrt 3$ |
| Board not flat, or printed at the wrong scale | Reprojection error well above the noise; wrong translations | Mount the print on glass or aluminium; measure the squares |
| Changing focus or zoom after calibrating | Calibration silently wrong | Fix the lens (tape it) and recalibrate if it changes |
| Corners in a different order in some views | A few views with huge residuals | Use an asymmetric board, or check the detector's ordering |

---

## Check your understanding

<details>
<summary>1. Why does the DLT need at least 6 points, and why can't they all lie in one plane?</summary>

$P$ has 12 entries but is defined up to scale, so 11 unknowns, and each point gives 2 equations: $\lceil 11 / 2 \rceil = 6$. If all the points lie in a plane, say $Z = 0$, the third column of $P$ multiplies only zeros: any value fits, and $A$ has a null space of more than one dimension. A plane determines a homography, not a projection matrix.

</details>

<details>
<summary>2. Each view of a board gives two constraints on $B = K^{-\top} K^{-1}$. Where do they come from?</summary>

From the rotation: its first two columns are perpendicular and have equal length. $r_1 = K^{-1} h_1 / s$ and $r_2 = K^{-1} h_2 / s$, so $h_1^\top B h_2 = 0$ and $h_1^\top B h_1 = h_2^\top B h_2$. The unknown scale $s$ cancels in both. $B$ has 5 unknowns up to scale, so 3 views, or 2 with zero skew.

</details>

<details>
<summary>3. A calibration report says reprojection RMS 0.08 px from 4 views with a 6-coefficient distortion model. Should you trust it?</summary>

No. Corner detectors are good to a few tenths of a pixel at best, so 0.08 px suggests the model is absorbing noise, which a large model on few views can do. It also says nothing about the image areas the 4 views didn't cover, where a high-order polynomial can be badly wrong. Take more views covering the whole image, check the error on views left out of the fit, and use fewer distortion terms.

</details>

<details>
<summary>4. Why does the refinement estimate every view's pose too, when we only want $K$ and the distortion?</summary>

Because the corners' pixels depend on both, and the poses are unknown. Holding the poses fixed at the closed form's estimates would bake their errors into $K$. Estimating all of them jointly finds the camera and the poses that together explain the pixels best. The poses are a by-product, and a useful one: they are the input to hand-eye calibration, which finds where the camera sits on a robot arm.

</details>

<details>
<summary>5. The reprojection error went from 0.42 px to 0.41 px when you added $k_3$. Keep it?</summary>

Probably not. The improvement is tiny compared with the noise, and act 5 shows the cost: $k_3$ is a high power of $r$ that the views constrain only where the board was, and it made the corners worse even with good coverage (0.83 px against 0.61 px). Add a term when it lowers the error clearly and removes a pattern from the residuals; otherwise keep the simpler model.

</details>

---

## Your turn

### 1. Run the simulation
```bash
python modules/12-perception/02-camera-calibration/sim/calib_sim.py
```

It prints all seven acts (about a minute and a half: acts 3–6 calibrate several hundred times) and animates act 2's calibration:

- the 12 board poses in front of the camera
- the corners' residuals (magnified) at each Levenberg–Marquardt iteration, shrinking from the closed form's pattern to noise
- the reprojection RMS by iteration, approaching $\sqrt 2\, \sigma$

Try:

```bash
# just the numbers
python modules/12-perception/02-camera-calibration/sim/calib_sim.py --headless

# a different random camera placement and noise
python modules/12-perception/02-camera-calibration/sim/calib_sim.py --seed 2

# save the animation
python modules/12-perception/02-camera-calibration/sim/calib_sim.py --save calib.gif
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/12-perception/02-camera-calibration
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `normalize_points` | Hartley normalization |
| 2 | `dlt_projection` | $P$ from 3D–2D correspondences |
| 3 | `rq` | $M = K R$ |
| 4 | `decompose_projection` | $K$, $R$, $t$ from $P$ |
| 5 | `homography_dlt` | $H$ from a plane to the image |
| 6 | `zhang_v` | The vector $v_{ij}$ |
| 7 | `intrinsics_from_homographies` | Zhang's closed form for $K$ |
| 8 | `extrinsics_from_homography` | A view's pose from $K$ and $H$ |
| 9 | `project_board` | Projection with radial distortion |
| 10 | `reprojection_rms` | The fit's RMS, in pixels |
| 11 | `refine` | Levenberg–Marquardt over everything |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- Z. Zhang, "A flexible new technique for camera calibration", *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 22(11), 2000.
- R. Hartley and A. Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed., Cambridge University Press, 2004, chapters 4 and 7.
- R. Hartley, "In defense of the eight-point algorithm", *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 19(6), 1997 (normalization).
- R. Szeliski, *Computer Vision: Algorithms and Applications*, 2nd ed., Springer, 2022, chapter 11.
- The OpenCV calibration tutorial, which implements this method (`cv2.calibrateCamera`).

**Previous:** [12.1 The pinhole camera model and projection](../01-pinhole-camera/) · **Next:** [12.3 Features, matching and visual odometry](../03-features-vo/)
