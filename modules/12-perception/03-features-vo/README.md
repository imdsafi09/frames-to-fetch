# 12.3 Features, matching and visual odometry

Lessons 12.1 and 12.2 built a calibrated camera: for every pixel we know the ray it sees. Now put that camera on a moving robot. Between one frame and the next the whole image shifts, and **how** it shifts depends on how the robot moved. Visual odometry (VO) runs that backwards: from two images, recover the camera's motion between them.

Three problems stand in the way. We need points that can be found again in the next image (**features**). We need to know which point in one image is which in the other (**matching**), and some of those matches will be wrong. And we need the geometry that links a camera's motion to how its matched points move (**epipolar geometry**). This lesson builds all three, then chains frame-to-frame motions around a room and watches the error grow.

> **Learning objectives.** By the end of this lesson you can:
> - explain what makes a good feature, and detect corners with the Harris detector
> - match features between images, and reject ambiguous matches with the ratio test and mutual consistency
> - derive the epipolar constraint $x_2^\top E\, x_1 = 0$ and estimate $E$ with the eight-point algorithm
> - make the estimate robust to wrong matches with RANSAC, and compute how many samples it needs
> - recover the camera's rotation and translation direction from $E$, and triangulate points
> - explain why one camera can't measure scale, and why visual odometry drifts

---

## 1. What makes a good feature

Take a small window of the image and slide it a little. In a flat region, nothing changes. On an edge, sliding along the edge changes nothing, and only sliding across it does. At a **corner**, every direction of slide changes the window. Only a corner can be found again unambiguously in the next image.

Make it quantitative. Sliding the window by $(\Delta x, \Delta y)$ changes the image by about $I_x \Delta x + I_y \Delta y$, where $I_x, I_y$ are the image gradients. Summing the squared change over the window, weighted by a Gaussian $w$:

$$
\sum w\, (I_x \Delta x + I_y \Delta y)^2 = \begin{bmatrix} \Delta x & \Delta y \end{bmatrix} S \begin{bmatrix} \Delta x \\ \Delta y \end{bmatrix}, \qquad
S = \sum w \begin{bmatrix} I_x^2 & I_x I_y \\ I_x I_y & I_y^2 \end{bmatrix}
$$

$S$ is the **structure tensor**. Its eigenvalues $\lambda_1 \ge \lambda_2$ say how much the window changes in the most and the least sensitive directions:

| | $\lambda_1$ | $\lambda_2$ |
|--|--|--|
| flat | small | small |
| edge | large | small |
| corner | large | large |

**Harris** avoids the eigenvalues with $R = \det S - k\, (\operatorname{tr} S)^2 = \lambda_1 \lambda_2 - k (\lambda_1 + \lambda_2)^2$, with $k \approx 0.04$–$0.06$. It is large and positive at corners, negative on edges, and near zero on flat ground. The corners are the local maxima of $R$ above a threshold (**non-maximum suppression**).

**The simulation's test image.** Act 1 renders a 320 × 240 image: rectangles, a turned square, a triangle, a disc, 40 small squares at random and a 5 × 4 checkerboard, with a little noise. At three pixels:

| Pixel | $\lambda_1$ | $\lambda_2$ | $R$ |
|------|------|------|------|
| a corner of the top-left rectangle | 0.0223 | 0.0104 | $+1.8 \times 10^{-4}$ |
| the middle of its top edge | 0.0383 | 0.00001 | $-7.3 \times 10^{-5}$ |
| inside it | 0.00003 | 0.00002 | $+4 \times 10^{-10}$ |

The detector finds 83 corners. A feature is useful only if it is found again, so act 1 transforms the image and counts the corners detected within 2 px of where they should be:

| Transform | Found again |
|------|------|
| shifted by (7.3, 4.6) px | 100 % |
| rotated by 30° | 96 % |
| more noise (σ 0.01 → 0.05) | 99 % |
| out of focus (blurred, σ = 2 px) | 72 % |
| half the size | 76 % |

$S$ is built from gradients, which turn with the image, so Harris doesn't care about rotation. But its window has a fixed size: blur rounds the corners off and merges close ones, and zooming out shrinks small squares into blobs. Detectors used for VO in practice (FAST, ORB, SIFT) also search an **image pyramid**, the image at several sizes, so a feature is found at the scale where it looks like a corner.

## 2. Matching

Each corner needs a **descriptor**: a vector that describes its surroundings, so the same corner in another image has a similar vector. The simplest is the patch itself: the 11 × 11 pixels around the corner, with the mean subtracted and scaled to unit length (then the Euclidean distance between two patches is a function of their correlation). SIFT and ORB use cleverer descriptors that survive rotation and lighting changes, but the matching is the same: for each descriptor in image 1, find the **nearest** in image 2.

The nearest neighbour is often wrong. Two filters help:

- **The ratio test** (Lowe): accept the nearest only if it is clearly nearer than the second nearest, $d_1 < 0.8\, d_2$. A corner of a checkerboard looks like every other corner of it, so its two best candidates are nearly equally good, and it's dropped.
- **Mutual consistency**: accept $i \to j$ only if $j$'s nearest in image 1 is also $i$.

Act 2 matches between the test image and a second view, rotated 5° and shifted, with more noise:

| Strategy | Matches | Correct | Wrong | Precision |
|------|------|------|------|------|
| nearest neighbour | 83 | 46 | 37 | 55 % |
| + mutual | 45 | 35 | 10 | 78 % |
| + ratio 0.8 | 43 | 30 | 13 | 70 % |
| ratio 0.8 + mutual | 33 | 27 | 6 | 82 % |
| ratio 0.6 + mutual | 17 | 15 | 2 | 88 % |

16 of the nearest neighbour's 37 wrong matches are on the checkerboard; most of the others are corners not detected in the second view, whose nearest neighbour is then some other corner. The filters trade matches for precision, and **some wrong matches always survive**. A robot's camera sees repeated windows, floor tiles and shelves full of identical boxes. The geometry of the next sections has to catch what descriptors can't.

## 3. Epipolar geometry

Two cameras see the same point $X$. Use normalized coordinates (Lesson 12.1: $x = K^{-1} (u, v, 1)^\top$, distortion removed), and write the second camera's frame in terms of the first: $X_2 = R X_1 + t$.

The point $X_1$, the first camera's centre, and the second camera's centre lie in one plane, the **epipolar plane**. In camera 2's frame, the three vectors $X_2$, $t$ and $R X_1$ are coplanar, so their triple product vanishes: $X_2 \cdot (t \times R X_1) = 0$. Divide by the depths, which are unknown but positive, and with $[t]_\times$ the cross-product matrix:

$$
x_2^\top E\, x_1 = 0, \qquad E = [t]_\times R
$$

This is the **epipolar constraint**, and $E$ is the **essential matrix**. Given $x_1$, the point in image 2 must lie on the line $E x_1$: the **epipolar line**. Every epipolar line passes through the **epipole**, the image of the other camera's centre. Driving straight ahead, the epipole is the point the camera is heading towards, and features stream away from it.

$E$ has 5 degrees of freedom: 3 for $R$, and 2 for $t$, whose length cancels from the equation. Its singular values are $(\sigma, \sigma, 0)$.

**The eight-point algorithm.** The constraint is linear in $E$'s nine entries, $(x_2 \otimes x_1)^\top e = 0$ with homogeneous $x$'s. As with the DLT in Lesson 12.2, stack one row per match, Hartley-normalize, and take the SVD's null vector. Then force rank 2 by zeroing the smallest singular value. Eight matches give a solution (up to scale), and more give a least-squares fit. The five-point algorithm, used in practice, needs only 5 and imposes $E$'s structure exactly.

**How wrong is a match?** $x_2^\top E x_1$ is an algebraic number, not a distance. The **Sampson distance** approximates how far the two points must move, in the image, to satisfy the constraint:

$$
d = \frac{\lvert x_2^\top E x_1 \rvert}{\sqrt{(E x_1)_1^2 + (E x_1)_2^2 + (E^\top x_2)_1^2 + (E^\top x_2)_2^2}}
$$

in normalized units; multiply by $f$ for pixels.

## 4. RANSAC

A least-squares fit lets every match pull, and a wrong match pulls hard. **RANSAC** (random sample consensus) turns the problem around:

1. pick 8 matches at random and fit $E$ to them;
2. count the matches it explains, the **inliers**, with a Sampson distance below a threshold (1.5 px here);
3. repeat, and keep the $E$ with the most inliers;
4. refit to all of its inliers.

It works if at least one sample is all inliers. With a fraction $w$ of inliers, a sample of $s$ is clean with probability $w^s$. For confidence $p$ that at least one of $N$ samples is clean:

$$
N = \frac{\log(1 - p)}{\log(1 - w^s)}
$$

With $p = 0.99$ and 8-point samples: 9 samples at 10 % outliers, 78 at 30 %, 1177 at 50 %, 70 188 at 70 %. The five-point algorithm needs 146 at 50 %. That is why minimal solvers matter.

Act 3 takes two views across a furnished room: the second camera 0.5 m to the left, turned 4°. There are 536 matches, with 0.5 px of noise and $f = 400$ px, and a growing share of them replaced by wrong ones:

| Wrong matches | All matches, eight-point: rotation error | translation direction | RANSAC (200 samples), refined: rotation error | translation direction | Wrong matches caught | Samples needed (99 %) |
|------|------|------|------|------|------|------|
| 0 % | 0.24° | 0.4° | 0.25° | 0.6° | | 1 |
| 10 % | 145° | 37° | 0.09° | 0.4° | 96 % | 9 |
| 30 % | 164° | 22° | 0.08° | 0.4° | 98 % | 78 |
| 50 % | 127° | 36° | 2.8° | 69° | 97 % | 1177 |
| 70 % | 157° | 70° | 2.6° | 67° | 99 % | 70 188 |

Ten percent of wrong matches is enough to wreck the least-squares fit completely. RANSAC gets the pose right while 200 samples are more than the formula asks for, and fails once they aren't. A few wrong matches always get through: one that happens to land near its epipolar line passes the threshold, about 2–4 per pair here.

**Refining.** The eight-point fit minimizes an algebraic error. As calibration did, the final estimate minimizes distances in the image: Levenberg–Marquardt over the 5 degrees of freedom of $(R, t)$, on the Sampson distances of the inliers. It uses a **robust loss** (Cauchy, $\log(1 + (d/c)^2)$, with $c$ = 0.5 px), so a wrong match that slipped past the threshold pulls far less than a good one. It also re-selects the inliers with the refined model. With 0.5 px of noise the rotation comes out to about 0.1°.

## 5. From $E$ to motion

**Four answers.** Write the SVD $E = U \operatorname{diag}(1, 1, 0) V^\top$ (with $\det U = \det V = +1$) and $W$ a 90° rotation about $z$. Then

$$
R \in \{U W V^\top,\; U W^\top V^\top\}, \qquad t = \pm u_3
$$

where $u_3$ is $U$'s last column. That gives four poses, all with the same $E$. Act 4:

| Candidate | Points in front of both cameras | Rotation off by | $t$ off by |
|------|------|------|------|
| 1 | 0 of 536 | 0.3° | 178° |
| 2 | **536** of 536 | 0.3° | 2.4° |
| 3 | 0 | 179.7° | 178° |
| 4 | 0 | 179.7° | 2.4° |

The wrong ones are the true pose with the translation reversed, or with the second camera turned 180° about the baseline. Both put the points behind a camera. **Triangulate** the matches for each candidate and keep the one with the points in front of both cameras (the **cheirality** test).

**Triangulation.** With $P_1 = [I \mid 0]$ and $P_2 = [R \mid t]$, each camera gives two linear equations in the homogeneous point, $x\, p_3^\top \tilde X - p_1^\top \tilde X = 0$ and $y\, p_3^\top \tilde X - p_2^\top \tilde X = 0$, just like the DLT. Four equations, four unknowns up to scale: the SVD again.

**The baseline.** The translation is measured by **parallax**: near points shift more than far ones. Shrink the distance between the cameras (sideways, the same 4° turn, 25 trials):

| Baseline | Rotation error | Translation direction error |
|------|------|------|
| 50 cm | 0.07° | 0.5° |
| 20 cm | 0.08° | 0.6° |
| 5 cm | 0.05° | 2.6° |
| 1 cm | 0.08° | 29° |
| 0 | 0.02° | undefined |

The rotation is fine at any baseline. The translation needs the camera to have moved. A pure rotation has no epipolar geometry at all: every point's shift is explained by the turn, and $t$ is noise. VO therefore uses pairs of **keyframes** far enough apart, and checks before trusting a pair.

**Scale.** Act 5 scales the whole room, and the camera's motion, by 2. Every pixel stays exactly the same. Images measure angles, and a world twice as big seen from twice as far gives the same angles. So $E$ gives the translation only as a **direction**, and triangulated points come out in units of the (unknown) baseline. The length has to come from somewhere else: wheel odometry, an IMU, an object of known size, the camera's known height above the floor, or a second camera a known distance away (**stereo**, Lesson 12.4).

## 6. Visual odometry

Chain it. Frame $k$ to frame $k+1$ gives $(R_k, t_k)$ with $t_k$ a unit vector. Multiply it by a step length $s_k$ and compose: camera $k+1$'s orientation and centre in the world are

$$
R_{w,k+1} = R_{w,k}\, R_k^\top, \qquad c_{k+1} = c_k - R_{w,k}\, R_k^\top\, s_k\, t_k
$$

Act 6 drives a robot around a 29.4 m loop in a furnished room, a frame every 0.25 m, with a forward-looking camera 0.4 m above the floor. Each pair has about 630 matches, 20 % of them wrong, with 0.5 px of noise. Each pair goes through RANSAC and the refinement. For forward motion the refinement also starts from the previous step's motion (a constant-velocity model), because the eight-point estimate is unreliable when the epipole is in the middle of the image. The step length comes from one of three sources:

| Scale from | Final position error | of the distance | Final heading error | Step-length ratio at the end |
|------|------|------|------|------|
| the true step length | 0.27 m | 0.9 % | 2.0° | 1.000 |
| wheel odometry (3 % noise, 1 % bias) | 0.56 m | 1.9 % | 3.1° | 0.978 |
| the images alone | 1.76 m | 6.0 % | 2.0° | 1.218 |

Per step, the rotation is off by 0.09° (median) and the translation direction by 2.2°. Small errors, but **each one is built into every later pose**: VO drifts, just like wheel odometry in Lesson 8.2. A rotation error is the worst kind: it turns everything after it.

**From images alone**, the scale must be handed on from step to step. A point seen in frames $k-1$, $k$ and $k+1$ has a depth in frame $k$ from the pair before (at that pair's scale) and one from the pair after (with a unit baseline). Their ratio is the new step's length. Each hand-over adds a little error, and the scale wanders: by the end of the loop, 22 % too long. This is **scale drift**, the special weakness of monocular VO. With seeds 2 and 3 the final errors are 0.72 m and 0.86 m from images alone, against 0.30 m and 0.23 m with the true scale.

No amount of care stops the drift: VO only ever compares nearby frames. To correct it, the robot must **recognise a place it has seen before** and use that to pull the whole trajectory back into line. That is SLAM: loop closure and pose-graph optimization, Lesson 10.4.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the Feature & VO Lab](tool.html) (works on the course website). **Corners**: drag a probe over an image and see the structure tensor's ellipse and the Harris response; change $k$, the window and the threshold, and watch corners appear and edges fade. **Epipolar**: two views of a room, matches with outliers; click a point to see its epipolar line, and run RANSAC sample by sample. **Odometry**: drive the loop and watch VO drift with each scale source.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Estimating $E$ from pixel coordinates | Nonsense poses | Use normalized coordinates, $K^{-1}$ and undistorted; or estimate the fundamental matrix $F = K^{-\top} E K^{-1}$ |
| Least squares on all the matches | Wild poses whenever a few matches are wrong | RANSAC, then refine on the inliers with a robust loss |
| Too few RANSAC samples for the outlier rate | Occasional wrong poses, worse in repetitive scenes | Compute $N$ from the outlier rate; adapt it as the best inlier count improves |
| Treating $t$ from $E$ as metres | A trajectory of the wrong size, or a scale that wanders | Take the scale from odometry, an IMU, stereo or a known height |
| Using frames too close together | Translation direction jumping around | Wait for enough parallax (keyframes) |
| A scene that is mostly one plane (a wall, the floor) | Unstable $E$, flipping between solutions | Detect it (a homography fits as well) and handle it separately |
| Forgetting the cheirality check | A pose behind the camera or turned 180° | Triangulate, and keep the candidate with points in front of both cameras |
| Harris without non-maximum suppression | Clusters of "corners" around each true one | Keep only local maxima |

---

## Check your understanding

<details>
<summary>1. Why is a corner a better feature than a point on an edge?</summary>

A window on an edge can slide along the edge without changing, so its position along the edge can't be found: the structure tensor has one small eigenvalue. At a corner, moving the window in any direction changes it, both eigenvalues are large, and the position is fixed in both directions. (This is the aperture problem.)

</details>

<details>
<summary>2. With 40 % wrong matches, how many RANSAC samples does the eight-point algorithm need for 99 % confidence? The five-point?</summary>

$w = 0.6$. Eight-point: $\log(0.01) / \log(1 - 0.6^8) = -4.605 / \log(0.9832) = 272$. Five-point: $\log(0.01) / \log(1 - 0.6^5) = -4.605 / \log(0.9222) = 57$. The smaller the sample, the more likely it is clean.

</details>

<details>
<summary>3. A robot's camera turns on the spot. What does the eight-point algorithm return, and what should VO do?</summary>

With no translation, $E = [t]_\times R$ is zero: every match is explained by the rotation alone, and fitting $E$ fits noise. The rotation can still be estimated (from a homography, $H = K R K^{-1}$, or from the matches directly), but not a translation. VO should detect the lack of parallax and either estimate only the rotation or wait for a keyframe with enough baseline.

</details>

<details>
<summary>4. Why can't a single camera measure how far it moved, but a stereo pair can?</summary>

Scaling the world and the motion together leaves every image unchanged (act 5), so no image measurement can tell them apart. A stereo pair has two cameras a known distance apart: that baseline is measured once, in metres, and fixes the scale of everything it triangulates.

</details>

<details>
<summary>5. VO with the true scale drifted 0.27 m around a 29 m loop. Where did the error come from?</summary>

From the small per-step errors in rotation (about 0.1°) and translation direction (about 2°), caused by pixel noise and the few wrong matches RANSAC couldn't reject. Each is composed into every later pose. A rotation error is the worst: an error of $\delta$ in heading turns all the remaining distance $D$ by $\delta$, adding about $\delta D$ of position error.

</details>

---

## Your turn

### 1. Run the simulation
```bash
python modules/12-perception/03-features-vo/sim/vo_sim.py
```

It prints all six acts (about a minute) and animates act 6:

- the room from above, with the true path and the three VO estimates as the robot drives
- the camera's view, with each match's track between frames: inliers green, wrong matches rejected by RANSAC red
- the position error against the distance driven

Try:

```bash
# just the numbers
python modules/12-perception/03-features-vo/sim/vo_sim.py --headless

# another room and other noise
python modules/12-perception/03-features-vo/sim/vo_sim.py --seed 2

# save the animation
python modules/12-perception/03-features-vo/sim/vo_sim.py --save vo.gif
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/12-perception/03-features-vo
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `image_gradients` | Sobel $I_x$, $I_y$ |
| 2 | `structure_tensor` | Gaussian-weighted $S$ |
| 3 | `harris_response` | $R = \det S - k (\operatorname{tr} S)^2$ |
| 4 | `detect_corners` | Non-maximum suppression |
| 5 | `match_descriptors` | Nearest neighbour, ratio test, mutual |
| 6 | `eight_point` | $E$ from 8 or more matches |
| 7 | `sampson_distance` | A match's geometric error |
| 8 | `ransac_iterations` | Samples needed |
| 9 | `ransac_essential` | Robust $E$ |
| 10 | `decompose_essential` | The four $(R, t)$ |
| 11 | `triangulate` | Linear triangulation |
| 12 | `recover_pose` | The cheirality test |
| 13 | `chain_poses` | Visual odometry |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- C. Harris and M. Stephens, "A combined corner and edge detector", *Alvey Vision Conference*, 1988.
- D. Lowe, "Distinctive image features from scale-invariant keypoints", *International Journal of Computer Vision*, 60(2), 2004.
- M. Fischler and R. Bolles, "Random sample consensus", *Communications of the ACM*, 24(6), 1981.
- D. Scaramuzza and F. Fraundorfer, "Visual odometry: Part I and Part II", *IEEE Robotics & Automation Magazine*, 2011–2012.
- R. Hartley and A. Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed., Cambridge University Press, 2004, chapters 9–12.
- D. Nistér, "An efficient solution to the five-point relative pose problem", *IEEE TPAMI*, 26(6), 2004.

**Previous:** [12.2 Camera calibration](../02-camera-calibration/) · **Next:** [12.4 Depth sensing and point clouds](../04-depth-point-clouds/)
