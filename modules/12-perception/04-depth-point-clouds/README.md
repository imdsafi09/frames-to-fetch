# 12.4 Depth sensing and point clouds

Lesson 12.3 ended on what one camera cannot do. Each pixel is a ray, and nothing in a single image says how far along the ray the surface is. Two images from a moving camera give depth only up to an unknown scale. A robot that grasps, avoids obstacles or steps over a kerb needs metres.

This lesson covers the three ways robots measure depth directly. A **stereo pair** triangulates with two cameras a known distance apart. A **structured-light camera** triangulates against a pattern it projects itself. A **time-of-flight camera** times the light. All three produce a **depth image**, and the rest of the lesson works on that: turn it into a **point cloud**, thin it out, estimate surface normals, pull out the floor and the walls, find the objects, and align two clouds.

> **Learning objectives.** By the end of this lesson you can:
> - derive $Z = fB/d$ for a rectified stereo pair, and why depth error grows as $Z^2$
> - compute disparity by block matching, refine it to sub-pixel, and reject bad matches with the left-right check
> - explain how structured light and time of flight measure depth, and unwrap a time-of-flight phase with two frequencies
> - back-project a depth image to a point cloud, and downsample it with a voxel grid
> - estimate surface normals by PCA, and choose the neighbourhood size
> - segment a scene with RANSAC planes and Euclidean clustering
> - align two clouds with point-to-plane ICP in 3D, and recognize when the scene can't pin down the motion

---

## 1. Depth from two cameras

Put two identical cameras side by side, a **baseline** $B$ apart, looking the same way. Calibrate them (Lesson 12.2), then **rectify** the images: warp them so the two image planes coincide and the rows line up. After that, a point that appears on row $v$ of the left image appears on the same row of the right one. Finding its match becomes a search along one line.

A point at $(X, Y, Z)$ in the left camera's frame is at $X - B$ in the right camera's frame, so

$$
u_L = f\frac{X}{Z} + c_x, \qquad u_R = f\frac{X - B}{Z} + c_x, \qquad d = u_L - u_R = \frac{fB}{Z}.
$$

The **disparity** $d$ is how far the point shifts between the two images. Depth is its inverse:

$$
Z = \frac{fB}{d}.
$$

Near points shift a lot, far points hardly at all. That shape is what limits stereo. Matching finds $d$ to some fraction of a pixel, $\sigma_d$, and to first order

$$
\sigma_Z = \left|\frac{\partial Z}{\partial d}\right| \sigma_d = \frac{fB}{d^2}\sigma_d = \frac{Z^2}{fB}\,\sigma_d.
$$

The depth error grows with the **square** of the distance. The simulation checks this for $f = 400$ px, $B = 12$ cm and $\sigma_d = 0.25$ px (good sub-pixel matching), with 10 000 noisy disparities per depth:

| Depth | Disparity | $\sigma_Z$, model | $\sigma_Z$, measured | As a share of depth |
|---|---|---|---|---|
| 0.5 m | 96.0 px | 0.13 cm | 0.13 cm | 0.26 % |
| 1 m | 48.0 px | 0.52 cm | 0.52 cm | 0.52 % |
| 2 m | 24.0 px | 2.08 cm | 2.08 cm | 1.04 % |
| 4 m | 12.0 px | 8.33 cm | 8.48 cm | 2.08 % |
| 8 m | 6.0 px | 33.3 cm | 33.6 cm | 4.17 % |
| 16 m | 3.0 px | 133 cm | 137 cm | 8.33 % |

Twice the distance gives four times the error. Far away the disparity is only a few pixels, and the measured spread grows faster than the model, because $1/d$ is no longer close to linear over $\pm\sigma_d$. The only remedies are a longer baseline or a longer focal length, and both cost something. A wider baseline makes the two views more different, so matching gets harder and close objects fall out of one view. A longer lens narrows the field of view.

Stereo also fixes the problem 12.3 ended with. Depths from one stereo frame are in metres, so stereo visual odometry has no scale drift.

## 2. Finding the disparity: block matching

For each pixel in the left image, take a small **window** around it. Slide the window along the same row of the right image, over disparities $0 \dots d_{\max}$, and score each position by the mean absolute difference (SAD):

$$
C(u, v, d) = \frac{1}{w^2}\sum_{(i,j) \in \text{window}} \bigl| I_L(u+i, v+j) - I_R(u+i-d, v+j) \bigr|.
$$

Keep the $d$ with the lowest cost ("winner takes all"). That gives whole pixels. To get the 0.25 px the table above assumed, fit a parabola through the costs at $d-1$, $d$ and $d+1$, and take its minimum:

$$
\hat d = d + \frac{C_{d-1} - C_{d+1}}{2\,(C_{d-1} - 2C_d + C_{d+1})}.
$$

Two things go wrong. A **textureless** patch looks the same at every disparity, so its cost curve is flat and the minimum is decided by noise. An **occluded** pixel, one that the right camera can't see because something nearer is in the way, has no correct match at all. The **left-right check** catches most of both. Match the right image against the left too, and keep a left pixel only if the two answers agree to within a pixel.

The simulation renders a room: a textured floor and wall, a blank poster on the wall, two boxes and a ball. The stereo pair is 320 × 240, with disparities 9.4–23.5 px and 667 pixels occluded in the right image. "Bad" means more than 1 px wrong:

| Window | Bad, overall | On the blank poster | Within 4 px of a depth edge | Textured surfaces: bad | RMS of the good ones |
|---|---|---|---|---|---|
| 3 × 3 | 20.2 % | 91.5 % | 26.5 % | 13.3 % | 0.326 px |
| 7 × 7 | 7.8 % | 79.8 % | 17.9 % | 0.4 % | 0.183 px |
| 15 × 15 | 6.4 % | 59.3 % | 21.3 % | 0.3 % | 0.161 px |

The window size is a trade-off. A 3 × 3 window holds too little texture to be sure, and noise picks the wrong disparity on 13 % of textured pixels. A 15 × 15 window is accurate on smooth surfaces, but near a depth edge it straddles the near object and the wall behind. The near object's stronger texture wins, and its disparity bleeds outwards: errors near the edges rise from 17.9 % to 21.3 %. This is called **foreground fattening**. The blank poster is mostly wrong at every size.

The left-right check (7 × 7) rejects 6.0 % of the pixels. Those include 67 % of the bad ones and 81 % of the occluded ones, and the bad share falls from 7.8 % to 2.8 %. On the poster, though, 43 % of pixels still pass: a blank patch matches anything, in both directions, and the two answers can agree by chance. No check can recover depth where the image carries no information.

Real stereo systems add a smoothness term that prefers neighbouring pixels to have similar disparities. Semi-global matching (SGM) is the standard, and learned matchers are common now. Both change how the cost is aggregated; the geometry stays $Z = fB/d$.

## 3. Depth cameras: structured light and time of flight

**Structured light** replaces one of the two cameras with a projector. It shines a known pattern of infrared dots or stripes. The camera sees the pattern shifted by an amount that depends on depth, and matches it against a stored reference. It is the same triangulation, with the same $Z^2$ error, but now every surface has texture, including the blank poster. Two things defeat it: sunlight, which drowns the projected pattern, and range, since the dots spread and fade with distance. A typical camera of this kind has a random error of about $1.5\ \text{mm} \times Z^2$ (in metres), so about 4 cm at 5 m. The simulation's depth camera uses that model.

**Time of flight** (ToF) measures how long light takes to come back. Light travels 30 cm per nanosecond, so instead of timing a single pulse, most ToF cameras modulate their light at a frequency $f_\text{mod}$ and measure the **phase** $\varphi$ of what returns. The light goes out and back, a path of $2d$, so

$$
\varphi = \frac{4\pi f_\text{mod}\, d}{c} \pmod{2\pi}, \qquad d = \frac{c\,\varphi}{4\pi f_\text{mod}}.
$$

The phase wraps every $2\pi$, so distances repeat every $c/(2 f_\text{mod})$, the **unambiguous range**. A higher frequency gives finer precision but a shorter range:

| $f_\text{mod}$ | Unambiguous range | Error for a 0.01 rad phase error |
|---|---|---|
| 10 MHz | 15.0 m | 23.9 mm |
| 20 MHz | 7.49 m | 11.9 mm |
| 80 MHz | 1.87 m | 3.0 mm |

The fix is to measure at **two frequencies**. Each wraps at a different distance, and only the true distance agrees with both readings. Try every number of wraps of one reading and keep the one the other reading agrees with. With 20 and 16 MHz:

| True distance | 20 MHz alone | 16 MHz alone | Both, unwrapped |
|---|---|---|---|
| 2.0 m | 1.99 m | 2.02 m | 2.00 m |
| 6.0 m | 5.99 m | 5.97 m | 5.98 m |
| 9.0 m | 1.50 m | 9.00 m | 9.00 m |
| 14.0 m | 6.48 m | 4.64 m | 13.99 m |
| 30.0 m | 0.03 m | 1.92 m | 30.02 m |

Together they are unambiguous out to $c/(2 \times 4\ \text{MHz}) = 37.5$ m, the range of their difference frequency. ToF needs no texture and no baseline, and its error grows only slowly with distance, but it has its own faults. Light that bounces off a second surface before returning (**multipath**) reads too long. Pixels that straddle an edge average two distances, which produces **flying pixels** floating in mid-air. Lidar is time of flight with a scanned beam instead of a floodlit image.

## 4. From a depth image to a point cloud

A depth image stores, for each pixel, the depth $Z$ along the camera's axis (not the distance along the ray). Lesson 12.1's projection runs backwards:

$$
\mathbf{P} = Z\, K^{-1} \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = \begin{bmatrix} Z\,(u - c_x)/f_x \\ Z\,(v - c_y)/f_y \\ Z \end{bmatrix}.
$$

Do that for every valid pixel and you have a **point cloud**: an $N \times 3$ array of points in the camera frame, which one rigid transform moves into the world.

The simulation's depth camera is 320 × 240 pixels with $f = 280$ px. It sits 1.2 m up, tilted 25° down, with the $1.5\ \text{mm} \times Z^2$ noise and a 6 m range. Cropped to 2 m either side, its image becomes 71 452 points. That is more than most algorithms need, and the points are dense near the camera and sparse far away. **Voxel downsampling** fixes both: divide space into cubes and replace the points in each cube by their centroid.

| Voxel | Points |
|---|---|
| 1 cm | 59 136 |
| 2 cm | 34 195 |
| 4 cm | 13 381 |
| 8 cm | 3 407 |

Near the camera a 4 cm cube holds many pixels, and averaging them also cuts the noise. Far away a cube holds one pixel or none. Each step takes about 0.1 s in NumPy, and everything after it gets cheaper. The rest of the lesson uses 5 cm voxels: 8 962 points.

## 5. Surface normals

A point on its own has no orientation, but a point together with its neighbours does. Take the $k$ nearest neighbours, centre them on their mean $\bar{\mathbf{p}}$, and form their covariance

$$
C = \frac{1}{k}\sum_{i=1}^{k} (\mathbf{p}_i - \bar{\mathbf{p}})(\mathbf{p}_i - \bar{\mathbf{p}})^\top.
$$

On a surface the neighbours spread out in two directions and hardly at all in the third. The **normal** is the eigenvector of $C$ with the smallest eigenvalue. Its sign is arbitrary, since $-\mathbf{n}$ is an eigenvector too, so flip it to face the sensor: $\mathbf{n} \cdot (\mathbf{s} - \mathbf{p}) \geq 0$ for a sensor at $\mathbf{s}$. The ratio $\lambda_0 / (\lambda_0 + \lambda_1 + \lambda_2)$ measures how far the neighbourhood is from flat. It is near zero on a plane and larger on edges and corners.

The neighbourhood size $k$ is the same trade-off as the stereo window. Here is the angle between the estimated and true floor normals (median):

| $k$ | Noise as above | 3 × the noise | Floor points within 8 cm of an object |
|---|---|---|---|
| 5 | 4.72° | 29.6° | 3.72° |
| 10 | 1.83° | 11.7° | 8.30° |
| 30 | 0.78° | 3.68° | 14.5° |

More neighbours average the noise away. But they also reach further, and next to a box they take in points from its side, so the normal tilts towards it. Pick $k$ from the noise you have and the smallest feature you care about.

## 6. Segmentation: planes, then objects

Indoors, most points lie on a few planes: the floor, the walls, a table top. Remove those, and what is left falls apart into objects.

**RANSAC planes.** This is Lesson 12.3's RANSAC with a 3-point sample. Take three random points, find the plane through them, count the points within a threshold of it, and repeat. Keep the plane with the most points, then refit it to all of them by least squares: the normal is the smallest singular vector of the centred inliers. The floor is 41 % of the points, so a random sample lies entirely on it with probability $0.41^3 = 0.069$. Then $\log(0.01)/\log(1 - 0.069) = 65$ samples find it with 99 % confidence; the simulation uses 200.

The threshold must cover the sensor's noise **at the plane's distance**. At the wall, 5 m away, the noise is $1.5 \times 5^2 = 38$ mm. With a 2 cm threshold, the second plane took less than half of the wall (1 418 points), and the rest was left behind as one large "object". With 5 cm:

- **first plane:** 3 667 points, normal $(0.001, -0.002, 1.000)$ in the world. That is the floor; 91.6 % of its points are floor, and the rest are the bottom few centimetres of the objects.
- **second plane:** 3 161 points, normal $(-0.004, -1.000, -0.005)$. That is the wall, facing the camera.

**Euclidean clustering.** Join two leftover points if they are within a radius $r$ of each other, and take the connected groups. It is a flood fill on the "near" graph. With $r = 6$ cm and at least 20 points per cluster:

| Cluster | Points | Is | Centre found (x, y) | True centre | Top found | True top |
|---|---|---|---|---|---|---|
| 1 | 604 | the 0.9 m box | (0.58, 3.09) m | (0.65, 3.20) m | 0.90 m | 0.90 m |
| 2 | 590 | the 0.6 m box | (−0.50, 2.16) m | (−0.60, 2.25) m | 0.60 m | 0.60 m |
| 3 | 207 | the ball | (0.09, 2.47) m | (0.10, 2.60) m | 0.49 m | 0.50 m |

The heights are right to a centimetre, because the camera sees the tops. The centres are all about 13 cm too close to the camera, because it sees only the near faces: a point cloud from one viewpoint is a **shell**, not a solid. The radius must be larger than the gaps between points on one object (about the voxel size, more far away) and smaller than the gaps between objects. With a larger radius, the ball and the box beside it merge into one cluster.

## 7. Aligning two clouds: ICP in 3D

Lesson 10.2 aligned 2D lidar scans with ICP. The algorithm in 3D is the same: pair each point with its nearest neighbour in the other cloud, solve for the motion, and repeat. With **known pairs** the best rotation is closed form. Centre both sets, take the SVD of their cross-covariance $H = U S V^\top$, and set $R = V\,\mathrm{diag}(1, 1, \det(VU^\top))\,U^\top$ (the Kabsch algorithm). The middle factor keeps $R$ a rotation, not a reflection.

**Point-to-plane** ICP converges much faster, as in 10.2. It minimizes the distance from each moved point to the tangent plane at its partner,

$$
\min_{R,\,\mathbf{t}} \sum_i \bigl(\mathbf{n}_i \cdot (R\mathbf{p}_i + \mathbf{t} - \mathbf{q}_i)\bigr)^2.
$$

For a small rotation $R \approx I + [\boldsymbol\omega]_\times$, the residual is linear in $(\boldsymbol\omega, \mathbf{t})$, because $(\boldsymbol\omega \times \mathbf{p}) \cdot \mathbf{n} = \boldsymbol\omega \cdot (\mathbf{p} \times \mathbf{n})$:

$$
\mathbf{n}_i \cdot (\mathbf{p}_i - \mathbf{q}_i) + \begin{bmatrix} (\mathbf{p}_i \times \mathbf{n}_i)^\top & \mathbf{n}_i^\top \end{bmatrix} \begin{bmatrix} \boldsymbol\omega \\ \mathbf{t} \end{bmatrix}.
$$

Each pair gives one row of a 6-unknown least-squares problem. Solve it, apply the small rotation, and repeat.

In the simulation the robot drives 0.25 m forward and turns 8° left between two depth images. The second cloud (1 877 points at 10 cm voxels) is aligned to the first (8 962 points), with pairs farther than 15 cm dropped:

| Start from | Iterations | Rotation error | Translation error | Final RMS |
|---|---|---|---|---|
| No motion (identity) | 44 | 0.107° | 3.2 mm | 11.9 mm |
| Wheel odometry (2 cm, 1° off) | 28 | 0.107° | 3.2 mm | 11.9 mm |
| A guess 35° off | 21 | 43.5° | 689 mm | 40.4 mm |
| The floor alone, from no motion | 60 | 5.83° | 206 mm | 7.3 mm |

From a good start, ICP finds the motion to a tenth of a degree and a few millimetres, even though single points are noisy by centimetres. The final RMS is the noise, not the error. From a start 35° off, the nearest neighbours are the wrong ones and ICP converges confidently to the wrong answer. A good first guess, from wheels, an IMU or feature matching, is part of the method.

The last row is the 3D version of 10.2's corridor. On the floor alone, the height came out 1.4 mm off and the tilt 0.04° off, but the motion along the floor was 206 mm off and the turn 5.8° off, and ICP never settled (it used all 60 iterations). Sliding or turning over a flat floor changes no point-to-plane distance. A plane fixes 3 of the 6 degrees of freedom (height, roll and pitch); the boxes, the ball and the wall fix the rest. A robot looking at a bare floor, or down a featureless corridor, needs another sensor for the directions its scene can't see.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the Depth Lab](tool.html) (works on the course website). **Stereo**: two cameras from above. Drag a point and see its disparity, the ±2σ depth range where the cameras' uncertainty wedges cross, and the depths a whole-pixel disparity can express; change the baseline, the focal length and the matching error. **Matching**: block matching on a rendered stereo pair. Click a pixel for its window and cost curve; change the window, the texture and the noise; turn the left-right check on and off. **Cloud**: a depth camera's point cloud in 3D, with voxel size, noise, RANSAC threshold and clustering radius, and its normals.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Block matching on unrectified images | Hardly any good matches | Rectify first (calibrate both cameras and their relative pose), so matches lie on the same row |
| Treating far stereo depths as accurate as near ones | Walls that ripple, objects that wobble from frame to frame | Use $\sigma_Z = Z^2 \sigma_d / (fB)$; cap the range or weight points by it |
| Confusing depth with range | Planes come out curved | A depth image stores $Z$; a lidar or some ToF APIs give the distance along the ray, $\lVert \mathbf{P} \rVert$ |
| Trusting disparities on blank surfaces | Random depths on white walls | Left-right check, a texture or confidence threshold, or a camera that projects its own pattern |
| A one-frequency ToF camera beyond its unambiguous range | A far wall reported close up | Two frequencies, or a range limit |
| One RANSAC threshold for near and far | Far planes fall apart into "objects" | Set the threshold from the noise at the plane's distance |
| Normals with too many neighbours | Rounded edges, tilted normals beside objects | Choose $k$ (or a radius) from the noise and the smallest feature |
| ICP from no initial guess | Converges to a wrong pose, confidently | Start from odometry or feature matches; check the residual and the alignment Hessian |
| Expecting ICP to fix the motion along a plane | Drift sideways over a floor or along a corridor | Add structure or another sensor for the directions the scene doesn't constrain |

---

## Check your understanding

<details>
<summary>1. A stereo camera has f = 700 px and B = 6 cm, and matches to σ_d = 0.2 px. Out to what depth is the error under 1 %?</summary>

$\sigma_Z / Z = Z\,\sigma_d / (fB) \le 0.01$, so $Z \le 0.01 \times 700 \times 0.06 / 0.2 = 2.1$ m. That is why small stereo cameras are used at arm's length, and why outdoor stereo rigs have baselines of 30 cm or more.

</details>

<details>
<summary>2. Why does block matching fail on a white wall, and how do depth cameras get around it?</summary>

Every window on the wall looks the same, so the cost is nearly flat over all disparities and noise picks the winner. Even the left-right check passes many of them, because both directions are equally uninformed. Structured-light cameras project their own infrared texture onto the wall, and active stereo adds a projector to a stereo pair for the same reason. Time-of-flight cameras don't match anything: they time their own light, so texture doesn't matter.

</details>

<details>
<summary>3. A ToF camera modulated at 30 MHz reads 2.0 m. What could the true distance be? How does a second frequency help?</summary>

The unambiguous range is $c / (2 \times 30\ \text{MHz}) = 5.0$ m, so the true distance could be 2, 7, 12, … m. A second frequency wraps at a different range (say 25 MHz, 6.0 m: readings of 2, 1, 0, … m for those candidates). Only the true distance is consistent with both readings, out to the range of the difference frequency, here $c/(2 \times 5\ \text{MHz}) = 30$ m.

</details>

<details>
<summary>4. RANSAC finds the floor in a cloud where it is 30 % of the points. How many samples for 99 % confidence? Why does the threshold need care?</summary>

A sample is clean with probability $0.3^3 = 0.027$, so $N = \log(0.01) / \log(1 - 0.027) = 168.3$: 169 samples. The threshold must be larger than the sensor's noise at the plane's distance, or far parts of the plane are left behind as clutter. It must also be smaller than the height of anything standing on the plane that you want to keep, or the bottoms of objects (and small objects entirely) are swallowed by the floor.

</details>

<details>
<summary>5. Point-to-plane ICP on a cloud of only the floor converges to a different pose each time. Which parts of the pose are reliable?</summary>

The height above the floor, and the roll and pitch. Moving the cloud along the floor or turning it about the vertical leaves every point-to-plane distance unchanged, so the cost is flat in those three directions, and the alignment Hessian $J^\top J$ has three near-zero eigenvalues. The simulation's floor-only alignment got the height to 1.4 mm and the tilt to 0.04°, but was 206 mm and 5.8° off in the plane.

</details>

---

## Your turn

### 1. Run the simulation
```bash
python modules/12-perception/04-depth-point-clouds/sim/depth_sim.py
```

It prints all seven acts (a minute or two) and then animates:

- the left image of the stereo pair, and its disparity map after the left-right check
- the depth camera's cloud from above, with the two planes removed and the objects clustered
- point-to-plane ICP from "no motion", iteration by iteration

Try:

```bash
# just the numbers
python modules/12-perception/04-depth-point-clouds/sim/depth_sim.py --headless

# other noise
python modules/12-perception/04-depth-point-clouds/sim/depth_sim.py --seed 2

# save the animation
python modules/12-perception/04-depth-point-clouds/sim/depth_sim.py --save depth.gif
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/12-perception/04-depth-point-clouds
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `disparity_to_depth` | $Z = fB/d$ |
| 2 | `depth_std` | $\sigma_Z = Z^2 \sigma_d / (fB)$ |
| 3 | `block_match` | SAD cost volume, winner takes all |
| 4 | `subpixel_disparity` | Parabola through three costs |
| 5 | `left_right_check` | Consistency in both directions |
| 6 | `tof_distance` | Phase to distance |
| 7 | `tof_unwrap` | Two frequencies |
| 8 | `depth_to_points` | Back-projection |
| 9 | `voxel_downsample` | One centroid per cube |
| 10 | `estimate_normals` | PCA of the neighbours |
| 11 | `ransac_plane` | 3-point RANSAC and refit |
| 12 | `euclidean_clusters` | Flood fill on the "near" graph |
| 13 | `kabsch` | Best rotation from paired points |
| 14 | `icp_point_to_plane` | Linearized 3D ICP |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- D. Scharstein and R. Szeliski, "A taxonomy and evaluation of dense two-frame stereo correspondence algorithms", *International Journal of Computer Vision*, 47, 2002.
- H. Hirschmüller, "Stereo processing by semiglobal matching and mutual information", *IEEE TPAMI*, 30(2), 2008.
- K. Khoshelham and S. O. Elberink, "Accuracy and resolution of Kinect depth data for indoor mapping applications", *Sensors*, 12(2), 2012.
- M. Hansard, S. Lee, O. Choi and R. Horaud, *Time-of-Flight Cameras: Principles, Methods and Applications*, Springer, 2012.
- Y. Chen and G. Medioni, "Object modelling by registration of multiple range images", *Image and Vision Computing*, 10(3), 1992.
- R. B. Rusu and S. Cousins, "3D is here: Point Cloud Library (PCL)", *IEEE ICRA*, 2011.
- Q.-Y. Zhou, J. Park and V. Koltun, "Open3D: A modern library for 3D data processing", arXiv:1801.09847, 2018.

**Previous:** [12.3 Features, matching and visual odometry](../03-features-vo/) · **Next:** [13.1 Model Predictive Control](../../13-advanced-control/01-mpc/)
