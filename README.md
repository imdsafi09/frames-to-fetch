# Frames to Fetch

![A robot beside a table in a two-room flat, its arm on a red object, with its route from a coordinate frame at the dock drawn on the map it built](assets/img/banner.png)

An open robotics course that starts with one coordinate frame and ends with a robot that maps a flat it has never seen, plans its way and reaches for an object with its arm. Each of the 58 lessons has three parts:

1. **Theory**: derivations written for engineering students. Linear algebra and calculus are assumed.
2. **Interactive tools**: animated explainers in the browser. Drag a frame, tune a controller, watch a planner grow, and see the idea instead of only reading it.
3. **Simulation & exercises**: Python code that applies the idea to a robot task, plus exercises that `pytest` checks automatically.

🌐 **Course website:** [imdsafi09.github.io/frames-to-fetch](https://imdsafi09.github.io/frames-to-fetch/)

📚 **Full syllabus:** [SYLLABUS.md](SYLLABUS.md)

---

## Course map

| Part | Modules |
|------|---------|
| **I. Foundations** | 0 Orientation · 1 Spatial representations · 2 Forward kinematics · 3 Inverse kinematics · 4 Velocity kinematics & statics |
| **II. Dynamics & Control** | 5 Dynamics · 6 Control · 7 Trajectory generation |
| **III. Mobile Robots & Autonomy** | 8 Mobile kinematics · 9 State estimation · 10 Mapping & SLAM · 11 Motion planning · 12 Perception |
| **IV. Advanced** | 13 MPC & learning · 14 ROS 2 in practice · 15 Capstone |

### Available now
- [0.1 What a robot is: sense, plan, act](modules/00-orientation/01-sense-plan-act/)
- [0.2 Toolchain setup](modules/00-orientation/02-toolchain/)
- [0.3 Numerical Python for robotics](modules/00-orientation/03-numerical-python/)
- [1.1 Coordinate frames and 2D rigid transforms](modules/01-spatial-math/01-2d-transforms/)
- [1.2 Rotations in 3D: rotation matrices and SO(3)](modules/01-spatial-math/02-3d-rotations/)
- [1.3 Euler angles, gimbal lock, axis-angle](modules/01-spatial-math/03-euler-angles/)
- [1.4 Quaternions](modules/01-spatial-math/04-quaternions/)
- [1.5 Homogeneous transforms in 3D and SE(3)](modules/01-spatial-math/05-se3/)
- [2.1 Joints, links and degrees of freedom](modules/02-forward-kinematics/01-dof/)
- [2.2 Planar serial arms](modules/02-forward-kinematics/02-planar-arms/)
- [2.3 Denavit–Hartenberg parameters](modules/02-forward-kinematics/03-dh-parameters/)
- [2.4 Product of exponentials](modules/02-forward-kinematics/04-product-of-exponentials/)
- [3.1 Analytic IK of a 2-link arm](modules/03-inverse-kinematics/01-analytic-ik/)
- [3.2 Numerical IK: Newton–Raphson](modules/03-inverse-kinematics/02-newton-raphson/)
- [3.3 Damped least squares and redundancy](modules/03-inverse-kinematics/03-damped-least-squares/)
- [4.1 The manipulator Jacobian](modules/04-velocity-kinematics/01-manipulator-jacobian/)
- [4.2 Singularities and the manipulability ellipse](modules/04-velocity-kinematics/02-singularities/)
- [4.3 Statics: mapping forces to joint torques](modules/04-velocity-kinematics/03-statics/)
- [5.1 Rigid-body dynamics refresher: mass, inertia, Newton–Euler](modules/05-dynamics/01-rigid-body-dynamics/)
- [5.2 Lagrangian dynamics of a pendulum and a 2-link arm](modules/05-dynamics/02-lagrangian-dynamics/)
- [5.3 Numerical integration: Euler, semi-implicit Euler, RK4, energy drift](modules/05-dynamics/03-numerical-integration/)
- [5.4 Physics engines: PyBullet / MuJoCo basics](modules/05-dynamics/04-physics-engines/)
- [6.1 Feedback and PID](modules/06-control/01-feedback-pid/)
- [6.2 State space, stability, LQR](modules/06-control/02-state-space-lqr/)
- [6.3 Joint-space control](modules/06-control/03-joint-space-control/)
- [6.4 Task-space control, impedance and admittance](modules/06-control/04-task-space-impedance/)
- [7.1 Point-to-point: cubic and quintic polynomials](modules/07-trajectory/01-polynomials/)
- [7.2 Trapezoidal and S-curve velocity profiles](modules/07-trajectory/02-velocity-profiles/)
- [7.3 Splines through waypoints](modules/07-trajectory/03-splines/)
- [8.1 Differential drive and the unicycle model](modules/08-mobile-kinematics/01-differential-drive/)
- [8.2 Car-like (Ackermann / bicycle) model](modules/08-mobile-kinematics/02-car-like/)
- [8.3 Odometry and dead reckoning](modules/08-mobile-kinematics/03-odometry/)
- [8.4 Path following: pure pursuit and Stanley](modules/08-mobile-kinematics/04-path-following/)
- [9.1 Sensor models and noise](modules/09-state-estimation/01-sensor-models/)
- [9.2 Probability review and the Bayes filter](modules/09-state-estimation/02-bayes-filter/)
- [9.3 The Kalman filter](modules/09-state-estimation/03-kalman-filter/)
- [9.4 Extended and Unscented Kalman filters](modules/09-state-estimation/04-ekf-ukf/)
- [9.5 Particle filters](modules/09-state-estimation/05-particle-filters/)
- [10.1 Occupancy grid mapping](modules/10-mapping-slam/01-occupancy-grids/)
- [10.2 Scan matching (ICP)](modules/10-mapping-slam/02-icp/)
- [10.3 EKF-SLAM](modules/10-mapping-slam/03-ekf-slam/)
- [10.4 Pose-graph SLAM](modules/10-mapping-slam/04-pose-graph-slam/)
- [11.1 Configuration space](modules/11-motion-planning/01-configuration-space/)
- [11.2 Graph search: BFS, Dijkstra, A*](modules/11-motion-planning/02-graph-search/)
- [11.3 Sampling-based planning: PRM, RRT, RRT*](modules/11-motion-planning/03-sampling-planners/)
- [11.4 Potential fields and local minima](modules/11-motion-planning/04-potential-fields/)
- [11.5 Local planning: the Dynamic Window Approach](modules/11-motion-planning/05-dynamic-window/)
- [12.1 The pinhole camera model and projection](modules/12-perception/01-pinhole-camera/)
- [12.2 Camera calibration](modules/12-perception/02-camera-calibration/)
- [12.3 Features, matching and visual odometry](modules/12-perception/03-features-vo/)
- [12.4 Depth sensing and point clouds](modules/12-perception/04-depth-point-clouds/)
- [13.1 Model Predictive Control](modules/13-advanced-control/01-mpc/)
- [13.2 Reinforcement learning for robot control](modules/13-advanced-control/02-reinforcement-learning/)
- [13.3 Imitation learning](modules/13-advanced-control/03-imitation-learning/)
- [14.1 ROS 2 concepts: nodes, topics, services, TF](modules/14-software/01-ros2-concepts/)
- [14.2 Moving the course's algorithms into ROS 2 nodes](modules/14-software/02-ros2-nodes/)
- [14.3 Multi-robot systems](modules/14-software/03-multi-robot/)
- [15.1 Capstone: an autonomous mobile manipulator](modules/15-capstone/01-mobile-manipulator/)

---

## Getting started

### Read and play (no install)
Open the course website and pick a lesson. The theory and interactive tools run in your browser.

### Run the simulations and exercises
You need Python 3.10 or newer. New to Python or to virtual environments? [Lesson 0.2](modules/00-orientation/02-toolchain/) walks through every step on Windows, macOS and Linux, and its check script tells you when everything works.

```bash
git clone https://github.com/imdsafi09/frames-to-fetch.git
cd frames-to-fetch
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

Then, for any lesson:

```bash
# Run the lesson's simulation
python modules/01-spatial-math/01-2d-transforms/sim/lidar_frames_sim.py

# Fill in exercises.py, then check your work
pytest modules/01-spatial-math/01-2d-transforms
```

### Read the website locally
The lesson pages load Markdown with `fetch`, so open them through a local server rather than by double-clicking:

```bash
python -m http.server 8000
# then open http://localhost:8000
```

---

## Repository layout

```
frames-to-fetch/
├── index.html                 # course home page (GitHub Pages)
├── assets/
│   ├── course.json            # module/lesson manifest: drives navigation
│   ├── css/                   # site + tool styles
│   └── js/
│       ├── lesson.js          # renders a lesson's README.md (Markdown + KaTeX) and embeds its tools
│       └── lib/               # shared code for the interactive tools (SE(2)/SO(3) math, 2D and 3D canvas stages, UI)
├── modules/
│   └── 01-spatial-math/
│       └── 01-2d-transforms/
│           ├── README.md      # theory: the single source, rendered on GitHub and on the website
│           ├── index.html     # website page for the lesson (just loads lesson.js)
│           ├── tool.html      # the interactive tool
│           ├── sim/           # Python simulation
│           ├── exercises.py   # your work goes here
│           ├── solutions.py   # reference solutions (try first!)
│           └── test_exercises.py
└── .github/workflows/         # tests + Pages deployment
```

Want to add a lesson? See [CONTRIBUTING.md](CONTRIBUTING.md) for the lesson template.

---

## Publishing

1. Create a GitHub repository named `frames-to-fetch` and push this folder to it.
2. In the repository, open **Settings → Pages** and set **Source** to **GitHub Actions**. The workflow in `.github/workflows/pages.yml` deploys the site on every push to `main`.
3. If you publish your own copy, replace `imdsafi09` in this README and in Lesson 0.2 with your GitHub username.

## License

- Code (`*.py`, `*.js`, `*.html`, `*.css`): [MIT](LICENSE)
- Written course content (`*.md`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
