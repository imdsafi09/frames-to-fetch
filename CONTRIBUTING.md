# Contributing: the lesson template

Every lesson follows the same shape, so learners always know where things are. Copy `modules/01-spatial-math/01-2d-transforms/` as a starting point.

## Folder

```
modules/<NN-module-slug>/<NN-lesson-slug>/
├── README.md          # theory (required)
├── index.html         # website page: copy it unchanged, it only loads assets/js/lesson.js
├── tool.html          # interactive tool(s); more than one is fine (tool-ik.html, ...)
├── sim/<name>_sim.py  # simulation; must support --headless (CI runs it)
├── exercises.py       # stubs that raise NotImplementedError
├── solutions.py       # reference solutions, same function names
└── test_exercises.py  # tests; load exercises or solutions by path (see the 1.1 example)
```

Then add the lesson to `assets/course.json` so it appears on the home page and in prev/next navigation, and mark it ✅ in `SYLLABUS.md`.

## README.md (theory) structure

1. **Title + one-paragraph "why this matters"**, grounded in a real robot problem.
2. **Learning objectives**: 3 to 6 bullets starting with a verb.
3. **Theory sections**: derive, don't just state. Put a worked numerical example after each key result.
4. **Interactive tool embed**, placed where it helps most:
   ```markdown
   <!-- tool: tool.html height=640 -->
   > **Interactive:** [Open the Frame Explorer](tool.html) (works on the course website)
   ```
   The HTML comment is invisible on GitHub. On the website it becomes an embedded, full-width tool.
5. **Common mistakes**: the bugs students actually write.
6. **Check your understanding**: questions with answers in `<details>` blocks.
7. **Your turn**: run the simulation, then do the exercises.
8. **Further reading**.

### Math
Use GitHub math syntax so it renders in both places: `$...$` inline and `$$...$$` on their own lines for display. The website renders it with KaTeX.

### Notation (keep consistent across the course)
| Symbol | Meaning |
|--------|---------|
| ${}^{A}\mathbf{p}$ | point $p$ expressed in frame $\{A\}$ |
| ${}^{A}R_{B}$ | orientation of frame $\{B\}$ relative to $\{A\}$ |
| ${}^{A}T_{B}$ | pose of $\{B\}$ in $\{A\}$; maps ${}^{B}\mathbf{p} \mapsto {}^{A}\mathbf{p}$ |
| $\{W\}, \{R\}, \{S\}$ | world, robot body, sensor frames |
| x / y / z axes | drawn red / green / blue |

In code: `T_W_R` means ${}^{W}T_{R}$, so the subscripts chain: `T_W_S = T_W_R @ T_R_S`.

## Interactive tools
- Plain ES modules, no build step. Shared helpers live in `assets/js/lib/`:
  - `se2.js`: SE(2) math
  - `stage2d.js`: a HiDPI canvas with world coordinates (y up), grid, frames, draggable handles, pan and zoom
  - `so3.js`: SO(3) math (elementary rotations, Rodrigues, exp/log, re-orthonormalisation)
  - `quat.js`: unit quaternions as `[w, x, y, z]` (Hamilton product, conversions, SLERP/NLERP, SQUAD, sign continuity)
  - `se3.js`: 4×4 rigid transforms (compose, closed-form inverse, points vs directions, SE(3) exp/log, screw and decoupled interpolation)
  - `stage3d.js`: a dependency-free 3D canvas (orbit camera, z up, depth-sorted lines, frames, boxes, arcs); pass `onDrag` to claim mouse drags, with Shift-drag still orbiting
  - `ui.js`: sliders, tabs, segmented controls, live matrix display
- Each tool should work on its own page and inside the lesson iframe.
- Show the numbers: whenever the picture changes, the matrices and vectors on screen should change too.

## Simulations
- NumPy and Matplotlib through Module 4; PyBullet or MuJoCo from Module 5 on.
- Every sim takes `--headless` (run without a window, assert that it ran, exit 0) so CI can smoke-test it.
- Prefer flags that **break** the sim in instructive ways (for example `--bug wrong-order`).

## Tests
- `pytest` from the repo root runs everything. Learners run the tests against their `exercises.py`.
- CI sets `ROBOCOURSE_CHECK_SOLUTIONS=1` to run the same tests against `solutions.py`.
