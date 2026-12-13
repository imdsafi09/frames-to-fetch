# 9.5 Particle filters

Kalman filters (Lessons 9.3 and 9.4) keep the belief as one Gaussian. That is compact and fast, but a single Gaussian cannot say "I am in one of these three rooms". Nor can it say "the heading is somewhere around the circle", which is exactly where Lesson 9.4's alignment failed. Lesson 9.2's histogram filter can represent such beliefs, but it needs a cell for every possible state.

A **particle filter** represents the belief by a cloud of samples, each a complete guess of the state. Where the cloud is dense, the state is probably there. It handles any shape of belief, any nonlinear model and any noise. It spends its effort only where the probability is, and its code is short.

Used for localisation in a known map, it is **Monte Carlo localisation (MCL)**: the default localiser in ROS (AMCL), and the subject of this lesson.

> **Learning objectives.** By the end of this lesson you can:
> - explain how weighted samples represent a belief, and implement predict, weight and resample
> - write a likelihood-field lidar model and compute weights without underflow
> - implement systematic resampling and decide when to resample with the effective sample size
> - localise a robot globally in a known map, and recover when it is kidnapped
> - choose the number of particles, and adapt it with KLD-sampling

---

## 1. Particles

The belief is a set of $N$ **particles** $x^{[i]}$ with weights $w^{[i]}$ that sum to 1:

$$\operatorname{bel}(x) \approx \sum_i w^{[i]}\,\delta(x - x^{[i]}).$$

Any expectation becomes a weighted sum. For example, the estimate is $\hat x = \sum_i w^{[i]} x^{[i]}$, with the heading averaged as a circular mean as in Lesson 9.4.

Lesson 9.2's Bayes filter becomes three steps:

1. **Predict:** move every particle by sampling the motion model: $x^{[i]} \sim p(x \mid x^{[i]}, u)$. Each particle gets its own random draw of the odometry noise, so the cloud spreads exactly as the uncertainty does.
2. **Weight:** multiply each weight by the measurement likelihood, $w^{[i]} \propto w^{[i]}\,p(z \mid x^{[i]})$, and normalise.
3. **Resample:** draw $N$ new particles from the old ones with probability equal to their weights, and reset the weights to $1/N$. Unlikely particles die and likely ones multiply, so the samples go where the probability is.

**Work in logarithms.** A 36-beam scan's likelihood is a product of 36 numbers and easily underflows to 0. Keep log-weights, and normalise with the log-sum-exp trick:

$$w^{[i]} = \frac{\exp\big(\ell^{[i]} - \max_j \ell^{[j]}\big)}{\sum_k \exp\big(\ell^{[k]} - \max_j \ell^{[j]}\big)}.$$

## 2. The measurement model: likelihood fields

Lesson 9.1's beam model needs a ray cast per beam per particle. The **likelihood field** model is much cheaper. Project each beam's endpoint into the map, look up its distance $d$ to the nearest obstacle in a precomputed **distance field**, and score it:

$$p(z_k \mid x) = (1 - p_\text{rand})\,\mathcal N(d;\,0,\,\sigma^2) + \frac{p_\text{rand}}{z_\text{max}},$$

skipping beams at maximum range. The random term keeps one stray return (a person, a reflection) from vetoing a good particle. In this lesson's map, an update of 3000 particles with 36 beams takes about 9 ms in Python.

**The map prior.** A particle inside a wall or off the map gets (almost) zero weight. Odometry noise pushes some particles into walls, and this removes them.

**Beams are not independent.** Treating the 36 beams as independent multiplies 36 likelihoods, as if the robot had 36 independent pieces of evidence. It doesn't: neighbouring beams hit the same wall, and the map itself is imperfect. The result is a hugely overconfident likelihood. All the weight lands on whichever particle happens to fit best, often in the wrong room. The standard fix is to **temper** it: raise the likelihood to a power $\gamma < 1$ (equivalently, multiply the log-likelihood by $\gamma$), or use only a subset of beams.

## 3. Resampling

**Systematic (low-variance) resampling** uses a single random number. Lay the cumulative weights on $[0, 1)$. Drop a comb of $N$ evenly spaced pointers at $(u_0 + k)/N$, $k = 0, \dots, N-1$, with $u_0 \sim U[0, 1)$, and copy the particle under each pointer. Every particle is copied $\lfloor N w^{[i]} \rfloor$ or $\lceil N w^{[i]} \rceil$ times. That is far less random than drawing $N$ independent pointers (multinomial resampling), which can by chance wipe out a good particle. It is also $O(N)$.

**Don't resample when you don't need to.** Every resampling loses diversity: duplicated particles are identical until noise separates them. The **effective sample size**

$$N_\text{eff} = \frac{1}{\sum_i (w^{[i]})^2}$$

is $N$ when all weights are equal and 1 when one particle has them all. A common rule is to resample only when $N_\text{eff} < N/2$.

## 4. Monte Carlo localisation

The simulation's map is 14 × 9 m: two rooms joined by a door, with boxes, a pillar and a half-wall. The robot drives at 0.5 m/s between waypoints, with odometry at 10 Hz. Its lidar has 36 beams with an 8 m range, σ 0.03 m and 5 % outliers, scanning twice a second. The filter uses odometry noise σ 0.2 m/s and 0.2 rad/s (deliberately larger than the true 0.05; see Common mistakes), σ = 0.3 m in the likelihood field, $p_\text{rand} = 0.1$ and $\gamma = 0.1$.

### Global localisation

3000 particles start spread uniformly over the free space and all headings: the robot has no idea where it is.

| Time | Weight within 1 m of the truth | Particle spread | Error of the mean |
|---|---|---|---|
| 0.5 s | 0.098 | 3.68 m | 5.23 m |
| 1.0 s | 0.566 | 3.59 m | 2.66 m |
| 2.0 s | 0.990 | 0.59 m | 0.16 m |
| 3.0 s | 1.000 | 0.07 m | 0.15 m |
| 10 s | 1.000 | 0.09 m | 0.06 m |

After half a second, the cloud has gathered into a few clusters, one per place that fits the first scan. The mean of such a multimodal cloud sits between the clusters and means nothing (5.2 m off). By 2 s the scans have ruled out all but one cluster. The robot stays localised from 1.9 s on, with an RMS error of 0.060 m afterwards.

### How many particles?

Over 16 runs of 30 s, each starting from a different place, counting a run as a success if the error stays under 0.5 m for its last 5 s:

| N | Success | Median time to localise | Time per update |
|---|---|---|---|
| 300 | 50 % | 2.2 s | 1.1 ms |
| 1000 | 81 % | 2.7 s | 2.9 ms |
| 3000 | 88 % | 1.4 s | 8.8 ms |

Global localisation needs particles near the truth from the start, and the state space (position *and* heading) is large. With too few particles, the cloud settles on the best wrong place and cannot get back: no particle is left near the truth. This is **particle deprivation**. Once a robot is localised, a few hundred particles are plenty to track it (§6).

### The sensor model and resampling

The same 16 runs with 1000 particles:

| Variant | Success | Median time to localise |
|---|---|---|
| Likelihood¹ (36 beams treated as independent) | 56 % | 0.9 s |
| Likelihood^0.3 | 69 % | 1.9 s |
| Likelihood^0.1 (the default) | 81 % | 2.7 s |
| Likelihood^0.03 | 94 % | 4.4 s |
| Resample after every scan | 75 % | 2.4 s |
| Resample after every scan, multinomial | 75 % | 2.4 s |

The untempered model localises fastest when it is right, and is wrong almost half the time. Tempering trades speed for reliability. Resampling only when $N_\text{eff} < N/2$ beats resampling after every scan.

## 5. The kidnapped robot

At $t = 30$ s, someone picks the localised robot up and carries it to the far side of the map. The filter is not told. With 2000 particles, over 8 runs:

| Filter | Error before | Recovered by 70 s | Median time to recover |
|---|---|---|---|
| Plain MCL | 0.038 m | 0 % | — |
| Augmented MCL | 0.038 m | 100 % | 3.9 s |

Plain MCL never recovers: all its particles are where the robot was, and none near where it is.

**Augmented MCL** (Thrun et al., *Probabilistic Robotics*, §8.3) watches how well the scans fit. It keeps two running averages of the mean per-beam likelihood: a slow one $w_\text{slow}$ and a fast one $w_\text{fast}$ (rates 0.02 and 0.3 per scan here). When the fast one drops below the slow one, the fit has suddenly got worse, and a fraction $\max(0,\ 1 - w_\text{fast}/w_\text{slow})$ of the particles is replaced by random ones from the free space. Those that land near the truth win at the next scan.

While tracking normally, augmented MCL injected only 0.41 % random particles per scan, and its accuracy is unchanged. Injected particles are left out of the estimate until a scan has weighted them. The same mechanism also rescues a global localisation that has settled in the wrong place.

## 6. How many particles, adaptively: KLD-sampling

Global localisation needs thousands of particles; tracking needs a few hundred. **KLD-sampling** (Fox, 2003) chooses $N$ at every resampling. It draws particles one by one, counting the number $k$ of histogram bins (here 0.5 m × 0.5 m × 10°) they occupy, and stops once

$$N \ge \frac{k - 1}{2\varepsilon}\left(1 - \frac{2}{9(k - 1)} + \sqrt{\frac{2}{9(k - 1)}}\,z_{1-\delta}\right)^3.$$

That many samples keep the KL divergence between the sampled and the true belief below $\varepsilon$ with probability $1 - \delta$. A spread-out belief occupies many bins and needs many particles; a tight one needs few.

With ε = 0.05 and 99 % ($z = 2.326$), between 300 and 10 000 particles, on the same 16 runs (median count):

| Time | 0.5 s | 1 s | 2 s | 5 s | 30 s |
|---|---|---|---|---|---|
| Particles | 10 000 | 2168 | 300 | 300 | 300 |

It localised in 100 % of the runs, on 640 particles per step on average. That is more reliable than a fixed 3000, at a fifth of the cost.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the MCL Lab](tool.html) (works on the course website). **Corridor**: a robot in a corridor with doors, its particles shown as a cloud and a histogram, step by step: move, weigh, resample, with the belief splitting into several bumps and merging into one. **Localisation**: the two-room map with the robot, its lidar and the particle cloud, with $N$ and the tempering to set, augmented MCL and KLD-sampling to switch on, and buttons to scatter the particles or kidnap the robot. **Resampling**: the comb of systematic resampling against multinomial pointers over the cumulative weights, and how many copies each particle gets.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Multiplying raw likelihoods | Weights all 0 or NaN after one scan | Work in log-weights, normalise with log-sum-exp |
| Treating all beams as independent | Confident convergence to the wrong place | Temper the likelihood, use fewer beams, inflate σ |
| Motion noise as small as the true odometry noise | The cloud can't follow the truth; deprivation | Make the filter's noise generous: a particle filter needs spread |
| Resampling after every update, even when the robot is still | The cloud collapses to copies of one particle | Resample when $N_\text{eff} < N/2$, or only after the robot has moved |
| Multinomial resampling | Needless randomness; good particles lost by chance | Systematic (low-variance) resampling |
| Reporting the mean of a multimodal cloud | An estimate between two rooms, where the robot cannot be | Report the mean of the heaviest cluster, or wait for convergence |
| No recovery mechanism | A kidnapped or wrongly converged robot never recovers | Augmented MCL: inject random particles when the fit drops |

---

## Check your understanding

<details>
<summary>1. Four particles have weights 0.1, 0.2, 0.3, 0.4. What is N_eff, and which particles does systematic resampling with u₀ = 0.5 copy?</summary>

$N_\text{eff} = 1/(0.01 + 0.04 + 0.09 + 0.16) = 3.33$. The cumulative weights are 0.1, 0.3, 0.6, 1.0, and the pointers 0.125, 0.375, 0.625, 0.875. They fall on particles 2, 3, 4, 4 (counting from 1): the first is lost and the last copied twice.

</details>

<details>
<summary>2. Why does a particle filter need more particles for global localisation than for tracking?</summary>

The particles must cover everywhere the belief is non-zero, finely enough that some are close to the truth. At start-up that is the whole map times all headings; once localised, it is a small blob. The number needed grows with the volume of the belief, which is exactly what KLD-sampling measures.

</details>

<details>
<summary>3. After convergence, the cloud shrinks to a tight cluster smaller than the true error. What went wrong, and what do you change?</summary>

The cloud is overconfident, like a Kalman filter with NEES too high. The likely causes are too little motion noise in the prediction, too sharp a likelihood (σ too small, no tempering), or resampling too often. Raise the motion noise or temper the likelihood until the spread matches the error.

</details>

<details>
<summary>4. Why can a particle filter represent "in one of two identical rooms" when a Kalman filter can't?</summary>

The particles can form two separate clusters, each a hypothesis, weighted by how well it explains the data. A Gaussian has a single peak; the best it can do is a wide blob centred between the rooms, which puts most of its probability where the robot isn't.

</details>

<details>
<summary>5. Augmented MCL injected random particles while the robot was tracking normally. Why, and why is it harmless here?</summary>

The fast average of the fit fluctuates with every scan (outliers, a beam grazing a corner), so it sometimes dips below the slow one. The injected fraction is small (0.41 % per scan here), and injected particles are left out of the estimate until a scan has weighted them. Ones that land in the wrong place get low weights and disappear at the next resampling.

</details>

---

## Your turn

### 1. Run the simulation
```bash
python modules/09-state-estimation/05-particle-filters/sim/mcl_sim.py
```

It prints all five acts and animates:

- global localisation: the particle cloud collapsing onto the robot, with the lidar beams
- the weight near the truth, the spread and the error over time
- the kidnapped robot, plain against augmented MCL
- KLD-sampling's particle count over time

Try:

```bash
# other runs
python modules/09-state-estimation/05-particle-filters/sim/mcl_sim.py --seed 2

# just the numbers
python modules/09-state-estimation/05-particle-filters/sim/mcl_sim.py --headless
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/09-state-estimation/05-particle-filters
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `normalize_log_weights` | Weights without underflow |
| 2 | `effective_sample_size` | When to resample |
| 3 | `systematic_resample` | Low-variance resampling |
| 4 | `propagate` | Sampling the motion model |
| 5 | `raycast` | Simulating a lidar beam in a grid |
| 6 | `distance_field` | Distance to the nearest obstacle |
| 7 | `scan_log_likelihood` | The likelihood-field model |
| 8 | `pf_estimate` | The estimate, with a circular mean |
| 9 | `kld_sample_count` | KLD-sampling's particle count |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- S. Thrun, W. Burgard and D. Fox, *Probabilistic Robotics*, MIT Press, 2005: chapter 4 (particle filters) and chapter 8 (MCL, augmented MCL, KLD-sampling).
- F. Dellaert, D. Fox, W. Burgard and S. Thrun, "Monte Carlo localization for mobile robots", ICRA 1999.
- D. Fox, "Adapting the sample size in particle filters through KLD-sampling", *International Journal of Robotics Research*, 2003.
- The ROS `amcl` package documentation: the parameters (`laser_max_beams`, `recovery_alpha_slow/fast`, `kld_err`) map one to one onto this lesson.

**Previous:** [9.4 Extended and Unscented Kalman filters](../04-ekf-ukf/) · **Next:** [10.1 Occupancy grid mapping](../../10-mapping-slam/01-occupancy-grids/)
