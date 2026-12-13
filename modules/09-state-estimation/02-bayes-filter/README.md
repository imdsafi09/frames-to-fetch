# 9.2 Probability review and the Bayes filter

Lesson 9.1 described sensors as distributions: a reading is a likely value plus a spread. Lesson 8.3 did the same for motion: odometry gives a pose plus a growing uncertainty. This lesson puts the two together in the single idea behind all of state estimation, the **Bayes filter**.

The robot keeps a *belief*, a probability distribution over where it might be. It updates that belief in two alternating steps: motion spreads it out, and measurements sharpen it. The Kalman filters (9.3, 9.4) and the particle filter (9.5) are this same filter with different ways of storing the belief.

> **Learning objectives.** By the end of this lesson you can:
> - use joint, marginal and conditional probabilities, Bayes' rule and the law of total probability
> - derive the Bayes filter's prediction and update steps, and state the Markov assumption they rely on
> - implement a histogram filter that localises a robot from scratch
> - explain what overconfident models do, and how a little extra uncertainty lets a filter recover from a kidnapping
> - say why grids don't scale, and what the later lessons do instead

---

## 1. A probability toolkit

For discrete random variables $X$ and $Z$:

| Idea | Formula |
|------|---------|
| Joint | $p(x, z)$: the probability of both |
| Marginal | $p(x) = \sum_z p(x, z)$ |
| Conditional | $p(x \mid z) = p(x, z)/p(z)$ |
| Total probability | $p(x) = \sum_y p(x \mid y)\,p(y)$ |
| Bayes' rule | $p(x \mid z) = \dfrac{p(z \mid x)\,p(x)}{p(z)} = \eta\,p(z \mid x)\,p(x)$ |
| Independence | $p(x, z) = p(x)\,p(z)$ |
| Conditional independence | $p(x, z \mid y) = p(x \mid y)\,p(z \mid y)$ |

For continuous variables, densities and integrals replace probabilities and sums. Bayes' rule is the workhorse. The **prior** $p(x)$ is what you believed before. The **likelihood** $p(z \mid x)$ is the sensor model of Lesson 9.1, read as a function of $x$. The **posterior** is what you believe after the reading. $\eta$ just makes it sum to 1.

### Is the door open?

Start with a prior of 0.5. The sensor says "open" with probability 0.6 if the door is open and 0.3 if it isn't. After one "open" reading, $p = 0.6 \cdot 0.5/(0.6 \cdot 0.5 + 0.3 \cdot 0.5) = 2/3$. Readings that are independent given the state just multiply, so it's easiest to work in **log-odds** $l = \log\frac{p}{1-p}$. Each reading *adds* $\log\frac{p(z \mid \text{open})}{p(z \mid \text{closed})}$:

| Readings so far | P(open) | Log-odds |
|----------------|---------|----------|
| open | 0.667 | +0.69 |
| open ×2 | 0.800 | +1.39 |
| open ×5 | 0.970 | +3.47 |
| open ×5, closed | 0.948 | +2.91 |
| open ×5, closed ×2 | 0.913 | +2.35 |

Lesson 10.1's occupancy grid is exactly this, done for every cell of a map.

The prior matters more than intuition expects. Suppose a detector with 90 % hits and 5 % false alarms fires on a feature found in only 1 % of places. The feature is still only 15 % likely to be there: false alarms from the other 99 % swamp the true hits.

### Bayes with Gaussians

If the prior is $\mathcal N(m_1, v_1)$ and the likelihood $\mathcal N(m_2, v_2)$, the posterior is Gaussian too:

$$v = \Big(\frac{1}{v_1} + \frac{1}{v_2}\Big)^{-1}, \qquad m = v\Big(\frac{m_1}{v_1} + \frac{m_2}{v_2}\Big).$$

The posterior lies between the two means, weighted by their *precisions* (inverse variances), and it is narrower than either. Lesson 9.3 builds the Kalman filter from this formula.

## 2. The Bayes filter

The state $x_t$ (say, the robot's position) evolves under controls $u_t$ and is observed through measurements $z_t$. The **belief** is the posterior given everything so far: $bel(x_t) = p(x_t \mid z_{1:t}, u_{1:t})$.

Assume the state is **Markov** (complete): given $x_{t-1}$ and $u_t$, the earlier history tells you nothing more about $x_t$, and given $x_t$, the measurement $z_t$ is independent of everything else. Then total probability and Bayes' rule give a recursion with two steps:

$$\textbf{predict:}\quad \overline{bel}(x_t) = \sum_{x_{t-1}} p(x_t \mid u_t, x_{t-1})\;bel(x_{t-1}),$$

$$\textbf{update:}\quad bel(x_t) = \eta\;p(z_t \mid x_t)\;\overline{bel}(x_t).$$

The **motion model** $p(x_t \mid u_t, x_{t-1})$ is Lesson 8.3's odometry with its noise. The **measurement model** $p(z_t \mid x_t)$ is Lesson 9.1's sensor model. Prediction blurs the belief and always loses information. The update multiplies by the likelihood and gains it. Each step needs only the previous belief, so the filter's cost per step doesn't grow with time.

## 3. The histogram filter

The most direct implementation stores the belief on a grid. The simulation's corridor is circular, 10 m long, and cut into 100 cells of 10 cm, with three doors. The robot knows the map but not where it starts. Each step it commands a 20 cm move, but it slips: it actually moves 10, 20 or 30 cm, with probabilities 0.1, 0.8 and 0.1. Its door sensor sees a door 80 % of the time it's beside one, and imagines one 10 % of the time it isn't. Predicting is a convolution with the slip distribution; updating multiplies each cell by 0.8 or 0.1 (for "door") or by 0.2 or 0.9 (for "no door").

| Step | Saw a door | Best guess error | Entropy | P(within ±4 cells of the truth) | Peaks |
|------|-----------|------------------|---------|-------------------------------|-------|
| 1 | no | 15 cells | 6.51 bits | 0.11 | 0 |
| 10 | no | 1 | 5.34 bits | 0.28 | 2 |
| 15 | yes | 0 | 3.30 bits | 0.51 | 2 |
| 25 | yes | 1 | 2.01 bits | 0.996 | 1 |
| 40 | yes | 0 | 2.08 bits | 0.998 | 1 |
| 60 | yes | 2 | 3.42 bits | 0.79 | 2 |

It starts uniform: $\log_2 100 = 6.64$ bits of uncertainty. After the first door, the belief has a peak at *every* door. A door looks the same wherever it is, so the belief is **multimodal**, which no single Gaussian could represent. The spacing between doors breaks the tie, and by step 25 nearly all the probability is within 40 cm of the truth. The robot is localised from step 23 on.

Along the long door-free stretch, the slip makes the belief spread again: entropy rises from 2 to 3.4 bits. A false alarm at step 60 briefly adds a second peak. The filter handles all of this without special cases, because it is just applying the two equations.

## 4. When the models are wrong

The filter is only as good as the models it is given. In 300 runs of 80 steps:

| Filter's models | Localised at the end | Ever more than 90 % sure of a wrong place | Median steps to localise |
|-----------------|----------------------|-------------------------------------|--------------------------|
| True models | 99.3 % | 7.0 % | 24 |
| Overconfident sensor (hit 0.99, false alarm 0.001) | 98.0 % | **48.0 %** | 31 |
| Overconfident motion (always exactly 20 cm) | 92.3 % | 12.7 % | 24 |
| Cautious: both a little wider | 98.7 % | 1.0 % | 28 |

An **overconfident** sensor model treats every false alarm as near-proof of a door. Half the runs spend time being more than 90 % sure of the wrong place. That is worse than being lost, because a planner will act on it. An overconfident motion model doesn't let the belief spread as fast as the real slip, so it loses track. A **cautious** model is slower, but rarely sure and wrong. In practice, inflate your noise models a little beyond what you measured. Models are never perfect, and the filter can't recover from probability it has thrown away.

## 5. The kidnapped robot

What if the robot is picked up and carried elsewhere? Here it is carried 4.5 m at step 41 of 90, over 200 runs. Once localised, the filter gives the true position almost no probability. It recovers only as slowly as the evidence can rebuild that probability.

A common fix is to add a little uniform probability after each prediction, $\overline{bel} \leftarrow (1 - \varepsilon)\,\overline{bel} + \varepsilon/n$, meaning "I might be anywhere":

| ε | Localised before the kidnap | Recovered by the end | Median steps to recover | P(truth) before the kidnap |
|---|-----------------------------|----------------------|-------------------------|----------------------------|
| 0 | 94.5 % | 61.5 % | 36 | 0.875 |
| 10⁻⁴ | 94.0 % | 73.0 % | 35 | 0.874 |
| 10⁻² | 87.5 % | 84.5 % | 32 | 0.773 |
| 10⁻¹ | 11.0 % | 17.5 % | 48 | 0.335 |

A little ε buys robustness at a small cost in normal accuracy. Too much drowns the evidence, and the filter never localises at all. Lesson 9.5's particle filter faces the same problem with samples, and fixes it by injecting random particles.

## 6. Why grids don't scale

A grid needs one number per cell:

| Problem | Cells |
|---------|-------|
| This corridor: 10 m at 10 cm | 100 |
| A 20 × 20 m floor at 10 cm, heading at 1° | 14,400,000 |
| The same at 5 cm and 0.5° | 115,200,000 |
| A 6-joint arm at 1° per joint | 2 × 10¹⁵ |

Every prediction touches every cell, so the cost grows exponentially with the dimension. The Bayes filter stays, but the next lessons change the representation. The **Kalman filter** (9.3, 9.4) stores a Gaussian: a mean and a covariance, cheap in any dimension but only one peak. The **particle filter** (9.5) stores samples, and spends them where the probability is.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the Bayes Lab](tool.html) (works on the course website). **Bayes' rule**: a door that may be open, a sensor with adjustable hit and false-alarm rates, and the prior, likelihood and posterior drawn reading by reading. **Histogram filter**: the corridor robot localising itself step by step, with the true and the assumed sensor and motion models set separately, and a kidnap button. **Gaussians**: multiply a prior by a measurement (update) and convolve it with motion noise (predict), with the Kalman formulas checked live.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Forgetting to normalise after the update | Beliefs that shrink towards zero and underflow | Divide by the sum every update, or work in log space |
| Multiplying by $p(x \mid z)$ instead of $p(z \mid x)$ | Results that ignore the prior | The update uses the likelihood: the sensor model read as a function of the state |
| Treating dependent readings as independent | Certainty from repeating the same reading | Readings must be independent *given the state* (Lesson 9.1's correlated noise) |
| Overconfident noise models | Sure and wrong; can't recover | Inflate the noise, and keep a probability floor |
| A state that isn't Markov (for example, a wheel slipping on a patch the state doesn't include) | Errors that persist and correlate | Add the missing variable to the state, or inflate the noise |
| Using a grid in many dimensions | Memory and time explode | Use a Gaussian (Kalman) or samples (particles) |

---

## Check your understanding

<details>
<summary>1. A test for a fault that affects 2 % of motors catches 95 % of faulty motors and wrongly flags 4 % of good ones. A motor is flagged. How likely is it to be faulty?</summary>

$p = 0.95 \times 0.02/(0.95 \times 0.02 + 0.04 \times 0.98) = 0.019/0.0582 \approx 0.33$. Two flags out of three are false alarms.

</details>

<details>
<summary>2. Why does the prediction step always increase uncertainty (or leave it unchanged), while the update step usually decreases it?</summary>

Prediction mixes the belief with the motion noise. A convolution with a spread kernel can only blur. The update multiplies by a likelihood that favours some states over others, which concentrates the belief, unless the measurement is uninformative.

</details>

<details>
<summary>3. Prior N(2, 9) and measurement N(5, 3): what is the posterior?</summary>

$v = 1/(1/9 + 1/3) = 2.25$ and $m = 2.25\,(2/9 + 5/3) = 4.25$. That is $\mathcal N(4.25, 2.25)$: nearer the more precise measurement, and narrower than both.

</details>

<details>
<summary>4. After seeing one door in the corridor, why does the belief have three peaks, and what eventually picks one?</summary>

The sensor can't tell doors apart, so every door explains the reading equally well. The robot keeps moving and sensing, and only one starting point fits the whole sequence, because the spacings between the doors differ.

</details>

<details>
<summary>5. Your filter localises well in the lab but becomes confidently lost in a crowded corridor. What would you change?</summary>

The sensor model is overconfident for that environment: people cause readings the model calls nearly impossible. Use a mixture model like Lesson 9.1's beam model, inflate the noise, and add a small uniform floor so the filter can recover.

</details>

---

## Your turn

### 1. Run the simulation
```bash
python modules/09-state-estimation/02-bayes-filter/sim/bayes_sim.py
```

It prints all five acts and animates four panels:

- the corridor, with the robot and the doors
- the belief after each prediction (orange) and each update (blue)
- entropy and the probability near the truth over time
- how often each model is sure of a wrong place

Try:

```bash
# another run of act 2
python modules/09-state-estimation/02-bayes-filter/sim/bayes_sim.py --seed 5

# just the numbers
python modules/09-state-estimation/02-bayes-filter/sim/bayes_sim.py --headless
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/09-state-estimation/02-bayes-filter
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `bayes_posterior` | Bayes' rule on a discrete belief |
| 2 | `marginal_and_conditional` | Marginals and conditionals from a joint table |
| 3 | `gaussian_product` | Bayes' rule with Gaussians |
| 4 | `logodds_update` | A binary state in log-odds |
| 5 | `predict` | The motion model as a convolution |
| 6 | `door_likelihood` | The measurement model over the grid |
| 7 | `histogram_filter` | The whole filter |
| 8 | `entropy_bits` | How uncertain is the belief? |
| 9 | `credible_mass` | How sure is the best guess? |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- S. Thrun, W. Burgard and D. Fox, *Probabilistic Robotics*, MIT Press, 2005: chapter 2 (the Bayes filter) and chapter 4 (histogram filters).
- E. T. Jaynes, *Probability Theory: The Logic of Science*, Cambridge University Press, 2003.
- D. Fox, W. Burgard and S. Thrun, "Markov localization for mobile robots in dynamic environments", *Journal of Artificial Intelligence Research*, 1999.

**Previous:** [9.1 Sensor models and noise](../01-sensor-models/) · **Next:** [9.3 The Kalman filter](../03-kalman-filter/)
