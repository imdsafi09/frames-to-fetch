# 13.3 Imitation learning

Lesson 13.2 learned from reward, and paid for it: thousands of episodes, careful reward design, and the occasional reward hack. Often it is far easier to **show** a robot what to do than to write down a reward for it. An operator drives it with a joystick, or a person guides an arm through a task by hand (**kinesthetic teaching**), or a slow planner with full information solves the problem offline. **Imitation learning** turns such demonstrations into a policy.

The simplest version is ordinary supervised learning, and it fails in an instructive way. This lesson shows the failure, its two standard fixes, a second failure that appears when demonstrators disagree, and a different idea altogether: learning the demonstrator's goal instead of its actions.

> **Learning objectives.** By the end of this lesson you can:
> - train a policy from demonstrations by behaviour cloning, as a regression problem
> - explain compounding errors and covariate shift, and why a low training error doesn't mean a working policy
> - fix them with noise-injected demonstrations (DART) or by querying the expert in the learner's own states (DAgger)
> - recognize multimodal demonstrations, and why averaging them is dangerous
> - recover the cost behind an optimal controller's demonstrations (inverse optimal control), and use it in new conditions

---

## 1. Behaviour cloning

A demonstration is a sequence of (state, action) pairs from an expert. **Behaviour cloning** fits a function $\hat\pi$ from states to actions by regression:

$$
\hat\pi = \arg\min_{\pi} \sum_{(s, a) \in \mathcal D} \lVert \pi(s) - a \rVert^2 .
$$

The task here: a robot (the unicycle of Lesson 8.1) drives at 2 m/s down a winding road and must stay in a 1.2 m lane. The expert is a lane-keeping controller of the kind in Lesson 8.4:

$$
\omega = v\,\kappa - k_\psi\, \psi - k_e\, e, \qquad k_\psi = 3,\ k_e = 1.5,
$$

where $e$ is the lateral offset from the centre line (positive to the left), $\psi$ the heading error, and $\kappa$ the road's curvature (exercises 1 and 2). The learner fits $\omega$ as a function of $(e, \psi, \kappa)$ by ridge regression (exercise 5) on 245 Gaussian bumps (**radial basis functions**, exercise 4), a flexible function class like a small neural network. The demonstrations start on the centre line. The test drives start up to 20 cm off, with 0.3 rad/s of steering noise standing in for everything a real robot adds:

| Demonstrator | Demos | Training samples | Training error | Stay in the lane | Median distance before leaving |
|---|---|---|---|---|---|
| expert itself | | | | 100 % | |
| perfect | 1 | 498 | 0.011 rad/s | **0 %** | 6.8 m |
| perfect | 5 | 2 490 | 0.009 rad/s | **0 %** | 6.1 m |
| perfect | 20 | 9 960 | 0.008 rad/s | **0 %** | 2.5 m |
| slightly wobbly (0.02 rad/s), draw 1 | 1 | 498 | 0.011 rad/s | 0 % | 6.0 m |
| slightly wobbly, draw 2 | 1 | 498 | 0.011 rad/s | 60 % | 46 m |
| slightly wobbly, draw 3 | 1 | 498 | 0.010 rad/s | 1 % | 8.4 m |
| slightly wobbly, draw 4 | 1 | 498 | 0.011 rad/s | 94 % | 46 m |

The clone matches the expert to 0.01 rad/s on the demonstrations and leaves the lane within a few metres. A perfect demonstrator drives the same line every time, so twenty demonstrations are twenty copies of one, and none of them shows a correction. A slightly wobbly demonstrator records a few corrections by chance, and the clone's success swings between 0 % and 94 % with the luck of the draw. (A smoother learner, with bumps twice as wide, happened to extrapolate the correction and kept all its drives in the lane. That is a property of the function class, and nothing to count on.)

## 2. Why: compounding errors

The median offset from the centre line, over 100 drives with the same noise:

| After | 1 s | 3 s | 5 s | 10 s |
|---|---|---|---|---|
| expert | 4.4 cm | 2.4 cm | 2.2 cm | 2.1 cm |
| clone | 13.3 cm | 11.7 cm | 21.4 cm | 43.2 cm |

The expert's errors stay small because it corrects them. The clone learned the curve-following part, $v\kappa$, but its data contained no states 20 cm off the line, so it never learned what to do there. Each small error moves it into states slightly further from its training data, where its actions are slightly worse, which moves it further still. This is **covariate shift**: the learner is trained on the expert's distribution of states and tested on its own.

Ross and Bagnell made this precise. If the clone errs with probability $\varepsilon$ per step on the expert's states, its expected cost over $T$ steps can exceed the expert's by up to order $T^2 \varepsilon$, because one early mistake can spoil every step after it. A learner trained on its own state distribution is off by only order $T \varepsilon$.

## 3. Two fixes: DART and DAgger

Both put the expert's corrections into the data, in the states where the learner will need them.

- **DART** (Disturbances for Augmenting Robot Trajectories) adds noise while demonstrating. The robot drifts, the expert corrects, and the data records the expert's clean commands in those drifted states.
- **DAgger** (Dataset Aggregation) lets the learner drive. The expert labels every state the learner visits with what it would have done, the labelled states are added to the data, and the learner is retrained. Repeat. Early rounds mix the two: the robot applies the expert's action with probability $\beta$ and the learner's otherwise (exercise 6), with $\beta$ shrinking each round.

| Method | Expert labels | Stay in the lane |
|---|---|---|
| perfect demonstrator, 5 demos (section 1) | 2 490 | 0 % |
| DART, 5 demos with 0.1 rad/s of noise | 2 490 | **100 %** |
| DART, 5 demos with 0.3 rad/s of noise | 2 495 | **100 %** |
| DAgger, 1 demo + 1 round | 998 | **100 %** |
| DAgger, 1 demo + 5 rounds | 2 990 | 100 % |

One DAgger round, the learner's own drive labelled by the expert, turns 0 % into 100 % with fewer labels than five clean demonstrations. The catch is that DAgger needs an expert it can query in any state. A planner with privileged information can do that. A person often can't: saying "what would you do here?" about a state you aren't controlling from is hard. DART needs only demonstrations, made a little noisily on purpose.

## 4. When demonstrators disagree

Put an obstacle in the middle of a straight road. The expert swerves late, left in half the demonstrations and right in the other half: both are perfectly good. Collision rate over 50 tests:

| Learner | No steering noise | 0.05 rad/s | 0.1 rad/s |
|---|---|---|---|
| regression, all demos swerve left | 0 % | 0 % | 0 % |
| regression, demos swerve left **and** right | **100 %** | **66 %** | **56 %** |
| nearest demonstration (exercise 7), left and right | 0 % | 0 % | 0 % |

Least-squares regression learns the **mean** action. Where the demonstrations split, the mean of "swerve left" and "swerve right" is "go straight", which is the one thing no demonstrator did, and it drives into the obstacle. Noise helps a little by breaking the tie early. A learner that can represent several actions for the same state avoids the trap. Copying the nearest demonstration is the simplest such learner; averaging even two neighbours ($k = 2$) would bring the problem back. In practice the answers are mixture models, discretized actions with a classifier, and the **diffusion policies** and **action chunking** of current robot learning, which generate one coherent action sequence at a time.

## 5. Learning the goal: inverse optimal control

A cloned policy is the expert's answer for the situations it showed. If the situation changes, a different pole or a heavier payload, the answer changes too, and the clone doesn't know. The expert's **objective** often doesn't change. **Inverse optimal control** (inverse reinforcement learning, in the RL vocabulary) learns that objective and re-plans with it.

The expert balances the 0.2 kg, 0.5 m cart-pole with LQR for $Q = \mathrm{diag}(1, 0.1, 10, 0.1)$, $R = 0.1$, and keeps these to itself. Behaviour cloning recovers its gain exactly (the policy is linear, so least squares on its states and actions gives $K$ to $10^{-16}$). Inverse optimal control searches for the $Q$ whose LQR gain matches the expert's (exercises 8 and 9, a coordinate search over $\log q$). It finds $Q = \mathrm{diag}(0.98, 0.15, 9.40, 0.000)$, whose gain is within 0.12 % of the expert's. Then both are tested on poles they have never seen, with the median cost and the share of falls over 20 starts:

| Pole | Cloned gain | LQR re-solved with the recovered $Q$ | LQR with the true $Q$ (the expert) |
|---|---|---|---|
| 0.2 kg, 0.5 m (the original) | 7.3 | 7.3 | 7.3 |
| 0.5 kg, 0.5 m | 8.8 | 8.5 | 8.5 |
| 0.2 kg, 1.0 m | 22.1 | 12.1 | 12.1 |
| 1.0 kg, 1.0 m | **55 % fall** | 16.0 | 16.0 |
| 0.6 kg, 1.5 m | **100 % fall** | 20.4 | 20.4 |
| 2.0 kg, 1.0 m | **100 % fall** | 21.8 | 21.8 |

The cloned gain is right only for the pole it was learned on. The recovered cost carries over: re-solving LQR with it gives the expert's own behaviour on every pole.

The recovered $Q$ is not the true one. The weight on the angular rate came out as zero instead of 0.1, because it hardly changes the gain, so the demonstrations can't pin it down. And the cost is only defined up to scale ($2Q$ and $2R$ give the same gain), which is why $R$ was fixed. Many costs explain the same behaviour; what matters is that they all lead to the same behaviour where you use them. Kalman asked this question of LQR in 1964 ("When is a linear control system optimal?"). Modern inverse RL (maximum-entropy IRL, adversarial imitation such as GAIL) tackles it for nonlinear systems and learned costs, at a much higher computational price.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the Imitation Lab](tool.html) (works on the course website). **Cloning**: record demonstrations on the winding road (with or without noise), train the regression, and drive it ten times; ask the expert to label the learner's own drive (one round of DAgger), and watch the training data spread out. **Two ways round**: demonstrations that pass an obstacle on one side or on both, learned by regression or by copying the nearest demonstration. **Inverse**: recover the cost behind the cart-pole expert, choose a new pole, and compare the cloned gain with LQR re-solved for the recovered cost.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Judging a cloned policy by its training or validation error | A tiny error and a robot that drifts off | Test in closed loop, with disturbances |
| Demonstrating only perfect, clean behaviour | No corrections in the data; compounding errors | Inject noise while demonstrating (DART), or label the learner's own states (DAgger) |
| More demonstrations of the same kind | No improvement | Collect *different* states: the ones the learner actually reaches |
| Least-squares regression on demonstrators who disagree | An average action that no demonstrator would take | A multimodal policy class (mixtures, classification over actions, diffusion) |
| Inputs that don't contain what the demonstrator saw | Unpredictable actions; apparent noise in the labels | Give the learner the information the expert used (or record what it observed) |
| Cloning a policy that depends on the robot's own dynamics | It breaks when the payload or the robot changes | Learn the objective (inverse optimal control) and re-plan, or retrain for each robot |
| Treating a recovered cost as *the* true cost | Surprises in directions the data never constrained | Expect ambiguity; check the recovered cost in the conditions you'll use it |

---

## Check your understanding

<details>
<summary>1. The clone's training error was 0.01 rad/s, and it left the road within 7 m. Why didn't 20 demonstrations instead of 1 help?</summary>

The training error measures how well the clone imitates the expert in the expert's states. On the road it visits its own states, which drift off the centre line where the data has nothing. Twenty demonstrations from the same perfect demonstrator are twenty copies of the same line. More data of the same kind fills in the same region; it never shows what to do 20 cm off.

</details>

<details>
<summary>2. Suppose the clone makes a costly mistake with probability 1 % per step on the expert's states. Compare the worst cases for behaviour cloning and DAgger over a 500-step drive.</summary>

Behaviour cloning's bound grows like $T^2 \varepsilon = 500^2 \times 0.01 = 2\,500$ (in units of the per-step cost), because one early mistake can put every later step off the expert's distribution. DAgger, trained on its own distribution, is bounded like $T \varepsilon = 5$. The quadratic is what makes long tasks hard to clone.

</details>

<details>
<summary>3. Why does DAgger need more from the expert than behaviour cloning or DART does?</summary>

DAgger asks the expert what it would do in states the *learner* reached, which may be states the expert would never get into. An algorithm (a planner with privileged information, a model-based controller) can answer such questions at any time. A human teleoperator can't easily say what they would do in a situation they aren't controlling, and labelling thousands of states by hand is slow. DART asks the expert only to demonstrate, under a little noise, with the expert in control the whole time.

</details>

<details>
<summary>4. With demonstrations that swerve left and right, would averaging the two nearest neighbours (k = 2) fix the regression's problem?</summary>

No. Near the point where the demonstrations split, the two nearest neighbours are likely to be one left and one right demonstration, and their average is again "go straight". The fix is a learner that keeps the options separate: one nearest neighbour, a mixture of Gaussians, a classifier over discrete actions, or a generative model such as a diffusion policy. Each picks one mode and follows it consistently.

</details>

<details>
<summary>5. The recovered Q put zero weight on the angular rate, where the true weight is 0.1. Is the recovery wrong?</summary>

Not in the way that matters. The gain hardly depends on that weight, so the demonstrations contain almost no information about it. Many costs reproduce the expert's gain, and the search found one of them. What matters is that it also reproduces the expert on new poles, which it does to within a few tenths of a percent of the cost. Inverse optimal control is ill-posed: costs are recovered only up to scale and up to directions the data can't see.

</details>

---

## Your turn

### 1. Run the simulation
```bash
python modules/13-advanced-control/03-imitation-learning/sim/imitation_sim.py
```

It prints all five acts (about a minute) and then animates:

- the winding road: the expert and its clone from clean demonstrations, which drifts out of the lane
- the obstacle: all the demonstrations, the regression driving into the obstacle, and the nearest-demonstration learner going round
- a 1 kg, 1 m pole: the cloned gain against LQR re-solved with the recovered cost

Try:

```bash
# just the numbers
python modules/13-advanced-control/03-imitation-learning/sim/imitation_sim.py --headless

# other demonstrations and other noise
python modules/13-advanced-control/03-imitation-learning/sim/imitation_sim.py --seed 2

# save the animation
python modules/13-advanced-control/03-imitation-learning/sim/imitation_sim.py --save il.gif
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/13-advanced-control/03-imitation-learning
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `frenet_errors` | Offset and heading error from a road |
| 2 | `lane_keeping` | The expert |
| 3 | `scaled_inputs` | Inputs of similar size |
| 4 | `rbf_features` | Gaussian radial basis functions |
| 5 | `ridge_fit` | Behaviour cloning as regression |
| 6 | `mixed_action` | DAgger's roll-out policy |
| 7 | `knn_policy` | Copying the nearest demonstration |
| 8 | `gain_mismatch` | How well a cost explains the expert |
| 9 | `fit_cost_weights` | Inverse optimal control by coordinate search |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- D. A. Pomerleau, "ALVINN: an autonomous land vehicle in a neural network", *NeurIPS*, 1989.
- S. Ross and J. A. Bagnell, "Efficient reductions for imitation learning", *AISTATS*, 2010.
- S. Ross, G. J. Gordon and J. A. Bagnell, "A reduction of imitation learning and structured prediction to no-regret online learning" (DAgger), *AISTATS*, 2011.
- M. Laskey, J. Lee, R. Fox, A. Dragan and K. Goldberg, "DART: noise injection for robust imitation learning", *CoRL*, 2017.
- T. Osa, J. Pajarinen, G. Neumann, J. A. Bagnell, P. Abbeel and J. Peters, "An algorithmic perspective on imitation learning", *Foundations and Trends in Robotics*, 7(1–2), 2018.
- R. E. Kalman, "When is a linear control system optimal?", *Journal of Basic Engineering*, 86(1), 1964.
- A. Y. Ng and S. Russell, "Algorithms for inverse reinforcement learning", *ICML*, 2000.
- B. D. Ziebart, A. Maas, J. A. Bagnell and A. K. Dey, "Maximum entropy inverse reinforcement learning", *AAAI*, 2008.
- J. Ho and S. Ermon, "Generative adversarial imitation learning", *NeurIPS*, 2016.
- C. Chi et al., "Diffusion policy: visuomotor policy learning via action diffusion", *RSS*, 2023.

**Previous:** [13.2 Reinforcement learning for robot control](../02-reinforcement-learning/) · **Next:** [14.1 ROS 2 concepts: nodes, topics, services, TF](../../14-software/01-ros2-concepts/)
