# 13.2 Reinforcement learning for robot control

LQR and MPC need a model. Lesson 6.2 linearized the cart-pole's equations, and Lesson 13.1 predicted with them. Sometimes the model is hard to write down: a hand closing on a soft object, a legged robot on loose gravel, a controller that acts on camera images. **Reinforcement learning** (RL) learns behaviour from experience instead: the robot acts, collects reward, and improves its policy from what happened. It does not need to know why.

This lesson builds the main ideas from first principles, in NumPy, on two tasks small enough to understand completely. A torque-limited pendulum must swing itself up, and the cart-pole of 6.2 must balance, where LQR gives the answer to compare against. Along the way it shows what RL costs, and the ways it fails.

> **Learning objectives.** By the end of this lesson you can:
> - state a control task as a Markov decision process, and write the Bellman equation for its values
> - solve a small task exactly by value iteration when the model is known
> - learn without a model by Q-learning, and explain why exploration and reward design decide whether it learns
> - derive the REINFORCE policy gradient, and say why a baseline matters
> - train a linear feedback policy by random search and compare it with LQR
> - recognize reward hacking, and use domain randomization to make a learned policy robust

---

## 1. The problem: a Markov decision process

At each step $t$ the robot is in a **state** $s_t$, takes an **action** $a_t$, receives a **reward** $r_t$, and moves to $s_{t+1}$ according to the dynamics $P(s_{t+1} \mid s_t, a_t)$. A **policy** $\pi$ chooses actions from states. The goal is to maximize the **discounted return**

$$
G_t = r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \cdots = \sum_{k \ge 0} \gamma^k r_{t+k}, \qquad 0 \le \gamma < 1.
$$

The discount $\gamma$ sets how far ahead the robot cares: rewards fade over about $1/(1-\gamma)$ steps. With $\gamma = 0.99$ and a 50 ms step, that is 100 steps, or 5 s.

The **value** of a state, $V^\pi(s) = \mathbb E[G_t \mid s_t = s]$, is the return expected from it; the **action value** $Q^\pi(s, a)$ is the same, having taken action $a$ first. The optimal values satisfy the **Bellman optimality equation**:

$$
V^\star(s) = \max_a \Bigl[ r(s, a) + \gamma \sum_{s'} P(s' \mid s, a)\, V^\star(s') \Bigr],
\qquad \pi^\star(s) = \arg\max_a \bigl[ \cdots \bigr].
$$

The best value now is the best immediate reward plus the discounted best value of where you land. LQR's Riccati equation is this equation for linear dynamics and quadratic rewards; MPC solves it over a finite horizon at every step. RL keeps the equation and drops the requirement to know $P$.

## 2. With a model: value iteration

The pendulum (1 kg, 1 m, angle measured from upright) can apply at most 3 N·m. Holding it out sideways takes 9.8 N·m, so it cannot lift itself directly. It has to swing back and forth, gaining energy each time. Nobody tells it that.

Put a grid over the state (angle, angular speed). From each node and each of 5 torques, simulate one 50 ms step. The landing point falls between nodes, so share it among the 4 surrounding nodes with **bilinear interpolation weights**; that turns the continuous system into a table of transitions (exercise 1). Then apply the Bellman equation as an update to every node, over and over (exercises 3 and 4):

$$
V_{k+1}(s) = \max_a \Bigl[ r(s, a) + \gamma \sum_{s'} P(s' \mid s, a)\, V_k(s') \Bigr].
$$

This is **value iteration**. Each sweep shrinks the error by at least a factor $\gamma$, so it always converges. The reward is either **shaped**, $-(\theta^2 + 0.1\,\omega^2 + 0.01\,u^2)\,\Delta t$, or **sparse**, 1 near upright and still, and 0 everywhere else. From hanging, with the action chosen by looking one step ahead on $V$:

| Grid | Reward | States | Sweeps | Time | Swing-up from hanging |
|---|---|---|---|---|---|
| 21 × 21 | shaped | 441 | 788 | 0.1 s | never settles (ends 9° off) |
| 41 × 41 | shaped | 1 681 | 606 | 0.2 s | upright after 6.50 s |
| 81 × 81 | shaped | 6 561 | 493 | 2.5 s | upright after 5.45 s |
| 41 × 41 | sparse | 1 681 | 1 147 | 0.2 s | upright after 5.95 s |

The policy that emerges pumps energy in, two or three swings, and catches the pendulum at the top. Nobody programmed swings; they fall out of maximizing the return. The sparse reward works as well as the shaped one, because with a model, value iteration propagates even a rare reward back to every state, one sweep at a time. A coarse grid can't represent the delicate catch at the top.

Grids don't scale: 41 nodes per dimension is 1 681 states in 2D and $41^6 \approx 5 \times 10^9$ for a 6-dimensional state. This is the **curse of dimensionality**, and it is why practical RL replaces tables with function approximators such as neural networks.

## 3. Without a model: Q-learning

Now take the model away. The learner sees only its own experience: state, action, reward, next state. **Q-learning** keeps a table $Q(s, a)$ and nudges it towards the Bellman target after every step (exercise 6):

$$
Q(s, a) \leftarrow Q(s, a) + \alpha \Bigl[ \underbrace{r + \gamma \max_{a'} Q(s', a')}_{\text{target}} - Q(s, a) \Bigr].
$$

The bracket is the **temporal-difference (TD) error**: how much better or worse things went than $Q$ predicted. To learn about actions it doesn't yet favour, the learner must **explore**. With **ε-greedy** it takes a random action with probability ε and the best-looking one otherwise (exercise 5).

The simulation runs 128 pendulums at once on a 41 × 41 grid with 3 torques, in 10 s episodes, with ε = 0.1 and α = 0.2. Every 1 280 episodes the greedy policy is tested from hanging:

| Reward | Episodes start | First swing-up after | Tests passed | Last test |
|---|---|---|---|---|
| shaped | hanging down | 3 840 episodes | 5 of 10 | upright at 9.4 s |
| shaped | anywhere | 10 240 episodes | 1 of 10 | failed |
| sparse | hanging down | **never** | 0 of 10 | failed |
| sparse | anywhere | 6 400 episodes | 3 of 10 | upright at 8.5 s |

Three lessons:

- **Experience is expensive.** The first swing-up took 3 840 ten-second episodes: almost 11 hours of a real pendulum swinging, against no experience at all for value iteration with the model.
- **Exploration decides everything with a sparse reward.** From hanging, random flailing almost never reaches the top, so the reward is never seen and there is nothing to learn from. In the tool, only 9 % of the states are ever visited. Starting episodes anywhere puts some of them next to the reward. Shaping the reward gives a learning signal everywhere instead.
- **Learning is unsteady.** A policy that passed one test can fail the next. Every update to one state's values can change the greedy choice along the whole swing, and ε-greedy keeps stirring.

## 4. Rewards say what you want, and only that

The reward is the whole specification. Shaping it helps learning (section 3), but it also changes what is optimal unless done with care. **Potential-based shaping**, adding $\gamma \Phi(s') - \Phi(s)$ for some function $\Phi$ of the state, is the form that provably leaves the optimal policy unchanged.

Worse, whatever the reward leaves out, the learner is free to get wrong. Train a cart-pole balancer (section 5) with a reward on the pole angle only, then run it for 20 s on a gentle slope, a constant 1 N push:

| Reward | Gains $(x, \dot x, \theta, \dot\theta)$ | Pole | Cart ends at |
|---|---|---|---|
| angle only | (0.57, 6.14, 36.8, 14.5) | balanced | **−1.51 m** |
| angle and position | (6.16, 9.86, 44.8, 15.9) | balanced | −0.16 m |

Both keep the pole up. But rewarded only for the angle, the learner had no reason to care where the cart is, and its gain on position is whatever the search happened to leave behind. To cancel the 1 N push, the controller must see the cart displaced by $1\ \text{N} / k_x$: 1.8 m for the weak gain, 0.16 m for the other. (On other seeds the gain even comes out negative, and the cart runs away.) This is **reward hacking**, a mild case. Learned behaviour is only as good as the reward that specified it.

## 5. Policy search

Instead of learning values, search directly over the parameters of a policy. For the cart-pole, a linear policy $u = \theta^\top x$ has four parameters; LQR is one particular $\theta$. The reward is the negative of 6.2's cost, $-(x^\top Q x + R u^2)\,\Delta t$, minus 1 per step after a fall, over 5 s episodes starting up to 10° over.

**REINFORCE** (the policy-gradient method) makes the policy random, $u \sim \mathcal N(\theta^\top x, \sigma^2)$, so that the expected return is a smooth function of $\theta$. Its gradient can be estimated from episodes alone:

$$
\nabla_\theta J = \mathbb E\Bigl[ \sum_t \nabla_\theta \log \pi(u_t \mid x_t)\, (G_t - b_t) \Bigr],
\qquad \nabla_\theta \log \pi = \frac{u_t - \theta^\top x_t}{\sigma^2}\, x_t.
$$

Actions that were followed by better-than-usual returns become more likely. Subtracting a **baseline** $b_t$ (here the average return-to-go at step $t$) doesn't change the expectation, since $\mathbb E[\nabla \log \pi] = 0$, but it removes most of the noise (exercises 8–10).

**Random search** (ARS, exercise 11) is even simpler. Perturb $\theta$ in random directions $\delta_i$, run one episode with $\theta + \nu\delta_i$ and one with $\theta - \nu\delta_i$, and step towards the better side of the best directions, scaled by the spread of their returns.

Average return over 200 test starts (higher is better):

| Method | After 400 episodes | 800 | 1 600 | 2 400 |
|---|---|---|---|---|
| Random search (ARS) | −2.69 | −0.607 | −0.268 | −0.256 |
| REINFORCE, with a baseline | −2.51 | −0.668 | −0.330 | −0.276 |
| REINFORCE, no baseline | −99.0 | −100.4 | −90.6 | −84.6 |
| LQR, from the model | −0.216 | | | |

The learned gains were (6.16, 9.86, 44.8, 15.9) for ARS and (0.76, 4.90, 32.9, 8.10) for REINFORCE, against LQR's (2.32, 3.32, 33.7, 7.02). Both learners get within about 25 % of LQR's return after 1 600–2 000 episodes, 2–3 hours of balancing, with different gains: near the optimum the return is flat, and many gains balance about equally well. Without a baseline, REINFORCE's gradient is buried in noise and it never learns. Random search, with no gradients at all, is competitive with the policy gradient for small linear policies. Mania, Guy and Recht (2018) showed the same on much larger benchmarks.

## 6. From simulation to reality: domain randomization

Learning needs so much experience that it is nearly always done in simulation, and the simulator is never exactly right. A policy can exploit the simulator's particular quirks. Test the cart-pole policies on poles they were never trained on (share of 200 episodes still balanced after 5 s):

| Policy | 0.2 kg, 0.5 m (nominal) | 0.6 kg, 0.5 m | 1.0 kg, 0.5 m | 0.2 kg, 0.25 m | 0.2 kg, 1.2 m | 1.0 kg, 1.2 m |
|---|---|---|---|---|---|---|
| LQR (nominal model) | 100 % | 100 % | 100 % | 100 % | 100 % | 21 % |
| ARS, trained on the nominal pole | 100 % | 100 % | 100 % | **0 %** | **8 %** | 0.5 % |
| ARS, trained on random poles | 100 % | 100 % | 100 % | 97 % | 100 % | 93 % |

Trained on one pole, the learner found high gains that work for that pole and fail badly on a shorter one. **Domain randomization** trains on a different random pole (0.1–0.6 kg, 0.3–0.8 m) in every episode. The policy can't exploit any one of them, so it learns something that works across them all, and here it carries over to poles outside the training range. The same idea, randomizing masses, friction, delays, sensor noise and visuals, is how policies trained in simulation are made to work on real robots. LQR, a gentle design from the model, happens to be robust to most of these too.

## 7. What it cost, and when to use it

| Method | Swing-up | Balancing |
|---|---|---|
| Model-based (value iteration, LQR) | a model, no experience | a model, no experience |
| Model-free (Q-learning; ARS, REINFORCE) | 3 840 episodes ≈ 10.7 h | 1 600–2 000 episodes ≈ 2–3 h |

Model-free RL pays for not knowing the model in experience. In simulation that is cheap. On hardware it is slow and risky: an exploring robot falls, hits things and wears out. Where a good model exists, LQR and MPC are faster to design, need no training, and come with guarantees.

RL earns its place when the model is hard to write but easy to simulate, as with contact-rich manipulation and legged locomotion, or when the policy must act on raw sensor data. Modern **deep RL** keeps the ideas of this lesson and replaces the tables and linear policies with neural networks: DQN is Q-learning with a network, and PPO and SAC are policy-gradient and actor-critic methods. Trained in randomized simulation, such policies now walk, run and manipulate on real robots.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the RL Lab](tool.html) (works on the course website). **Values**: value iteration on the pendulum, sweep by sweep. Watch the value spread out from the top along the swing-up paths, click any state to swing up from it, and change the reward, the discount, the torque limit and the grid. **Q-learning**: 64 pendulums learning a Q table live, with a test from hanging every 640 episodes; switch between shaped and sparse rewards and between starting from hanging and starting anywhere. **Policy search**: random search or REINFORCE learning the cart-pole's gains against LQR; leave the cart's position out of the reward, then tilt the floor.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| A discount too small for the task | Learned values too small to tell apart in the noise; no long-term strategy is found | Make $1/(1-\gamma)$ steps cover the time the task takes |
| A sparse reward with random exploration | Nothing is ever learned | Shape the reward (potential-based), start episodes in varied states, or use a curriculum |
| A reward that leaves out something you care about | A policy that "works" in an unwanted way | Write down every requirement; watch the learned behaviour, not just the return |
| REINFORCE without a baseline | Learning stalls in noise | Subtract a baseline (the mean return, or a learned value function) |
| Judging a method on one run | Conclusions that don't repeat | Report several seeds; RL results vary widely |
| Testing only on the training conditions | A policy that fails on the real robot | Randomize the simulator during training; test on conditions it never saw |
| Exploring freely on hardware | Damage, falls | Train in simulation; on hardware, add safety limits and fall back to a known controller |
| Using RL where a model-based design would do | Hours of training for what LQR gives in a line | Use LQR or MPC when the model is good; use RL for what they can't handle |

---

## Check your understanding

<details>
<summary>1. With γ = 0.8, rewards 100 steps (5 s) ahead are weighted 0.8¹⁰⁰ ≈ 2 × 10⁻¹⁰. Yet value iteration with the sparse reward still swings the pendulum up. How, and why is a small γ still a problem for learners?</summary>

Value iteration works with exact values from the model. A reward 5 s away is weighted almost nothing, but the weight is not zero, and the action that leads towards it still has a slightly higher value than the others, so the argmax still picks the swing. (It does: upright in 4.8 s.) A learner estimates its values from noisy, finite experience. Differences of $10^{-10}$ are far below that noise, so for a learner the far future effectively vanishes, and it can't discover a strategy whose payoff comes seconds later. Choose $\gamma$ so that $1/(1-\gamma)$ steps cover the time the task takes.

</details>

<details>
<summary>2. Value iteration learned from the sparse reward easily; Q-learning from hanging never did. Why the difference?</summary>

Value iteration updates every state from the model at every sweep, so the reward near the top flows backwards through the transitions to every state, whether or not anything ever "visited" it. Q-learning only updates the states it actually visits. Starting from hanging, ε-greedy wandering almost never reaches the top, so it never sees a non-zero reward, and every Q value stays zero. With a model, exploration is free; without one, it is the hard part.

</details>

<details>
<summary>3. Why doesn't subtracting a baseline bias the REINFORCE gradient?</summary>

For a baseline $b$ that doesn't depend on the action, $\mathbb E[\nabla_\theta \log \pi(u \mid x)\, b] = b \int \nabla_\theta \pi(u \mid x)\, du = b\, \nabla_\theta \int \pi(u \mid x)\, du = b\, \nabla_\theta 1 = 0$. The term has zero mean but not zero variance; a good baseline cancels much of the variance of $G_t$. In the simulation, REINFORCE without one never learned at all.

</details>

<details>
<summary>4. The angle-only policy has a position gain of 0.57 N/m. Where does the cart settle on a 1 N slope, and how would you fix it?</summary>

At rest, with the pole upright, the controller's force must cancel the push: $0.57\,x = -1$, so $x \approx -1.75$ m. The simulation's cart was at −1.51 m after 20 s and still creeping. Put the cart's position into the reward (and the gain grows to 6.2: 0.16 m), or, for a sustained push, add an integral of position to the state. The real fix is to write a reward that says everything you want.

</details>

<details>
<summary>5. You have a good model of a robot arm and need a fast, safe tracking controller. Should you use RL?</summary>

Probably not. With a good model, LQR, computed torque (Lesson 6.3) or MPC give a controller directly, with stability and constraint guarantees, and with no training. RL would spend hours of experience to approximate what the model gives for free. RL is the better tool when the model is unknown or intractable (contacts, deformable objects, rough terrain), when the policy must act on images, or as a refinement on top of a model-based controller.

</details>

---

## Your turn

### 1. Run the simulation
```bash
python modules/13-advanced-control/02-reinforcement-learning/sim/rl_sim.py
```

It prints all six acts (about a minute and a half) and then animates:

- the value function of the pendulum, with the swing-up it produces traced across it, and the pendulum itself
- the cart-pole learning curves of random search and REINFORCE against LQR
- the angle-only and angle-and-position policies balancing on a slope for 20 s, one drifting away

Try:

```bash
# just the numbers
python modules/13-advanced-control/02-reinforcement-learning/sim/rl_sim.py --headless

# another run: RL results vary from run to run
python modules/13-advanced-control/02-reinforcement-learning/sim/rl_sim.py --seed 2

# save the animation
python modules/13-advanced-control/02-reinforcement-learning/sim/rl_sim.py --save rl.gif
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/13-advanced-control/02-reinforcement-learning
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `interp_weights` | A continuous state as grid weights |
| 2 | `grid_index` | The nearest grid node |
| 3 | `bellman_backup` | One Bellman update |
| 4 | `value_iteration` | Solving a known MDP |
| 5 | `epsilon_greedy` | Exploration |
| 6 | `q_learning_update` | Learning from transitions |
| 7 | `discounted_return` | $G = \sum \gamma^t r_t$ |
| 8 | `returns_to_go` | $G_t$ for every step |
| 9 | `gaussian_logprob_grad` | The score function |
| 10 | `reinforce_gradient` | The policy gradient, with a baseline |
| 11 | `ars_update` | Augmented random search |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- R. S. Sutton and A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed., MIT Press, 2018 (free online).
- D. P. Bertsekas, *Reinforcement Learning and Optimal Control*, Athena Scientific, 2019.
- B. Recht, "A tour of reinforcement learning: the view from continuous control", *Annual Review of Control, Robotics, and Autonomous Systems*, 2, 2019.
- H. Mania, A. Guy and B. Recht, "Simple random search of static linear policies is competitive for reinforcement learning", *NeurIPS*, 2018.
- R. J. Williams, "Simple statistical gradient-following algorithms for connectionist reinforcement learning", *Machine Learning*, 8, 1992.
- C. J. C. H. Watkins and P. Dayan, "Q-learning", *Machine Learning*, 8, 1992.
- A. Y. Ng, D. Harada and S. Russell, "Policy invariance under reward transformations: theory and application to reward shaping", *ICML*, 1999.
- J. Tobin et al., "Domain randomization for transferring deep neural networks from simulation to the real world", *IROS*, 2017.
- J. Kober, J. A. Bagnell and J. Peters, "Reinforcement learning in robotics: a survey", *International Journal of Robotics Research*, 32(11), 2013.

**Previous:** [13.1 Model Predictive Control](../01-mpc/) · **Next:** [13.3 Imitation learning](../03-imitation-learning/)
