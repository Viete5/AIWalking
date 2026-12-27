![KINESIS — Learning to Walk](docs/assets/banner.png)

# KINESIS

**Can a virtual human learn to walk without seeing a single step?**

KINESIS is a desktop lab for learning joint control by trial and error in MuJoCo. After 1,001,472 PPO decisions the planar agent travelled **12.00 m in 12 seconds** on average on level ground. The free 3D model has demonstrated standing balance.

![Python](https://img.shields.io/badge/Python-3.12-243342?style=flat-square) ![PyTorch](https://img.shields.io/badge/PyTorch-2.16-243342?style=flat-square) ![MuJoCo](https://img.shields.io/badge/MuJoCo-3.17-243342?style=flat-square) ![Gymnasium](https://img.shields.io/badge/Gymnasium-1.4-243342?style=flat-square) ![Reinforcement Learning](https://img.shields.io/badge/RL-PPO-327361?style=flat-square) [![Tests](https://img.shields.io/badge/Tests-pytest-243342?style=flat-square)](tests)

[Русский](README.md) · **English**　 /　 [Start](#start) · [Results](#results) · [Controls](#keys) · [Documentation](#docs)

![Three real checkpoints in independent environments](docs/assets/animations/learning.gif)

| Random weights | Intermediate policy | Planar walking |
|:---:|:---:|:---:|
| 0 decisions | 200,704 decisions | 1,001,472 decisions |

All three worlds start from the same state. STOP freezes the terminal frame of a fall. [Watch the final gait](docs/assets/animations/walking.gif).

## 01 · About

Walking requires temporarily giving up a reliable base of support. A late touchdown can lead to a fall. A premature one can leave the agent stuck in place. The network observes pose, motion and contacts and chooses joint targets. The root has no motor. Ground reaction forces and gravity determine the motion of the body.

## 02 · From falling to walking

At 200,704 decisions the policy was already surviving almost the entire episode. It covered 5.89 m in 11.92 s but rarely brought the trailing foot ahead. Survival alone would have missed that failure.

One early run consistently led with the same foot. Paying for each alternating touchdown then led to rapid short steps. The current bounded bonus considers forward foot separation. The policy decides when to lift a foot and how to coordinate the joints. No clock or reference trajectory specifies a gait.

## 03 · Capabilities

| Goal | Tools |
|---|---|
| Inspect dynamics | Two original MJCF models, PD or direct torque, collision shapes and force vectors |
| Train a policy | PPO, vector environments, curriculum, domain randomization and TensorBoard |
| Challenge balance | Point forces, wind, impulses, slopes, adjustable friction and mass |
| Study motion | Centre of mass, support boundary, joint work, live plots, CSV and JSON |
| Compare outcomes | 2–4 agents, shared commands, six protocols, MP4 |

## 04 · Gallery

| Playground | Analytics |
|:---:|:---:|
| ![Playground](docs/assets/screenshots/playground.png) | ![Analytics](docs/assets/screenshots/analytics.png) |
| **Training** | **Overview** |
| ![Training](docs/assets/screenshots/training.png) | ![Overview](docs/assets/screenshots/main.png) |

The training preview runs separate evaluation environments with recent weights. [Synchronized comparison](docs/assets/screenshots/comparison.png).

## 05 · Learning loop

```mermaid
flowchart LR
    O[Observation] --> A[Actor]
    A --> J[Actuators]
    J --> M[MuJoCo]
    M --> S[Next state]
    S --> O
    S --> R[Reward]
    O --> V[Critic]
    R --> P[GAE and PPO]
    V --> P
    P -.-> A
    P -.-> V
```

## 06 · Physical models

![Joint degrees of freedom](docs/assets/diagrams/humanoid.png)

| Parameter | Planar | Humanoid |
|---|---:|---:|
| Bodies excluding world | 8 | 12 |
| Joint elements including root | 9 | 22 |
| Unactuated root axes | 3 | 6 |
| Actuated axes | 6 | 21 |
| Mass | 71.5 kg | 72 kg |
| Nominal shell height | 1.77 m | 1.77 m |
| Physics / control | 250 / 50 Hz | 250 / 50 Hz |

The 3D model uses one six-axis free joint. The planar model constrains lateral motion. [Inertia, dimensions and torque limits](docs/physics.md).

## 07 · Neural network

Observations cover pelvis height, trunk orientation, velocities, joint positions, contact state, previous action, command and terrain samples. Absolute forward position is hidden. The Actor chooses normalized actions and the Critic estimates discounted return. PPO reuses a rollout across several epochs while limiting the incentive for large policy changes.

```mermaid
flowchart LR
   N["42 / 87 inputs"] --> X["VecNormalize"]
   X --> A["H · Tanh → H · Tanh"]
   X --> B["H · Tanh → H · Tanh"]
   A --> C["Actor · 6 / 21"]
   B --> D["Critic · 1"]
```

H = 128 for Planar and 256 for Humanoid. Playback uses the distribution mean with frozen observation statistics. [Training and GAE](docs/reinforcement_learning.md).

## 08 · Mathematics

![Dynamics, PD, PPO, COM and work](docs/assets/diagrams/equations.png)

<details>
<summary>LaTeX source</summary>

```math
M(q)\dot v+c(q,v)=S^T\tau+J^Tf+Q_{\mathrm{ext}}
```

```math
\tau=\operatorname{clip}(K_p(q^*-q)-K_d\dot q,-\tau_{\max},\tau_{\max})
```

```math
r_t=\Delta t\sum_i w_i f_i
```

```math
L^{\mathrm{clip}}=\mathbb E_t[\min(\rho_t\hat A_t,\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t)]
```

```math
r_{\mathrm{COM}}=\frac{\sum_i m_i r_i}{\sum_i m_i},\qquad W=\int\sum_i|\tau_i\dot q_i|\,dt
```

</details>

M is the mass matrix, S selects actuated axes and J is the contact Jacobian. The policy supplies q∗ and PD computes a bounded torque. Weighted terms fᵢ contribute over a control interval Δt. In PPO, ρ is the new to old action probability ratio and Â is estimated advantage. The last line defines centre of mass and absolute mechanical work. Metabolic cost is outside the model. [Reward terms](docs/reward_function.md).

## 09 · Curriculum

| Stages | Tasks |
|---|---|
| 1–2 | Balance and weight transfer |
| 3–4 | Slow progress and walking at 1 m/s |
| 5–7 | Variable commands, disturbances and terrain |

Independent evaluation gates progression. The planar demo trained directly at stage 4. [Thresholds and ranges](docs/curriculum.md).

<a id="results"></a>

## 10 · Results

![Evaluation during training](docs/assets/plots/evaluation.png)

Each plot point averages six validation episodes. The separate test below uses seeds 81000–81099, a target of 1 m/s, level ground and a 12 s horizon. The rows represent three snapshots of **one training run** with seed 7.

| PPO decisions | Distance, m | Time, s | Speed MAE, m/s | Falls | Success |
|---|---:|---:|---:|---:|---:|
| [0](docs/results/initial.json) | −0.32 | 2.06 | 1.213 | 100/100 | 0/100 |
| [200,704](docs/results/early.json) | 5.89 | 11.92 | 0.506 | 2/100 | 0/100 |
| [1,001,472](docs/results/walker.json) | 12.00 | 12.00 | 0.077 | 0/100 | 100/100 |

Minimum final distance was 11.46 m. Left and right contact fractions were 60.6% and 57.2%, with 17.8% double support and 0.05% flight. Mean slip was 0.059 m/s and work was 2.62 kJ. Success requires surviving the horizon, covering 10 m, using both feet and meeting [error, flight and slip thresholds](docs/curriculum.md).

**3D** · [Standing balance](docs/results/balance.json) after 163,840 decisions lasted 12 s in 20/20 episodes. The [weight transfer policy](docs/results/transfer.json) stayed nearly stationary. [Direct walking training](docs/results/direct.json) reached 2.05 m on average after 753,664 decisions with falls in 20/20 tests. Stable spatial walking remains open.

**Apple Silicon** · A [short benchmark](docs/results/benchmark.json) with four environments measured 5,098 decisions/s on CPU and 903 on MPS. The main run including evaluation and snapshots took 222 s. Performance and learning outcomes depend on hardware and seed. [Research protocols and impulse tests](docs/experiments.md).

<a id="start"></a>

## 11 · Quick start

Install Git and [uv](https://docs.astral.sh/uv/). Video export needs FFmpeg with libx264. The app runs locally after setup.

```bash
git clone https://github.com/Viete5/AIWalking.git
cd AIWalking
uv sync
uv run kinesis
```

The app opens with the bundled planar policy. Select 3D balance or random actions in the overview. On macOS you can also use `Kinesis.command`. The interface is in Russian.

## 12 · Train your own model

```bash
uv run kinesis train --preset smoke-test --run runs/tutorial
uv run kinesis train --resume runs/tutorial/step-2048.zip --steps 4096
uv run kinesis train --preset planar-fast --steps 1000000
uv run kinesis train --preset humanoid --device cpu --envs 8
uv run kinesis evaluate --checkpoint assets/policies/walker.npz --episodes 100
uv run kinesis compare --models assets/policies/early.npz assets/policies/walker.npz
uv run kinesis experiment --name impulse --steps 400000 --seeds 7 11 23
uv run kinesis record --checkpoint assets/policies/walker.npz --output demo.mp4
```

`--steps` counts additional decisions rounded up to a full rollout. Choose a new run directory. Only resume trusted local ZIPs, which contain serialized Python objects. Bundled NPZ files support inference. Test `uv run kinesis benchmark` before selecting `--device cuda` or `--device mps`.

<a id="keys"></a>

## 13 · Controls

| Input | Action |
|---|---|
| Space, R, P | Pause, reset, impulse |
| F, C, V | Follow, cycle camera, cycle display |
| H, G, T, B | UI, grid, trails, analytics |
| F11, Esc | Full screen, back or quit |
| Left drag, right drag, scroll | Orbit, pan, zoom |
| Shift + left drag | Apply force at a picked point |

## 14 · Architecture

```mermaid
flowchart LR
    CLI --> Training
    CLI --> Lab
    Training --> Walker
    Walker --> MuJoCo
    Walker --> Reward
    Training --> Checkpoint
    Checkpoint --> Evaluation
    Checkpoint --> Lab
    Lab --> Walker
    Lab --> Analytics
    Analytics --> Export
```

Sources live under `src/kinesis`, models and weights in `assets`, YAML in `configs`. A separate process trains the policy. Local runs go into `runs` and reports into `exports`. Run [tests](tests) with `uv run pytest`.

<a id="docs"></a>

## 15 · Documentation in Russian

[User guide](docs/user_guide.md) · [Architecture](docs/architecture.md) · [Physics](docs/physics.md) · [PPO](docs/reinforcement_learning.md) · [Reward](docs/reward_function.md) · [Curriculum](docs/curriculum.md) · [Experiments](docs/experiments.md) · [Troubleshooting](docs/troubleshooting.md) · [Dependencies](docs/dependencies.md) · [Plan](IMPLEMENTATION_PLAN.md) · [Progress](PROGRESS.md)

## 16 · Limitations

The planar model cannot lose balance sideways. Its steps are short and the posture and work estimates lack human calibration. Sampling at 50 Hz can miss contact peaks. Robustness beyond level ground and transfer to real hardware remain unverified. Resume begins new episodes and does not guarantee bitwise reproducibility.

## 17 · Roadmap

- [x] Independently test planar walking over 10 m
- [x] Balance a free 3D body
- [ ] Stable spatial locomotion and turns
- [ ] Get up after falling and traverse complex obstacles
- [ ] Running and jumping

## 18 · References

- Schulman et al. · [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) · 2017
- Schulman et al. · [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438) · 2015
- Tobin et al. · [Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World](https://arxiv.org/abs/1703.06907) · 2017
- [MuJoCo](https://mujoco.readthedocs.io/en/stable/python.html) · [Gymnasium](https://gymnasium.farama.org/api/env/) · [SB3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html) · [PyTorch](https://pytorch.org/)

## 19 · Author

**[Damir Fatkhutdinov](https://github.com/Viete5)** · National Research Nuclear University MEPhI · Software Engineering
