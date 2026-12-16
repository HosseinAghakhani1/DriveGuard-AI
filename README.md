# DriveGuard-AI

**Physics-informed multimodal vehicle trajectory forecasting and probabilistic collision risk assessment**

Independent research prototype | Python / PyTorch | Synthetic traffic benchmark

## Overview

DriveGuard-AI investigates lightweight vehicle motion forecasting for autonomous driving and advanced driver-assistance research. V18 combines six physics-based motion hypotheses with learned trajectory residuals, recurrent temporal encoding, inter-agent attention, probabilistic mode scoring, collision-risk estimation and conformal uncertainty quantification.

## Results — V18, seed 42

Training: 20,000 synthetic scenes, 100 epochs. Evaluation: 256 independent synthetic test scenes, six vehicles per scene, 12 observations and 25 future steps at 0.2 s intervals (5 s forecast). The checkpoint is selected by validation Miss Rate.

| Model | minADE (m) | minFDE (m) | Miss Rate |
|---|---:|---:|---:|
| Constant velocity | 2.613 | 5.810 | 81.32% |
| Six-mode physics baseline | 2.117 | 4.954 | 59.38% |
| DriveGuard V18 | **0.434** | **0.781** | **8.66%** |

Best validation Miss Rate: 7.94%. Test Miss Rate is distinct from validation performance. Relative test Miss Rate reduction against the physics baseline: 85.42%.

![Baseline comparison](baseline_comparison.jpg)

## Architecture

```mermaid
flowchart TD
 A[Observed vehicle trajectories] --> B[Six kinematic hypotheses]
 A --> C[Handcrafted interaction features]
 A --> D[GRU and four-head agent attention]
 B --> E[Learned polynomial and acceleration residuals]
 C --> E
 D --> E
 D --> F[Mode probability head]
 E --> G[Six future trajectories]
 G --> H[Monte Carlo collision risk]
 F --> H
 G --> I[Conformal uncertainty regions]
```

The probabilistic configuration includes a GRU with 32 hidden units and four-head attention, even when the separate temporal CLI flag is false. It is not a full Transformer. The model contains 31,478 trainable parameters.

## Mathematical framework

All positions below are two-dimensional. Forecasts are relative to the last observed position. The time step is 0.2 s, the wheelbase is 2.7 m, and the forecast contains 25 steps.

### Kinematic motion hypotheses

$$
v_{t+1}=\operatorname{clip}(v_t+a_k\Delta t,0,35)
$$

$$
\bar v_t=\frac{v_t+v_{t+1}}{2},\qquad \Delta\psi_t=\frac{\bar v_t}{L}\tan(\delta_k)\Delta t
$$

$$
\psi_{t+1}=\psi_t+\Delta\psi_t
$$

$$
x_{t+1}=x_t+\bar v_t\Delta t\cos(\psi_t+\Delta\psi_t/2)
$$

$$
y_{t+1}=y_t+\bar v_t\Delta t\sin(\psi_t+\Delta\psi_t/2)
$$

Here a and delta denote the acceleration and steering hypotheses, respectively. Speed is bounded in m/s.

### Learned trajectory corrections

The shared, mode-specific and temporal polynomial corrections can be combined into two vector coefficients. The acceleration residual is obtained from interpolated knots and bounded using tanh.

$$
\widehat{p}_{i,k,t}=p^{\mathrm{phys}}_{i,k,t}+c_{i,k,1}\tau_t+c_{i,k,2}\tau_t^2+r_{i,k,t}
$$

$$
r_{i,k,t}=(\Delta t)^2\sum_{j=1}^{t}\left(\sum_{s=1}^{j}a^{\mathrm{res}}_{i,k,s}-\frac{a^{\mathrm{res}}_{i,k,j}}{2}\right)
$$

Here tau is elapsed forecast time. Mode probabilities are obtained by softmax of learned logits.

$$
\pi_{i,k}=\frac{\exp(\ell_{i,k})}{\sum_{j=1}^{6}\exp(\ell_{i,j})}
$$

### Forecasting metrics and training objective

Let N denote the number of evaluated vehicle trajectories, T = 25, and K = 6. Define the Euclidean displacement error:

$$
e_{i,k,t}=\left\lVert\widehat{p}_{i,k,t}-p_{i,t}\right\rVert_2
$$

$$
\mathrm{minADE}=\frac{1}{N}\sum_{i=1}^{N}\min_{1\le k\le K}\frac{1}{T}\sum_{t=1}^{T}e_{i,k,t}
$$

$$
\mathrm{minFDE}=\frac{1}{N}\sum_{i=1}^{N}\min_{1\le k\le K}e_{i,k,T}
$$

$$
\mathrm{MR}=\frac{1}{N}\sum_{i=1}^{N}\mathbf{1}\left[\min_{1\le k\le K}e_{i,k,T}>2\right]
$$

The indicator equals one when the best endpoint error exceeds two meters. MR is multiplied by 100 for percentage reporting.

$$
k_i^*=\arg\min_k\frac{1}{T}\sum_{t=1}^{T}e_{i,k,t}
$$

$$
\mathcal{L}=\mathrm{minADE}+0.2\,\mathrm{minFDE}-\frac{0.1}{N}\sum_{i=1}^{N}\log\pi_{i,k_i^*}
$$

The training objective uses batch averages. ADE and FDE minima may correspond to different modes. Mode-zero test ADE and FDE are 1.554 m and 3.855 m; best-of-six metrics do not measure single-mode accuracy.

## Learning curves

![Validation Miss Rate](miss_rate.jpg)

![Validation minADE](minADE.jpg)

![Validation minFDE](minFDE-1.jpg)

## Collision risk and calibration

Monte Carlo sampling combines learned per-agent mode probabilities with residual uncertainty. A scene is flagged as a collision event when any unordered vehicle pair crosses the disc-distance threshold at a sampled future step. Independent agent sampling approximates joint behavior.

| Synthetic condition | Recall | False positive rate | Brier score |
|---|---:|---:|---:|
| Nominal | 93.02% | 56.47% | 0.173 |
| Distribution shift | 35.71% | 17.98% | 0.114 |
| Stress | 92.54% | 55.56% | 0.170 |

![Collision risk](collision_risk.jpg)

![Probability calibration](calibration.jpg)

The raw Monte Carlo risk is the fraction of sampled joint futures containing at least one collision. The disc-distance threshold is 2.5 m, and the event is checked at discrete forecast steps.

$$
\widehat{q}=\frac{1}{M}\sum_{s=1}^{M}\mathbf{1}\left[\min_{i<j,t}\left\lVert P_{i,t}^{(s)}-P_{j,t}^{(s)}\right\rVert_2<2.5\right]
$$

Brier score is the mean squared error between calibrated event probabilities and binary outcomes.

$$
\mathrm{BS}=\frac{1}{N}\sum_{i=1}^{N}(q_i-y_i)^2
$$

Here N counts evaluation scenes, rather than vehicles. Risk calibration uses a separate nominal/stress mixture; event prevalence may differ from deployment.

## Conformal uncertainty

Scene-level nonconformity is computed as the maximum over vehicles of the minimum over modes of the maximum temporal displacement error. A finite-sample corrected calibration quantile defines the prediction radius.

$$
S_j=\max_i\min_k\max_t e_{j,i,k,t}
$$

$$
m=\lceil(n+1)(1-\alpha)\rceil,\qquad q=S_{(m)}
$$

Here n is the calibration scene count, alpha = 0.05, and the scores are sorted in ascending order. If m exceeds n, the implementation returns an infinite radius.

| Metric | Observed value |
|---|---:|
| Scene coverage | 96.88% |
| Scene radius | 4.584 m |
| Fixed-agent coverage | 98.05% |
| Fixed-agent radius | 3.873 m |

Coverage is empirical on synthetic data, not a guarantee under arbitrary distribution shift.

## Computational performance

| Metric | Result |
|---|---:|
| Trainable parameters | 31,478 |
| Median CPU latency, batch of 32 scenes | 6.33 ms |
| P95 CPU batch latency | 6.45 ms |
| Batched forecasting throughput | 5,054 scenes/s |

Timing excludes data loading and collision-risk Monte Carlo. These figures are not end-to-end vehicle-system latency.

## Reproduce the benchmark

Requires Python 3.10+ and PyTorch. From the repository root:

```bash
pip install torch
python DriveGuard_Integrated_v18.py --probabilistic --epochs 100 --train 20000 --eval 256 --risk-cal 1024 --batch 32 --seed 42 --output results
```

For a quick smoke test, use `--epochs 1 --train 128 --eval 32 --risk-cal 64`. The full benchmark generates `metrics.json`, `dashboard.html`, `best.pt` and `checkpoint.pt` in the output directory. Training, validation, calibration, risk calibration and test scenes use separate generator seed ranges. Hardware and library versions can affect reproducibility.

## Limitations

- Synthetic two-lane traffic only; real-world generalization has not been established.
- Simplified disc collision geometry and independent agent sampling.
- High false positive rates and low collision recall under distribution shift.
- Conformal regions can be wide; coverage alone does not establish practical usefulness.
- Best-of-six trajectory metrics do not establish probability ranking accuracy or collision safety.
- Research prototype only; not validated for safety-critical deployment.

## Selected related work

These publications provide scientific context, not claims of complete reproduction.

- Chai et al., *MultiPath: Multiple Probabilistic Anchor Trajectory Hypotheses for Behavior Prediction*, CoRL, PMLR 100 (2020). https://proceedings.mlr.press/v100/chai20a.html
- Farid et al., *Task-Relevant Failure Detection for Trajectory Predictors in Autonomous Vehicles*, CoRL, PMLR 205 (2023). https://proceedings.mlr.press/v205/farid23a.html
- Angelopoulos and Bates, *Conformal Prediction: A Gentle Introduction* (2023). https://doi.org/10.1561/2200000101
- Ovadia et al., *Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift*, NeurIPS (2019). https://arxiv.org/abs/1906.02530

## Author

Hossein Aghakhani — independent student research project.
