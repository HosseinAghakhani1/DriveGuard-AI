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

![Baseline comparison](baseline_comparison.png)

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

The physical hypotheses use a kinematic bicycle-style update with wheelbase 2.7 m, fixed acceleration and steering hypotheses, and bounded speed. With step size $\Delta t=0.2$ s and midpoint speed $\bar v$:

$$
\Delta\psi=\frac{\bar v}{L}\tan(\delta)\Delta t
$$

$$
p_{t+1}=p_t+\bar v\Delta t\begin{bmatrix}\cos(\psi_t+\Delta\psi/2)\\\sin(\psi_t+\Delta\psi/2)\end{bmatrix}
$$

Learned polynomial residuals and integrated piecewise-linear acceleration residuals refine the physical trajectories. For each vehicle, define $e_{k,t}=\|\hat p_{k,t}-p_t\|_2$.

$$
\mathrm{minADE}=\min_k\frac{1}{T}\sum_{t=1}^{T}e_{k,t}
$$

$$
\mathrm{minFDE}=\min_k e_{k,T}
$$

$$
\mathrm{MR}=\frac{1}{N}\sum_{i=1}^{N}\mathbf{1}[\mathrm{minFDE}_i>2\,\mathrm{m}]
$$

The implemented training objective averages the following terms over vehicles, with $k^*$ chosen by minimum ADE:

$$
\mathcal L=\mathrm{minADE}+0.2\,\mathrm{minFDE}+0.1\,\mathrm{CE}(\ell,k^*)
$$

The ADE and FDE minima may correspond to different modes. Mode-zero test ADE and FDE are 1.554 m and 3.855 m; best-of-six metrics do not measure single-mode accuracy.

## Learning curves

![Validation Miss Rate](miss_rate.png)

![Validation minADE](minADE.png)

![Validation minFDE](minFDE.png)

## Collision risk and calibration

Monte Carlo sampling combines learned per-agent mode probabilities with residual uncertainty. A scene is flagged as a collision event when any unordered vehicle pair crosses the disc-distance threshold at a sampled future step. Independent agent sampling approximates joint behavior.

| Synthetic condition | Recall | False positive rate | Brier score |
|---|---:|---:|---:|
| Nominal | 93.02% | 56.47% | 0.173 |
| Distribution shift | 35.71% | 17.98% | 0.114 |
| Stress | 92.54% | 55.56% | 0.170 |

![Collision risk](collision_risk.png)

![Probability calibration](calibration.png)

Brier score is the mean squared error between predicted event probabilities and binary outcomes. Risk calibration uses a separate nominal/stress mixture; event prevalence may differ from deployment.

## Conformal uncertainty

Scene-level nonconformity is computed as the maximum over vehicles of the minimum over modes of the maximum temporal displacement error. A finite-sample corrected calibration quantile defines the prediction radius.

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
