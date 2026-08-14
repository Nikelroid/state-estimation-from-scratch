<h1 align="center">State Estimation from Scratch</h1>

<p align="center">
  <i>A Kalman filter and an Extended Kalman filter written in NumPy —<br/>
  no filtering library, hand-derived Jacobians, and the tuning sweeps that show what the knobs do.</i>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white">
  <img src="https://img.shields.io/badge/trials-1%2C000%20Monte%20Carlo-0b5b39?style=flat">
</p>

---

## What's here

**`kalman/kalman_filter.py`** — a linear Kalman filter over a **4-state constant-jerk motion
model** with a position-only observation. Full predict/update: covariance propagation
`Σ̄ = AΣAᵀ + R`, innovation covariance `S = CΣ̄Cᵀ + Q`, gain `K = Σ̄Cᵀ/S`, and the Joseph-free
covariance update. Evaluated over **1,000 Monte Carlo trials × 100 timesteps**, with an ablation
isolating process noise (R = 0 against R = 0.1).

**`kalman/extended_kalman_filter.py`** — an EKF for **joint state-and-parameter estimation**.
The system is nonlinear in both dynamics and measurement:

```
g(x, α) = (αx, α)          dynamics — the parameter α is estimated alongside the state
h(x)    = √(x² + 1)        measurement
```

Both Jacobians (`g_jac`, `h_jac`) are derived analytically by hand and passed in, so the filter
itself stays generic — swap in a different system and its Jacobians and the same class runs.

## The results that are actually interesting

### Estimating a parameter you were never given

The EKF is not just tracking a moving state — it is recovering the unknown dynamics parameter
α at the same time. Whether that works depends almost entirely on the prior covariance you
put on α.

<p align="center"><img src="plots/ekf_sigma_tuning.png" width="640" alt="EKF tuning over 1,000 trials"/></p>

Sweeping σ_α over 1,000 trials, the final estimate's **bias falls from 0.21 at σ_α = 1 to
essentially zero once σ_α ≥ 5** — while the variance widens. That is the bias–variance tradeoff
appearing directly in a filter's tuning parameter: a tight prior refuses to move far enough from
its initial guess, a loose one converges to the truth but wanders more getting there. Neither
end is "correct"; the right choice depends on whether you need an unbiased estimate or a stable one.

<p align="center"><img src="plots/ekf_results.png" width="640" alt="EKF state and parameter estimates"/></p>

### What process noise buys you

<p align="center">
  <img src="plots/mse-error.png" width="420" alt="KF MSE, no process noise"/>
  <img src="plots/mse-error-with-noise.png" width="420" alt="KF MSE, with process noise"/>
</p>

Left: `R = 0`, the filter trusts its motion model completely. Right: `R = 0.1`. The comparison is
the point — a filter that believes its own model too much converges tightly but has no way to
recover when the model is wrong.

## Running it

```bash
pip install numpy matplotlib
python kalman/kalman_filter.py
python kalman/extended_kalman_filter.py
```

Each script runs its Monte Carlo trials and writes the figures above.

## Where this sits

This is the linear and mildly-nonlinear end of state estimation. The fully nonlinear,
multimodal end — a **2,000-particle Monte Carlo localizer** running as a ROS 1 node with the
four-component beam sensor model from *Probabilistic Robotics* — was a team lab and lives
elsewhere; the three together (KF → EKF → particle filter) are the progression I wanted to
implement end to end rather than import.

## Provenance

Coursework for USC CSCI 545 (Robotics), Fall 2025. The filter implementations, the Jacobians,
the Monte Carlo harness and the tuning sweeps are mine.

---

<p align="center">
  <a href="https://kelidari.com">kelidari.com</a> ·
  <a href="https://github.com/Nikelroid">github.com/Nikelroid</a>
</p>
