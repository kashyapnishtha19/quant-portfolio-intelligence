# MATLAB / GNU Octave Scripts

Two production scripts mirror our core Python quantitative engines for MATLAB R2020+ (or free [GNU Octave](https://octave.org/)):

1. **`portfolio_optimizer_matlab.m`** — Loads the correlation matrix & screener exported by `run_pipeline.py`, computes analytical Markowitz Minimum-Variance & Tangency portfolios, and plots the Efficient Frontier.
2. **`monte_carlo_and_bsm.m`** — Generates 3D **Black-Scholes-Merton Call Price & Delta mesh surfaces**, runs a **5,000-path vectorized GBM Monte Carlo**, and plots the **Nelson-Siegel sovereign yield curve**.

```matlab
% Inside matlab/ directory:
run('portfolio_optimizer_matlab.m')
run('monte_carlo_and_bsm.m')
```
