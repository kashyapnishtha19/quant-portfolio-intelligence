%% =========================================================================
%  MATLAB / GNU Octave — Black-Scholes Greeks 3D Surface & Monte Carlo GBM
%  Quantitative Equity & Portfolio Intelligence Terminal
%% =========================================================================

clear; clc; close all;

% 1. 3D Black-Scholes Call Price & Delta Surface
S_vals = linspace(25000, 39000, 40);
T_vals = linspace(0.05, 1.0, 30);
[S, T] = meshgrid(S_vals, T_vals);
K = 32000; r = 0.068; sigma = 0.145;

d1 = (log(S ./ K) + (r + 0.5 * sigma^2) .* T) ./ (sigma .* sqrt(T));
d2 = d1 - sigma .* sqrt(T);
CallPrice = S .* normcdf(d1) - K .* exp(-r .* T) .* normcdf(d2);
CallDelta = normcdf(d1);

figure('Color', 'w', 'Name', 'BSM 3D Greeks Surface');
subplot(1, 2, 1);
surf(S, T*365, CallPrice, 'EdgeColor', 'none'); colorbar;
xlabel('Spot Price (S)'); ylabel('Days to Expiry'); zlabel('Call Price');
title('Black-Scholes-Merton Call Value Surface'); view(-38, 28);

subplot(1, 2, 2);
surf(S, T*365, CallDelta, 'EdgeColor', 'none'); colorbar;
xlabel('Spot Price (S)'); ylabel('Days to Expiry'); zlabel('Delta (\Delta)');
title('Call Delta Surface (\partialC / \partialS)'); view(-38, 28);

% 2. 5,000-Path Vectorized GBM Monte Carlo Simulation (5 Years)
rng(2026);
n_paths = 5000; n_steps = 60; dt = 1/12;
mu = 0.14; vol = 0.16; S0 = 1000000;
Z = randn(n_paths, n_steps);
log_r = (mu - 0.5*vol^2)*dt + vol*sqrt(dt)*Z;
paths = S0 * [ones(n_paths, 1), exp(cumsum(log_r, 2))];
terminal = paths(:, end);

fprintf('5Y MC Median Wealth: INR %.2f Lakhs | P(2x): %.1f%% | P(Loss): %.2f%%\n', ...
    median(terminal)/1e5, mean(terminal >= 2*S0)*100, mean(terminal < S0)*100);

% 3. Nelson-Siegel Yield Curve Plot
mats = linspace(0.25, 30, 120);
b0 = 7.12; b1 = -1.28; b2 = -0.35; tau = 2.65;
x = mats / tau;
y_ns = b0 + b1 * ((1 - exp(-x))./x) + b2 * ((1 - exp(-x))./x - exp(-x));

figure('Color', 'w', 'Name', 'Nelson-Siegel Yield Curve');
plot(mats, y_ns, 'LineWidth', 2.4, 'Color', [0.06 0.54 0.48]);
xlabel('Maturity (Years)'); ylabel('Yield (%)');
title('Nelson-Siegel Sovereign Term Structure (MATLAB/Octave)');
grid on;
