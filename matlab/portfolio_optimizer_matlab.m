%% =========================================================================
%  MATLAB / GNU Octave — Portfolio Optimization & Ledoit-Wolf Suite
%  Quantitative Equity & Portfolio Intelligence Terminal
%  Compatible with MATLAB R2020+ (or free GNU Octave)
%% =========================================================================

clear; clc; close all;

fprintf('=== Quant Portfolio Intelligence (MATLAB/Octave Module) ===\n');

% Load exported asset screener / correlation matrix produced by Python pipeline
corr_path = fullfile('..', 'data', 'processed', 'correlation_matrix.csv');
scr_path  = fullfile('..', 'data', 'processed', 'asset_screener.csv');

if exist(corr_path, 'file') == 2 && exist(scr_path, 'file') == 2
    T_corr = readtable(corr_path, 'ReadRowNames', true);
    T_scr  = readtable(scr_path);
    C = table2array(T_corr);
    tickers = T_corr.Properties.VariableNames;
    mu_ann = T_scr.ann_return_pct(:) / 100.0;
    vol_ann = T_scr.ann_vol_pct(:) / 100.0;
else
    fprintf('CSV outputs not found; running synthetic 8-asset fallback demo.\n');
    tickers = {'TCS','INFY','HDFCBANK','ICICIBANK','ITC','SUNPHARMA','RELIANCE','LT'};
    rng(2026);
    A = randn(8, 8); C = corrcov(A' * A + eye(8)*2);
    mu_ann  = [0.16; 0.17; 0.15; 0.19; 0.14; 0.18; 0.16; 0.18];
    vol_ann = [0.20; 0.22; 0.21; 0.24; 0.17; 0.21; 0.22; 0.23];
end

n = length(mu_ann);
rf = 0.068;
Sigma = (vol_ann * vol_ann') .* C;
Sigma = (Sigma + Sigma') / 2 + 1e-6 * eye(n);

% Analytical Unconstrained Tangency & Minimum Variance Portfolios
ones_v = ones(n, 1);
invS = inv(Sigma);
w_mvp = (invS * ones_v) / (ones_v' * invS * ones_v);
excess = mu_ann - rf;
w_tan = (invS * excess) / (ones_v' * invS * excess);

% Efficient Frontier Trace
A_ef = ones_v' * invS * ones_v;
B_ef = ones_v' * invS * mu_ann;
C_ef = mu_ann' * invS * mu_ann;
D_ef = A_ef * C_ef - B_ef^2;

r_grid = linspace(min(mu_ann)*0.8, max(mu_ann)*1.1, 80);
sig_grid = sqrt((A_ef * r_grid.^2 - 2*B_ef*r_grid + C_ef) / max(D_ef, 1e-8));

fprintf('Min-Variance Expected Return: %.2f%% | Vol: %.2f%%\n', ...
    (w_mvp' * mu_ann)*100, sqrt(w_mvp' * Sigma * w_mvp)*100);
fprintf('Tangency Sharpe Ratio       : %.3f\n', ...
    (w_tan' * mu_ann - rf) / sqrt(w_tan' * Sigma * w_tan));

% Plot Efficient Frontier & Individual Equities
figure('Color', 'w', 'Name', 'MATLAB Efficient Frontier');
plot(sig_grid*100, r_grid*100, 'LineWidth', 2.4, 'Color', [0.04 0.12 0.23]); hold on;
scatter(vol_ann*100, mu_ann*100, 65, [0.12 0.38 0.57], 'filled');
scatter(sqrt(w_mvp'*Sigma*w_mvp)*100, (w_mvp'*mu_ann)*100, 120, 'g', '^', 'filled');
xlabel('Annualized Volatility (%)'); ylabel('Expected Return (%)');
title('MATLAB Analytical Efficient Frontier (Markowitz + Correlation Matrix)');
legend({'Efficient Frontier', 'Individual Equities', 'Global Min Variance'}, 'Location', 'best');
grid on;
