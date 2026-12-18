# ============================================================================
# R Quantitative & Statistical Risk Analytics Module
# Compatible with base R + optional ggplot2 / dplyr / PerformanceAnalytics
# ============================================================================

cat("=== Quant Portfolio Intelligence (R Module) ===\n")

data_dir <- file.path("..", "data", "processed")
scr_path <- file.path(data_dir, "asset_screener.csv")
bt_path  <- file.path(data_dir, "backtest_equity_curves.csv")

if (file.exists(scr_path) && file.exists(bt_path)) {
  scr <- read.csv(scr_path)
  eq  <- read.csv(bt_path, check.names = FALSE)

  # 1. Cross-sectional OLS: Does Quality (ROE) + Value (P/E) explain Annual Return?
  fit <- lm(ann_return_pct ~ beta + pe_ratio + roe_pct + debt_to_equity, data = scr)
  cat("\n--- Cross-Sectional OLS Regression Summary ---\n")
  print(summary(fit)$coefficients)
  cat(sprintf("Model R-squared: %.4f | Adj. R-squared: %.4f\n",
              summary(fit)$r.squared, summary(fit)$adj.r.squared))

  # 2. Shapiro-Wilk normality test & tail stats on WF Max Sharpe daily returns
  if ("WF Max Sharpe" %in% names(eq)) {
    px <- eq[["WF Max Sharpe"]]
    rets <- diff(px) / head(px, -1)
    var95 <- -quantile(rets, 0.05)
    cvar95 <- -mean(rets[rets <= quantile(rets, 0.05)])
    cat(sprintf("\nWF Max Sharpe 1-Day VaR(95%%): %.2f%% | CVaR(95%%): %.2f%%\n",
                var95 * 100, cvar95 * 100))
    sw <- shapiro.test(head(rets, 5000))
    cat(sprintf("Shapiro-Wilk Normality Test: W=%.4f, p-value=%.3e\n", sw$statistic, sw$p.value))
  }

  # 3. Sector ANOVA test on Sharpe Ratios
  aov_res <- aov(sharpe ~ sector, data = scr)
  cat("\n--- One-Way ANOVA: Sharpe Ratio Across Sectors ---\n")
  print(summary(aov_res))
} else {
  cat("Run `python run_pipeline.py` first to generate CSV inputs.\n")
}
