"""Cross-Sectional Walk-Forward Machine Learning Alpha Lab.

Evaluates 3 models across 5 expanding temporal folds predicting next-21-day
cross-sectional outperformance (excess return above universe median):
1. Ridge Return Regression
2. L2 Logistic Outperformance Classifier
3. Custom Pure-NumPy Gradient Boosted Trees (2nd-order boosting)

Reports institutional quant metrics:
- Spearman Rank Information Coefficient (IC)
- Out-of-Sample ROC-AUC & Hit Rate (%)
- Long-Short Top vs. Bottom Quintile Spread (annualized %)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

from src.config import PROCESSED_DIR, ensure_directories


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_true == 1
    np_, nn_ = int(pos.sum()), int((~pos).sum())
    if np_ == 0 or nn_ == 0:
        return 0.5
    ranks = pd.Series(y_score).rank(method="average").to_numpy()
    return float((ranks[pos].sum() - np_ * (np_ + 1) / 2.0) / (np_ * nn_))


def _fit_logistic_l2(X: np.ndarray, y: np.ndarray, lam: float = 10.0) -> np.ndarray:
    n, d = X.shape
    Xb = np.column_stack([np.ones(n), X])

    def obj(w: np.ndarray) -> tuple[float, np.ndarray]:
        p = _sigmoid(Xb @ w)
        eps = 1e-12
        loss = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)) + 0.5 * (lam / n) * np.sum(w[1:] ** 2)
        grad = (Xb.T @ (p - y)) / n
        grad[1:] += (lam / n) * w[1:]
        return float(loss), grad

    return minimize(obj, np.zeros(d + 1), jac=True, method="L-BFGS-B").x


@dataclass
class _StumpNode:
    f: int = -1
    thr: float = 0.0
    val: float = 0.0
    left: "_StumpNode | None" = None
    right: "_StumpNode | None" = None


def _fit_tree(X: np.ndarray, g: np.ndarray, h: np.ndarray, depth: int, max_d: int, reg: float, qs: list[np.ndarray]) -> _StumpNode:
    tg, th = float(g.sum()), float(h.sum())
    lv = -tg / (th + reg)
    if depth >= max_d or len(g) < 60:
        return _StumpNode(val=lv)
    base = (tg ** 2) / (th + reg)
    best_gain, bf, bt = 0.0, -1, 0.0
    for f in range(X.shape[1]):
        col = X[:, f]
        for thr in qs[f]:
            lm = col <= thr
            nl = int(lm.sum())
            if nl < 30 or (len(col) - nl) < 30:
                continue
            gl, hl = float(g[lm].sum()), float(h[lm].sum())
            gain = 0.5 * ((gl ** 2) / (hl + reg) + ((tg - gl) ** 2) / (th - hl + reg) - base)
            if gain > best_gain:
                best_gain, bf, bt = gain, f, float(thr)
    if bf == -1 or best_gain < 1e-4:
        return _StumpNode(val=lv)
    lm = X[:, bf] <= bt
    return _StumpNode(
        f=bf,
        thr=bt,
        left=_fit_tree(X[lm], g[lm], h[lm], depth + 1, max_d, reg, qs),
        right=_fit_tree(X[~lm], g[~lm], h[~lm], depth + 1, max_d, reg, qs),
    )


def _pred_tree(node: _StumpNode, X: np.ndarray) -> np.ndarray:
    if node.left is None or node.right is None:
        return np.full(len(X), node.val)
    out = np.empty(len(X))
    lm = X[:, node.f] <= node.thr
    if np.any(lm):
        out[lm] = _pred_tree(node.left, X[lm])
    if np.any(~lm):
        out[~lm] = _pred_tree(node.right, X[~lm])
    return out


class _FastGBT:
    def __init__(self, n_est: int = 25, lr: float = 0.12, max_d: int = 2, reg: float = 12.0):
        self.n_est = n_est
        self.lr = lr
        self.max_d = max_d
        self.reg = reg
        self.init = 0.0
        self.trees: list[_StumpNode] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_FastGBT":
        p0 = float(np.clip(y.mean(), 0.01, 0.99))
        self.init = float(np.log(p0 / (1 - p0)))
        raw = np.full(len(y), self.init)
        qs = [np.unique(np.quantile(X[:, f], np.linspace(0.15, 0.85, 7))) for f in range(X.shape[1])]
        self.trees = []
        for _ in range(self.n_est):
            p = _sigmoid(raw)
            tr = _fit_tree(X, p - y, np.maximum(p * (1 - p), 1e-4), 0, self.max_d, self.reg, qs)
            self.trees.append(tr)
            raw += self.lr * _pred_tree(tr, X)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        raw = np.full(len(X), self.init)
        for tr in self.trees:
            raw += self.lr * _pred_tree(tr, X)
        return _sigmoid(raw)


def run_alpha_ml_lab(factor_panel: pd.DataFrame) -> dict[str, Any]:
    ensure_directories()
    feat_cols = [
        "ret_5d",
        "ret_21d",
        "ret_63d",
        "vol_21d",
        "vol_63d",
        "parkinson_vol_21d",
        "macd_hist",
        "rsi_14",
        "bb_pct_b",
        "ma50_200_ratio",
        "dist_52w_high",
        "vol_ratio_20d",
        "sharpe_63d",
    ]
    # Sample every 5th trading day to cut serial overlap in 21d forward return labels
    df = factor_panel.dropna(subset=feat_cols + ["fwd_21d_ret"]).copy()
    unique_dates = sorted(df["trade_date"].unique())[::5]
    df = df[df["trade_date"].isin(unique_dates)].copy()

    # Cross-sectional z-score normalization per date (removes market beta!)
    for col in feat_cols:
        grp_mu = df.groupby("trade_date")[col].transform("mean")
        grp_sd = df.groupby("trade_date")[col].transform("std").replace(0, np.nan).fillna(1.0)
        df[col] = ((df[col] - grp_mu) / grp_sd).clip(-3.5, 3.5)

    med_fwd = df.groupby("trade_date")["fwd_21d_ret"].transform("median")
    df["excess_ret"] = df["fwd_21d_ret"] - med_fwd
    df["target_bin"] = (df["excess_ret"] > 0.0).astype(int)

    all_dates = np.array(sorted(df["trade_date"].unique()))
    n_d = len(all_dates)
    # 5 expanding walk-forward folds covering the latter 50% of history
    fold_bounds = np.linspace(int(n_d * 0.45), n_d, 6).astype(int)

    fold_rows = []
    last_lr_coef = np.zeros(len(feat_cols))

    for k in range(5):
        train_end_dt = all_dates[fold_bounds[k] - 1]
        test_start_dt = all_dates[fold_bounds[k]]
        test_end_dt = all_dates[min(fold_bounds[k + 1] - 1, n_d - 1)]

        tr = df[df["trade_date"] <= train_end_dt]
        te = df[(df["trade_date"] >= test_start_dt) & (df["trade_date"] <= test_end_dt)]

        X_tr, y_tr_b, y_tr_r = tr[feat_cols].to_numpy(), tr["target_bin"].to_numpy(), tr["excess_ret"].to_numpy()
        X_te, y_te_b, y_te_r = te[feat_cols].to_numpy(), te["target_bin"].to_numpy(), te["excess_ret"].to_numpy()

        # 1. Ridge Regression
        Xb_tr = np.column_stack([np.ones(len(X_tr)), X_tr])
        Xb_te = np.column_stack([np.ones(len(X_te)), X_te])
        reg_mat = np.eye(Xb_tr.shape[1]) * 50.0
        reg_mat[0, 0] = 0.0
        w_ridge = np.linalg.solve(Xb_tr.T @ Xb_tr + reg_mat, Xb_tr.T @ y_tr_r)
        p_ridge = Xb_te @ w_ridge

        # 2. L2 Logistic Classifier
        w_lr = _fit_logistic_l2(X_tr, y_tr_b, lam=25.0)
        p_lr = _sigmoid(Xb_te @ w_lr)
        last_lr_coef = w_lr[1:]

        # 3. Custom GBT
        gbt = _FastGBT(n_est=22, lr=0.12, max_d=2, reg=14.0).fit(X_tr, y_tr_b)
        p_gbt = gbt.predict(X_te)

        for name, score in [("Ridge Regression", p_ridge), ("L2 Logistic", p_lr), ("Gradient Boosted Trees", p_gbt)]:
            ic, _ = stats.spearmanr(score, y_te_r)
            ic = 0.0 if np.isnan(ic) else float(ic)
            auc = _roc_auc(y_te_b, score)
            q_hi = np.quantile(score, 0.80)
            q_lo = np.quantile(score, 0.20)
            ls_spread_21d = float(y_te_r[score >= q_hi].mean() - y_te_r[score <= q_lo].mean())
            hit_rate = float(np.mean((score >= np.median(score)) == (y_te_b == 1)) * 100.0)
            fold_rows.append(
                {
                    "fold": f"Fold {k + 1}",
                    "model": name,
                    "test_period": f"{str(test_start_dt)[:7]} → {str(test_end_dt)[:7]}",
                    "rank_ic": round(ic, 4),
                    "roc_auc": round(auc, 4),
                    "hit_rate_pct": round(hit_rate, 1),
                    "ls_quintile_spread_ann_pct": round(ls_spread_21d * 12.0 * 100.0, 2),
                }
            )

    folds_df = pd.DataFrame(fold_rows)
    model_summary = (
        folds_df.groupby("model")
        .agg(
            mean_rank_ic=("rank_ic", "mean"),
            mean_roc_auc=("roc_auc", "mean"),
            mean_hit_rate_pct=("hit_rate_pct", "mean"),
            mean_ls_spread_ann_pct=("ls_quintile_spread_ann_pct", "mean"),
        )
        .reset_index()
        .sort_values("mean_rank_ic", ascending=False)
        .round(4)
    )

    importance_df = pd.DataFrame(
        {
            "feature": feat_cols,
            "logistic_weight": np.round(last_lr_coef, 4),
            "abs_weight": np.round(np.abs(last_lr_coef), 4),
        }
    ).sort_values("abs_weight", ascending=False).reset_index(drop=True)

    folds_df.to_csv(PROCESSED_DIR / "alpha_ml_folds.csv", index=False)
    model_summary.to_csv(PROCESSED_DIR / "alpha_ml_summary.csv", index=False)
    importance_df.to_csv(PROCESSED_DIR / "alpha_ml_importance.csv", index=False)

    return {
        "folds": folds_df,
        "summary": model_summary,
        "importance": importance_df,
    }
