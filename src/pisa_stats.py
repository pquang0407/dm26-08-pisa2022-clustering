"""OECD PISA 2022 compliant statistical functions.

Implements:
- Final student weight (W_FSTUWT) estimators
- Rubin's rule across 10 Plausible Values (PV1..PV10)
- Proficiency below Level 2 proportions (OECD PISA 2022 cutoffs)
- Socio-economic gradient (weighted OLS slope of ESCS -> PV)
- Between-school variance share (weighted ANOVA decomposition by CNTSCHID)
- Fay's BRR (k=0.5) Standard Error using 80 replicate weights + 10 Plausible Values
"""

from __future__ import annotations
import numpy as np
import pandas as pd

# Official OECD PISA 2022 Level 2 proficiency lower bounds
LEVEL2_CUTOFFS = {
    "MATH": 420.07,
    "READ": 407.47,
    "SCIE": 409.54,
}


def pv_cols(domain: str, n_pv: int = 10) -> list[str]:
    domain = domain.upper()
    return [f"PV{i}{domain}" for i in range(1, n_pv + 1)]


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(mask):
        return float("nan")
    v = values[mask]
    w = weights[mask]
    return float(np.sum(w * v) / np.sum(w))


def weighted_std(values: np.ndarray, weights: np.ndarray) -> float:
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(mask):
        return float("nan")
    v = values[mask]
    w = weights[mask]
    mu = np.sum(w * v) / np.sum(w)
    var = np.sum(w * (v - mu) ** 2) / np.sum(w)
    return float(np.sqrt(var))


def pv_weighted_mean(df: pd.DataFrame, domain: str, weight_col: str = "W_FSTUWT") -> float:
    w = df[weight_col].to_numpy(dtype=np.float64)
    ests = [weighted_mean(df[col].to_numpy(dtype=np.float64), w) for col in pv_cols(domain)]
    return float(np.nanmean(ests))


def pv_weighted_std(df: pd.DataFrame, domain: str, weight_col: str = "W_FSTUWT") -> float:
    w = df[weight_col].to_numpy(dtype=np.float64)
    ests = [weighted_std(df[col].to_numpy(dtype=np.float64), w) for col in pv_cols(domain)]
    return float(np.nanmean(ests))


def pv_weighted_below_level2(df: pd.DataFrame, domain: str, weight_col: str = "W_FSTUWT") -> float:
    cutoff = LEVEL2_CUTOFFS[domain.upper()]
    w = df[weight_col].to_numpy(dtype=np.float64)
    ests = []
    for col in pv_cols(domain):
        v = df[col].to_numpy(dtype=np.float64)
        mask = np.isfinite(v) & np.isfinite(w) & (w > 0)
        if not np.any(mask):
            continue
        ests.append(float(np.sum(w[mask] * (v[mask] < cutoff)) / np.sum(w[mask]) * 100.0))
    return float(np.mean(ests)) if ests else float("nan")


def pv_weighted_escs_slope(
    df: pd.DataFrame,
    domain: str,
    escs_col: str = "ESCS",
    weight_col: str = "W_FSTUWT",
) -> tuple[float, float]:
    """Return (slope, r2_pct) of weighted OLS PV ~ ESCS averaged across 10 PVs."""
    x = df[escs_col].to_numpy(dtype=np.float64)
    w = df[weight_col].to_numpy(dtype=np.float64)
    slopes, r2s = [], []
    for col in pv_cols(domain):
        y = df[col].to_numpy(dtype=np.float64)
        mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 0)
        if np.sum(mask) < 10:
            continue
        xm, ym, wm = x[mask], y[mask], w[mask]
        sw = np.sum(wm)
        mx = np.sum(wm * xm) / sw
        my = np.sum(wm * ym) / sw
        dx = xm - mx
        dy = ym - my
        var_x = np.sum(wm * dx * dx)
        var_y = np.sum(wm * dy * dy)
        if var_x <= 0 or var_y <= 0:
            continue
        cov_xy = np.sum(wm * dx * dy)
        slopes.append(float(cov_xy / var_x))
        r2s.append(float((cov_xy ** 2) / (var_x * var_y) * 100.0))
    if not slopes:
        return float("nan"), float("nan")
    return float(np.mean(slopes)), float(np.mean(r2s))


def pv_between_school_share(
    df: pd.DataFrame,
    domain: str,
    school_col: str = "CNTSCHID",
    weight_col: str = "W_FSTUWT",
) -> float:
    """Weighted between-school variance share (%) averaged across 10 PVs."""
    w_all = df[weight_col].to_numpy(dtype=np.float64)
    sch_all = df[school_col].to_numpy()
    shares = []
    for col in pv_cols(domain):
        y_all = df[col].to_numpy(dtype=np.float64)
        mask = np.isfinite(y_all) & np.isfinite(w_all) & (w_all > 0) & pd.notna(sch_all)
        if np.sum(mask) < 20:
            continue
        sub = pd.DataFrame({"sch": sch_all[mask], "y": y_all[mask], "w": w_all[mask]})
        sub["wy"] = sub["w"] * sub["y"]
        total_w = sub["w"].sum()
        grand_mean = sub["wy"].sum() / total_w
        total_ss = np.sum(sub["w"] * (sub["y"] - grand_mean) ** 2)
        if total_ss <= 0:
            continue
        g = sub.groupby("sch", sort=False).agg(sw=("w", "sum"), swy=("wy", "sum"))
        g["sch_mean"] = g["swy"] / g["sw"]
        between_ss = np.sum(g["sw"] * (g["sch_mean"] - grand_mean) ** 2)
        shares.append(float(between_ss / total_ss * 100.0))
    return float(np.mean(shares)) if shares else float("nan")


def pv_fay_brr_mean_se(
    df: pd.DataFrame,
    domain: str,
    weight_col: str = "W_FSTUWT",
    rep_prefix: str = "W_FSTURWT",
    n_rep: int = 80,
    fay_k: float = 0.5,
) -> dict[str, float]:
    """Compute weighted mean and exact OECD Fay's BRR Standard Error across 10 PVs & 80 replicates."""
    pvs = pv_cols(domain)
    rep_cols = [f"{rep_prefix}{r}" for r in range(1, n_rep + 1)]

    Y = df[pvs].to_numpy(dtype=np.float64)         # (N, 10)
    w = df[weight_col].to_numpy(dtype=np.float64)  # (N,)
    R = df[rep_cols].to_numpy(dtype=np.float64)    # (N, 80)

    valid = np.all(np.isfinite(Y), axis=1) & np.isfinite(w) & (w > 0)
    Y, w, R = Y[valid], w[valid], R[valid]

    # Point estimates per PV: (10,)
    theta_m = (w[:, None] * Y).sum(axis=0) / w.sum()
    theta_bar = float(theta_m.mean())

    # Replicate estimates: (80, 10)
    rep_sums = R.sum(axis=0)[:, None]              # (80, 1)
    theta_rm = (R.T @ Y) / rep_sums                # (80, 10)

    # Fay's BRR sampling variance averaged over 10 PVs
    fay_factor = 1.0 / (n_rep * (1.0 - fay_k) ** 2)
    v_samp_m = fay_factor * np.sum((theta_rm - theta_m[None, :]) ** 2, axis=0)
    v_samp = float(v_samp_m.mean())

    # Imputation variance across 10 PVs
    m = len(pvs)
    v_imp = float(np.sum((theta_m - theta_bar) ** 2) / (m - 1))

    v_total = v_samp + (1.0 + 1.0 / m) * v_imp
    se = float(np.sqrt(v_total))
    return {
        "mean": theta_bar,
        "se": se,
        "sampling_var": v_samp,
        "imputation_var": v_imp,
        "ci95_low": theta_bar - 1.96 * se,
        "ci95_high": theta_bar + 1.96 * se,
    }


def pv_fay_brr_diff_se(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    domain: str,
    weight_col: str = "W_FSTUWT",
    rep_prefix: str = "W_FSTURWT",
    n_rep: int = 80,
    fay_k: float = 0.5,
) -> dict[str, float]:
    """Exact OECD PISA Fay's BRR SE for the difference between two subgroup means
    from the same complex survey sample (accounts for non-zero covariance across
    the 80 replicate weights and 10 Plausible Values, OECD PISA Manual Ch. 11).
    """
    pvs = pv_cols(domain)
    rep_cols = [f"{rep_prefix}{r}" for r in range(1, n_rep + 1)]

    def _prep(sub: pd.DataFrame):
        Y = sub[pvs].to_numpy(dtype=np.float64)
        w = sub[weight_col].to_numpy(dtype=np.float64)
        R = sub[rep_cols].to_numpy(dtype=np.float64)
        valid = np.all(np.isfinite(Y), axis=1) & np.isfinite(w) & (w > 0)
        Y, w, R = Y[valid], w[valid], R[valid]
        theta_m = (w[:, None] * Y).sum(axis=0) / w.sum()        # (10,)
        theta_rm = (R.T @ Y) / R.sum(axis=0)[:, None]           # (80, 10)
        return theta_m, theta_rm

    ta_m, ta_rm = _prep(df_a)
    tb_m, tb_rm = _prep(df_b)

    diff_m = ta_m - tb_m                                        # (10,)
    diff_bar = float(diff_m.mean())
    diff_rm = ta_rm - tb_rm                                     # (80, 10)

    fay_factor = 1.0 / (n_rep * (1.0 - fay_k) ** 2)
    v_samp = float((fay_factor * np.sum((diff_rm - diff_m[None, :]) ** 2, axis=0)).mean())
    m = len(pvs)
    v_imp = float(np.sum((diff_m - diff_bar) ** 2) / (m - 1))
    se = float(np.sqrt(v_samp + (1.0 + 1.0 / m) * v_imp))
    return {
        "diff": diff_bar,
        "se_diff": se,
        "sampling_var": v_samp,
        "imputation_var": v_imp,
        "ci95_low": diff_bar - 1.96 * se,
        "ci95_high": diff_bar + 1.96 * se,
    }
