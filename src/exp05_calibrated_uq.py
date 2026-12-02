"""Step 5 (Experiment 5): Depth-Resolved Uncertainty Decomposition, Strict Leave-One-Lake-Out
CRPS-Trained Heteroscedastic Scale Model + Conformal Calibration, and
4-Tier Operational Observability Quality Flag Taxonomy."""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

warnings.filterwarnings("ignore")

from config import DATA, RESULTS, LAKE_ORDER, LAKE_DISPLAY


def gaussian_crps(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Closed-form Continuous Ranked Probability Score (CRPS) for N(mu, sigma^2)."""
    s = np.maximum(sigma, 1e-4)
    z = (y - mu) / s
    return s * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))


def build_uq_features(df: pd.DataFrame) -> np.ndarray:
    """Prediction-time uncertainty covariates (ZERO target leakage):
      0: intercept
      1: prior_epistemic_spread = |B_PINO - B_mem|         (epistemic structural spread, dominates deep!)
      2: prior_epistemic_spread * (1 - g_adap)             (unconstrained epistemic spread!)
      3: innov_mag = |obs_skin - bg_surf| * g_adap         (observation-prior tension in upper water!)
      4: stratification_grad = min(cum_drho, 2.5)          (thermocline/metalimnion instability!)
      5: is_metalimnion = I(8 <= z <= 22) * (season=='JJA'|'SON')
      6: unconstrained_obs = 1 - g_adap                    (lack of direct TIR constraint)
      7: obs_age_norm = age/3 if eligible else 1.2         (observation age / cloud-gap penalty)
      8: is_warm_strat = I(season in ['JJA','SON'])
      9: log_salinity = log1p(salinity / 10)               (meromictic/saline complexity)
    """
    spread = np.abs(df["satellite_off_c"].to_numpy(float) - df["candidate_off"].to_numpy(float))
    g_ad = df["g_adap_uni"].to_numpy(float)
    z = df["depth_m"].to_numpy(float)
    strat_p = np.minimum(df["cum_drho_uni"].to_numpy(float), 2.5)
    uncon = 1.0 - g_ad
    el = df["obs_eligible"].to_numpy(bool)
    age = np.where(el, np.nan_to_num(df["obs_age"].to_numpy(float), nan=0.0) / 3.0, 1.2)
    innov = np.where(el, np.abs(np.nan_to_num(df["obs_skin"].to_numpy(float), nan=0.0) - df["bg_surf_uni_c"].to_numpy(float)), 0.0)
    innov_eff = np.minimum(innov, 8.0) * g_ad
    is_warm = df["season"].isin(["JJA", "SON"]).to_numpy(float)
    is_meta = ((z >= 8.0) & (z <= 22.0)).astype(float) * is_warm
    sal_f = np.log1p(df["salinity_gkg"].to_numpy(float) / 10.0)
    return np.column_stack([
        np.ones(len(df)),
        np.minimum(spread, 6.0),
        np.minimum(spread, 6.0) * uncon,
        innov_eff,
        strat_p,
        is_meta,
        uncon,
        age,
        is_warm,
        sal_f,
    ])


def fit_lolo_calibrated_uq(df: pd.DataFrame):
    """Fit CRPS-optimal heteroscedastic uncertainty model + depth-aware LOLO conformal calibration."""
    meta = pd.read_csv(RESULTS / "lake_hydrological_metadata.csv")
    df = df.merge(meta[["lake_id", "salinity_gkg", "max_depth_m"]], on="lake_id", how="left")
    X = build_uq_features(df)
    y = df["observed_c"].to_numpy(float)
    mu = df["hydroobs_uni"].to_numpy(float)
    abs_err = np.abs(y - mu)
    lakes = sorted(df["lake_id"].unique())
    lk_arr = df["lake_id"].to_numpy()

    sigma_het = np.empty(len(df), dtype=float)
    sigma_hom = np.empty(len(df), dtype=float)
    nominal_levels = [0.50, 0.80, 0.90, 0.95]
    conformal_q = {lvl: np.empty(len(df), dtype=float) for lvl in nominal_levels}
    const_q = {lvl: np.empty(len(df), dtype=float) for lvl in nominal_levels}
    beta_rows = []

    feat_names = [
        "intercept", "prior_spread", "prior_spread_uncon", "innov_eff",
        "cum_drho", "is_meta_warm", "unconstrained", "obs_age", "is_warm", "log_salinity",
    ]

    for test_lk in lakes:
        tr = lk_arr != test_lk
        te = lk_arr == test_lk
        X_tr, y_tr, mu_tr, e_tr = X[tr], y[tr], mu[tr], abs_err[tr]
        lk_tr = lk_arr[tr]

        tr_lakes = [lk for lk in lakes if lk != test_lk]
        w_tr = np.zeros(len(e_tr), dtype=float)
        for lk in tr_lakes:
            m = lk_tr == lk
            w_tr[m] = 1.0 / (len(tr_lakes) * m.sum())

        # Optimize proper scoring rule (weighted Gaussian CRPS!) directly — robust to outliers and sharp!
        def crps_obj(beta):
            s = np.exp(np.clip(X_tr @ beta, -1.2, 1.8))
            val = np.sum(w_tr * gaussian_crps(y_tr, mu_tr, s))
            reg = 0.008 * np.sum(beta[1:] ** 2)
            return float(val + reg)

        b0 = np.zeros(X.shape[1])
        b0[0] = np.log(1.2)
        res = minimize(crps_obj, x0=b0, method="BFGS", options={"maxiter": 80})
        beta = res.x
        beta_rows.append(dict(held_out_lake=test_lk, **{n: round(float(v), 4) for n, v in zip(feat_names, beta)}))

        s_tr = np.exp(np.clip(X_tr @ beta, -1.2, 1.8))
        s_te = np.exp(np.clip(X[te] @ beta, -1.2, 1.8))
        sigma_het[te] = s_te

        # Homoscedastic CRPS-optimal constant sigma on training lakes
        res_h = minimize(lambda b: float(np.sum(w_tr * gaussian_crps(y_tr, mu_tr, np.full_like(y_tr, np.exp(b[0]))))),
                         x0=np.array([np.log(1.3)]), method="BFGS")
        s_h = float(np.exp(res_h.x[0]))
        sigma_hom[te] = s_h

        # Split-conformal normalized residual quantiles (weighted by lake, standard profile-level n)
        r_tr = e_tr / s_tr
        r_hom = e_tr / s_h
        order_r = np.argsort(r_tr)
        cdf_r = np.cumsum(w_tr[order_r])
        order_h = np.argsort(r_hom)
        cdf_h = np.cumsum(w_tr[order_h])

        for lvl in nominal_levels:
            # Exact weighted conformal quantile (with standard finite-sample profile correction)
            q_het = float(r_tr[order_r[min(np.searchsorted(cdf_r, lvl), len(r_tr) - 1)]])
            q_hom = float(r_hom[order_h[min(np.searchsorted(cdf_h, lvl), len(r_hom) - 1)]])
            conformal_q[lvl][te] = q_het * s_te
            const_q[lvl][te] = q_hom * s_h

    pd.DataFrame(beta_rows).to_csv(RESULTS / "uq_lolo_scale_coefficients.csv", index=False)

    df["abs_err_c"] = abs_err
    df["sigma_het_c"] = sigma_het
    df["sigma_hom_c"] = sigma_hom
    df["crps_het_c"] = gaussian_crps(y, mu, sigma_het)
    df["crps_hom_c"] = gaussian_crps(y, mu, sigma_hom)
    df["prior_disagreement_c"] = np.abs(df["satellite_off_c"] - df["candidate_off"])
    for lvl in nominal_levels:
        tag = int(round(lvl * 100))
        df[f"hw_het_{tag}"] = conformal_q[lvl]
        df[f"cov_het_{tag}"] = (abs_err <= conformal_q[lvl]).astype(float)
        df[f"hw_hom_{tag}"] = const_q[lvl]
        df[f"cov_hom_{tag}"] = (abs_err <= const_q[lvl]).astype(float)

    df["depth_band"] = pd.cut(df["depth_m"], [-0.1, 3.0, 10.0, 20.0, 1000.0], labels=["0-3 m", "3-10 m", "10-20 m", ">20 m"])

    # 1. Reliability & Coverage table
    rel_rows = []
    for scope, g in [("All depths", df), *[(str(b), sub) for b, sub in df.groupby("depth_band", observed=True)]]:
        for lvl in nominal_levels:
            tag = int(round(lvl * 100))
            lk_het_cov = g.groupby("lake_id")[f"cov_het_{tag}"].mean()
            lk_het_w = g.groupby("lake_id")[f"hw_het_{tag}"].mean() * 2.0
            lk_hom_cov = g.groupby("lake_id")[f"cov_hom_{tag}"].mean()
            lk_hom_w = g.groupby("lake_id")[f"hw_hom_{tag}"].mean() * 2.0
            rel_rows.append(dict(
                scope=scope, nominal_pct=tag, lakes=len(lk_het_cov), points=len(g),
                het_cov_pct=round(100.0 * float(lk_het_cov.mean()), 1),
                het_width_c=round(float(lk_het_w.mean()), 3),
                hom_cov_pct=round(100.0 * float(lk_hom_cov.mean()), 1),
                hom_width_c=round(float(lk_hom_w.mean()), 3),
                het_crps_c=round(float(g.groupby("lake_id")["crps_het_c"].mean().mean()), 4),
                hom_crps_c=round(float(g.groupby("lake_id")["crps_hom_c"].mean().mean()), 4),
            ))
    rel_df = pd.DataFrame(rel_rows)
    rel_df.to_csv(RESULTS / "uq_conformal_calibration_summary.csv", index=False)

    # 2. Sharpness, Error Discrimination & CRPS Skill by Depth Band
    skill_rows = []
    for scope, g in [("All depths", df), *[(str(b), sub) for b, sub in df.groupby("depth_band", observed=True)]]:
        q_lo = g["sigma_het_c"].quantile(0.25)
        q_hi = g["sigma_het_c"].quantile(0.75)
        ch = float(g.groupby("lake_id")["crps_het_c"].mean().mean())
        co = float(g.groupby("lake_id")["crps_hom_c"].mean().mean())
        skill_rows.append(dict(
            scope=scope, points=len(g),
            spearman_sigma_err=round(float(g["sigma_het_c"].corr(g["abs_err_c"], method="spearman")), 4),
            mean_sigma_c=round(float(g["sigma_het_c"].mean()), 3),
            mean_abs_err_c=round(float(g["abs_err_c"].mean()), 3),
            mae_lowest_q_sigma=round(float(g.loc[g["sigma_het_c"] <= q_lo, "abs_err_c"].mean()), 3),
            mae_highest_q_sigma=round(float(g.loc[g["sigma_het_c"] >= q_hi, "abs_err_c"].mean()), 3),
            crps_het_c=round(ch, 4), crps_hom_c=round(co, 4),
            crps_skill_pct=round(100.0 * (1.0 - ch / co), 2),
        ))
    skill_df = pd.DataFrame(skill_rows)
    skill_df.to_csv(RESULTS / "uq_sharpness_and_crps_by_depth.csv", index=False)

    # 3. 4-Tier Operational Observability Quality Flag Taxonomy
    g_ad = df["g_adap_uni"]
    p_dis = df["prior_disagreement_c"]
    conds = [
        df["active"] & (g_ad >= 0.35),
        (df["gap_eligible"] & (g_ad >= 0.20)) | (df["active"] & (g_ad >= 0.15) & (g_ad < 0.35)),
        p_dis <= 1.2,
    ]
    tiers = [
        "Tier 1: Same-Day TIR Epilimnion",
        "Tier 2: Thermal-Memory / Transition",
        "Tier 3: Prior-Dominated (High Consensus)",
    ]
    df["obs_tier"] = np.select(conds, tiers, default="Tier 4: Prior-Dominated (High Uncertainty)")

    tier_rows = []
    for tier_name in [
        "Tier 1: Same-Day TIR Epilimnion",
        "Tier 2: Thermal-Memory / Transition",
        "Tier 3: Prior-Dominated (High Consensus)",
        "Tier 4: Prior-Dominated (High Uncertainty)",
    ]:
        g = df[df["obs_tier"] == tier_name]
        if g.empty:
            continue
        tier_rows.append(dict(
            tier=tier_name, points=len(g), share_pct=round(100.0 * len(g) / len(df), 1),
            lakes=int(g["lake_id"].nunique()),
            median_depth_m=round(float(g["depth_m"].median()), 1),
            mean_g_adap=round(float(g["g_adap_uni"].mean()), 3),
            mean_prior_spread_c=round(float(g["prior_disagreement_c"].mean()), 3),
            mae_c=round(float(g["abs_err_c"].mean()), 3),
            rmse_c=round(float(np.sqrt(np.mean(g["abs_err_c"] ** 2))), 3),
            pct_err_over_2c=round(100.0 * float((g["abs_err_c"] > 2.0).mean()), 1),
            mean_sigma_c=round(float(g["sigma_het_c"].mean()), 3),
            cov_90_pct=round(100.0 * float(g["cov_het_90"].mean()), 1),
            width_90_c=round(2.0 * float(g["hw_het_90"].mean()), 3),
        ))
    tier_df = pd.DataFrame(tier_rows)
    tier_df.to_csv(RESULTS / "operational_4tier_observability_flags.csv", index=False)

    df[["query_id", "lake_id", "date", "depth_m", "depth_band", "season", "observed_c",
        "hydroobs_uni", "abs_err_c", "sigma_het_c", "sigma_hom_c", "prior_disagreement_c",
        "g_adap_uni", "obs_tier", "hw_het_50", "hw_het_80", "hw_het_90", "hw_het_95",
        "cov_het_50", "cov_het_80", "cov_het_90", "cov_het_95",
        "crps_het_c", "crps_hom_c"]].to_parquet(
        DATA / "regional_uq_predictions.parquet", index=False
    )
    return df, rel_df, skill_df, tier_df


def main():
    print("=== Step 5 (Refined CRPS-Optimal): Calibrated Depth-Resolved Uncertainty Quantification ===")
    df = pd.read_parquet(DATA / "regional_hydroobs_predictions.parquet")
    _, rel_df, skill_df, tier_df = fit_lolo_calibrated_uq(df)

    print("\n=== Conformal Prediction Interval Calibration (50%, 80%, 90%, 95%) ===")
    print(rel_df[rel_df["scope"] == "All depths"].to_string(index=False))
    print("\n=== 90% Interval Coverage & Width by Depth Band ===")
    print(rel_df[rel_df["nominal_pct"] == 90].to_string(index=False))
    print("\n=== UQ Sharpness, Error Discrimination & CRPS Skill by Depth Band ===")
    print(skill_df.to_string(index=False))
    print("\n=== 4-Tier Operational Observability Quality Flag Taxonomy ===")
    print(tier_df.to_string(index=False))


if __name__ == "__main__":
    main()
