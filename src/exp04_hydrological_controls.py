"""Step 4B (Experiment 4): Hydrological Remote Sensing Controls on Cross-Lake TIR Skill,
Seasonal Depth Observability, Ice-Edge Proximity Effect, and Cross-Lake Attribution.

100% standalone & portable: reads exclusively from `data/inputs/`, `data/`, and `results/`.
"""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

from config import DATA, INPUTS, RESULTS, quadrature_profiles


def main() -> None:
    print("=== Step 4B: Hydrological Remote Sensing Controls & Cross-Lake Attribution ===")
    df = pd.read_parquet(DATA / "regional_hydroobs_predictions.parquet")
    meta = pd.read_csv(RESULTS / "lake_hydrological_metadata.csv")
    df = df.merge(
        meta[["lake_id", "display_name", "area_km2", "fetch_km", "max_depth_m", "mean_depth_m",
              "hypsometry_p", "salinity_gkg", "kd_landsat_m_inv", "sdd_2010_2018_m", "ice_days_yr", "regime",
              "jja_wind_ms", "jja_sw_day_wm2", "elev_m"]],
        on="lake_id", how="left",
    )

    loss_all = quadrature_profiles(df, ["satellite_off_c", "v29_decay", "prior_uni", "hydroobs_uni", "candidate_off", "hydroobs_mem"])
    pl_all = loss_all["mse"].groupby(level="lake_id").mean().pow(0.5)
    loss_act = quadrature_profiles(df[df["obs_eligible"]], ["satellite_off_c", "v29_decay", "prior_uni", "hydroobs_uni", "candidate_off", "hydroobs_mem"])
    pl_act = loss_act["mse"].groupby(level="lake_id").mean().pow(0.5)
    loss_gap = quadrature_profiles(df[df["gap_eligible"]], ["satellite_off_c", "v29_decay", "prior_uni", "hydroobs_uni", "candidate_off", "hydroobs_mem"])
    pl_gap = loss_gap["mse"].groupby(level="lake_id").mean().pow(0.5)

    shallow = df[df["depth_m"] <= 10.0]
    shallow_err = shallow.groupby("lake_id").apply(
        lambda g: pd.Series({
            "prior_shallow_rmse_c": float(np.sqrt(np.mean((g["prior_uni"] - g["observed_c"]) ** 2))),
            "pino_shallow_rmse_c": float(np.sqrt(np.mean((g["satellite_off_c"] - g["observed_c"]) ** 2))),
            "prior_shallow_bias_c": float(np.mean(g["prior_uni"] - g["observed_c"])),
            "mean_zmix_jja_m": float(g.loc[g["season"] == "JJA", "z_mix_uni_m"].mean()) if (g["season"] == "JJA").any() else np.nan,
            "mean_zmix_son_m": float(g.loc[g["season"] == "SON", "z_mix_uni_m"].mean()) if (g["season"] == "SON").any() else np.nan,
            "mean_tau_jja_d": float(g.loc[g["season"] == "JJA", "tau_phys_uni_d"].mean()) if (g["season"] == "JJA").any() else np.nan,
            "obs_frac_below_20m": float((df.loc[df.lake_id == g.name, "depth_m"] >= 20.0).mean()),
            "obs_frac_0_10m": float((df.loc[df.lake_id == g.name, "depth_m"] <= 10.0).mean()),
            "active_rate": float(df.loc[df.lake_id == g.name, "obs_eligible"].mean()),
        })
    ).reset_index()

    attr = meta.merge(shallow_err, on="lake_id")
    attr["gain_all_uni_c"] = attr["lake_id"].map(pl_all["prior_uni"] - pl_all["hydroobs_uni"])
    attr["gain_all_mem_c"] = attr["lake_id"].map(pl_all["candidate_off"] - pl_all["hydroobs_mem"])
    attr["gain_act_uni_c"] = attr["lake_id"].map(pl_act["prior_uni"] - pl_act["hydroobs_uni"])
    attr["gain_gap_v29_c"] = attr["lake_id"].map(pl_gap["satellite_off_c"] - pl_gap["v29_decay"])
    attr["gain_gap_uni_c"] = attr["lake_id"].map(pl_gap["prior_uni"] - pl_gap["hydroobs_uni"])
    attr["rmse_prior_uni_c"] = attr["lake_id"].map(pl_all["prior_uni"])
    attr["rmse_hydroobs_uni_c"] = attr["lake_id"].map(pl_all["hydroobs_uni"])
    attr.to_csv(RESULTS / "hydrological_cross_lake_attribution.csv", index=False)

    assimilated = attr[attr["active_rate"] > 0].copy()
    corr_rows = []
    covs = [
        ("prior_shallow_rmse_c", "Prior 0-10 m RMSE (deg C)"),
        ("sdd_2010_2018_m", "Landsat Secchi Depth SDD (m)"),
        ("kd_landsat_m_inv", "Optical Attenuation Kd (m^-1)"),
        ("salinity_gkg", "Salinity (g kg^-1)"),
        ("max_depth_m", "Max Depth H (m)"),
        ("mean_depth_m", "Mean Depth z_bar (m)"),
        ("area_km2", "Lake Area A (km^2)"),
        ("obs_frac_0_10m", "Sampling Fraction <=10 m"),
        ("jja_wind_ms", "Summer Mean Wind (m/s)"),
        ("ice_days_yr", "Annual Ice Duration (d/yr)"),
    ]
    for col, desc in covs:
        for target, tdesc in [("gain_act_uni_c", "Active-Day TIR Gain (HydroObs)"), ("gain_gap_v29_c", "Short-Gap TIR Gain (PINO)")]:
            sub = assimilated[[col, target]].dropna()
            if len(sub) >= 5:
                rho, pval = stats.spearmanr(sub[col], sub[target])
                corr_rows.append(dict(covariate=col, label=desc, target=tdesc, spearman_r=round(float(rho), 3), p_val=round(float(pval), 4), n=len(sub)))
    pd.DataFrame(corr_rows).to_csv(RESULTS / "hydrological_attribution_correlations.csv", index=False)

    df["depth_band"] = pd.cut(df["depth_m"], [-0.1, 3.0, 10.0, 20.0, 1000.0], labels=["0-3 m", "3-10 m", "10-20 m", ">20 m"])
    sd_rows = []
    act_df = df[df["obs_eligible"]].copy()
    for sea in ["MAM", "JJA", "SON"]:
        for db in ["0-3 m", "3-10 m", "10-20 m", ">20 m"]:
            g = act_df[(act_df["season"] == sea) & (act_df["depth_band"] == db)]
            if len(g) < 30:
                continue
            by_lk = g.groupby("lake_id").apply(
                lambda x: pd.Series({
                    "prior_rmse": float(np.sqrt(np.mean((x["prior_uni"] - x["observed_c"]) ** 2))),
                    "static_rmse": float(np.sqrt(np.mean((x["ablation_static_gain"] - x["observed_c"]) ** 2))),
                    "adap_rmse": float(np.sqrt(np.mean((x["hydroobs_uni"] - x["observed_c"]) ** 2))),
                    "mean_g_adap": float(x["g_adap_uni"].mean()),
                    "mean_zmix": float(x["z_mix_uni_m"].mean()),
                    "n_pts": len(x),
                })
            )
            by_lk = by_lk[by_lk["n_pts"] >= 5]
            if by_lk.empty:
                continue
            sd_rows.append(dict(
                season=sea, depth_band=db, lakes=len(by_lk), points=int(by_lk["n_pts"].sum()),
                prior_rmse_c=round(float(by_lk["prior_rmse"].mean()), 4),
                static_rmse_c=round(float(by_lk["static_rmse"].mean()), 4),
                adap_rmse_c=round(float(by_lk["adap_rmse"].mean()), 4),
                delta_adap_vs_prior=round(float((by_lk["adap_rmse"] - by_lk["prior_rmse"]).mean()), 4),
                delta_adap_vs_static=round(float((by_lk["adap_rmse"] - by_lk["static_rmse"]).mean()), 4),
                mean_g_adap=round(float(by_lk["mean_g_adap"].mean()), 3),
                mean_zmix_m=round(float(by_lk["mean_zmix"].mean()), 2),
            ))
    pd.DataFrame(sd_rows).to_csv(RESULTS / "season_x_depth_observability_matrix.csv", index=False)

    ice_liccr = pd.read_parquet(INPUTS / "li_ccr_daily.parquet")
    paiku_ice = pd.read_excel(INPUTS / "paiku_LI_CCR_1474.xls")
    paiku_ice_df = pd.DataFrame(dict(
        lake_id="paiku_co",
        date=pd.to_datetime(paiku_ice[["Year", "Month", "Day"]]),
        lic=paiku_ice["LIC"],
    ))
    ice_all = pd.concat([ice_liccr, paiku_ice_df], ignore_index=True)

    ice_prox_parts = []
    for lk, g in act_df.groupby("lake_id"):
        ic = ice_all[(ice_all["lake_id"] == lk) & (ice_all["lic"] > 0.05)]["date"].sort_values().to_numpy()
        if len(ic) < 5:
            continue
        dts = g["date"].to_numpy()
        pos = np.searchsorted(ic, dts)
        d_left = np.where(pos > 0, (dts - ic[np.clip(pos - 1, 0, len(ic) - 1)]) / np.timedelta64(1, "D"), 999.0)
        d_right = np.where(pos < len(ic), (ic[np.clip(pos, 0, len(ic) - 1)] - dts) / np.timedelta64(1, "D"), 999.0)
        g2 = g.copy()
        g2["days_from_ice"] = np.minimum(d_left, d_right)
        ice_prox_parts.append(g2)

    if ice_prox_parts:
        ip = pd.concat(ice_prox_parts, ignore_index=True)
        ip["ice_prox_bin"] = pd.cut(
            ip["days_from_ice"], [-1, 14, 30, 60, 1000],
            labels=["0-14 d (Ice margin)", "15-30 d (Transition)", "31-60 d (Mid open)", ">60 d (Peak open)"],
        )
        ip_rows = []
        for bname, g in ip[ip["depth_m"] <= 10.0].groupby("ice_prox_bin", observed=True):
            err_pr = np.sqrt(np.mean((g["prior_uni"] - g["observed_c"]) ** 2))
            err_ad = np.sqrt(np.mean((g["hydroobs_uni"] - g["observed_c"]) ** 2))
            ip_rows.append(dict(
                ice_proximity=str(bname), lakes=int(g["lake_id"].nunique()), points=len(g),
                shallow_prior_rmse_c=round(float(err_pr), 4),
                shallow_adap_rmse_c=round(float(err_ad), 4),
                delta_rmse_c=round(float(err_ad - err_pr), 4),
                skin_minus_obs_bias_c=round(float(np.mean(g["obs_skin"] - g["observed_c"])), 3),
            ))
        pd.DataFrame(ip_rows).to_csv(RESULTS / "ice_edge_proximity_audit.csv", index=False)

    age_rows = []
    for age_val in [0, 1, 2, 3]:
        g = df[df["obs_eligible"] & (df["obs_age"] == age_val)]
        loss = quadrature_profiles(g, ["prior_uni", "ablation_fixed_decay", "ablation_undamped", "hydroobs_uni"])
        if loss.empty:
            continue
        pl = loss["mse"].groupby(level="lake_id").mean().pow(0.5)
        age_rows.append(dict(
            obs_age_days=age_val, lakes=len(pl), profiles=len(loss),
            prior_uni_c=round(float(pl["prior_uni"].mean()), 4),
            fixed_decay_c=round(float(pl["ablation_fixed_decay"].mean()), 4),
            undamped_c=round(float(pl["ablation_undamped"].mean()), 4),
            hydroobs_uni_c=round(float(pl["hydroobs_uni"].mean()), 4),
            gain_hydroobs_c=round(float((pl["prior_uni"] - pl["hydroobs_uni"]).mean()), 4),
        ))
    pd.DataFrame(age_rows).to_csv(RESULTS / "age_stratified_performance.csv", index=False)
    print("Hydrological attribution, season x depth matrix, ice-edge audit, and age curves saved.")


if __name__ == "__main__":
    main()
