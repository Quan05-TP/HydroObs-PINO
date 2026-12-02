"""Step 3 (Experiment 2): Multi-Lake Causal L3 MODIS (Terra & Aqua, Day + Night) Physics Audit,
L4 DINEOF Causality Audit, and Zeng-Beljaars Diurnal Skin-to-Bulk Multi-Pass Fusion.

100% standalone & portable: uses the bundled 471-lake-date NASA MODIS Collection 6.1
day/night extraction table (`data/inputs/modis_daynight_multilake.csv`).
"""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from config import (
    DATA, INPUTS, RESULTS,
    t_max_density_c, quadrature_profiles,
)
from exp01_adaptive_assimilation import compute_profile_stratification, apply_convective_stability


def fit_physical_dwl_model(train_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Fit physically interpretable Zeng-Beljaars daytime warm-layer & nocturnal cool-skin model
    strictly on non-target training lakes (zero target-lake field label leakage)."""
    d = train_df[train_df["day_gate"] & train_df["target_bulk_c"].notna() & train_df["sw_day_wm2"].notna()].copy()
    if len(d) < 10:
        beta_day = np.array([1.2, 0.0, 0.0, 0.0, 0.0])
    else:
        sw = d["sw_day_wm2"].to_numpy(float) / 1000.0
        u = np.maximum(d["wind_day_ms"].to_numpy(float), 1.0)
        hr = d["day_hour_lt"].to_numpy(float)
        vza = np.radians(np.clip(d["day_vza_deg"].to_numpy(float), 0.0, 60.0))
        X = np.column_stack([
            np.ones(len(d)),
            sw,
            sw / np.power(u, 1.2),
            np.cos(2.0 * np.pi * (hr - 14.5) / 24.0),
            (1.0 / np.cos(vza)) - 1.0,
        ])
        y = d["day_skin_c"].to_numpy(float) - d["target_bulk_c"].to_numpy(float)
        lam = np.diag([0.1, 2.0, 2.0, 2.0, 5.0])
        beta_day = np.linalg.solve(X.T @ X + lam, X.T @ y)

    dn = train_df[train_df["night_gate"] & train_df["target_bulk_c"].notna() & train_df["wind_ms"].notna()].copy()
    if len(dn) >= 10:
        un = np.maximum(dn["wind_ms"].to_numpy(float), 1.0)
        vzan = np.radians(np.clip(dn["night_vza_deg"].to_numpy(float), 0.0, 60.0))
        dtr = np.nan_to_num(dn["air_c"].to_numpy(float) - dn["night_skin_c"].to_numpy(float), nan=-5.0)
        Xn = np.column_stack([
            np.ones(len(dn)),
            1.0 / un,
            dtr / 10.0,
            (1.0 / np.cos(vzan)) - 1.0,
        ])
        yn = dn["night_skin_c"].to_numpy(float) - dn["target_bulk_c"].to_numpy(float)
        lam_n = np.diag([0.1, 2.0, 2.0, 5.0])
        beta_night = np.linalg.solve(Xn.T @ Xn + lam_n, Xn.T @ yn)
    else:
        beta_night = np.array([-1.4, 0.0, 0.0, 0.0])
    return beta_day, beta_night


def predict_dwl_correction(df: pd.DataFrame, beta_day: np.ndarray, beta_night: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sw = np.nan_to_num(df["sw_day_wm2"].to_numpy(float), nan=500.0) / 1000.0
    u = np.maximum(np.nan_to_num(df["wind_day_ms"].to_numpy(float), nan=3.5), 1.0)
    hr = np.nan_to_num(df["day_hour_lt"].to_numpy(float), nan=12.5)
    vza = np.radians(np.clip(np.nan_to_num(df["day_vza_deg"].to_numpy(float), nan=25.0), 0.0, 60.0))
    X = np.column_stack([
        np.ones(len(df)),
        sw,
        sw / np.power(u, 1.2),
        np.cos(2.0 * np.pi * (hr - 14.5) / 24.0),
        (1.0 / np.cos(vza)) - 1.0,
    ])
    day_corr = df["day_skin_c"].to_numpy(float) - (X @ beta_day)

    un = np.maximum(np.nan_to_num(df["wind_ms"].to_numpy(float), nan=3.5), 1.0)
    vzan = np.radians(np.clip(np.nan_to_num(df["night_vza_deg"].to_numpy(float), nan=25.0), 0.0, 60.0))
    dtr = np.nan_to_num(df["air_c"].to_numpy(float) - df["night_skin_c"].to_numpy(float), nan=-5.0)
    Xn = np.column_stack([
        np.ones(len(df)),
        1.0 / un,
        dtr / 10.0,
        (1.0 / np.cos(vzan)) - 1.0,
    ])
    night_corr = df["night_skin_c"].to_numpy(float) - (Xn @ beta_night)
    return day_corr, night_corr


def run_modis_analyses(modis_raw: pd.DataFrame) -> None:
    wx = pd.read_parquet(INPUTS / "daily_weather_11lakes.parquet")
    pk_wx = pd.read_parquet(INPUTS / "daily_weather_paiku_full.parquet")
    meta = pd.read_csv(RESULTS / "lake_hydrological_metadata.csv")
    cci = pd.read_parquet(INPUTS / "cci_daily.parquet")

    cols_wx = ["lake_id", "date", "air_c", "wind_ms", "sw_wm2", "sw_day_wm2", "wind_day_ms", "dwl_index"]
    wx_full = pd.concat([wx[wx.lake_id != "paiku_co"][cols_wx], pk_wx[cols_wx]], ignore_index=True).drop_duplicates(subset=["lake_id", "date"])

    m = modis_raw[modis_raw["status"] == "ok"].copy()
    m["date"] = pd.to_datetime(m["date"])
    m = m.merge(wx_full, on=["lake_id", "date"], how="left")
    m = m.merge(
        cci[["lake_id", "date", "skin_c", "ice_fraction", "same_day_pixels"]].rename(columns={"skin_c": "cci_skin_c"}),
        on=["lake_id", "date"], how="left",
    )
    m = m.merge(meta[["lake_id", "kd_landsat_m_inv", "area_km2", "max_depth_m", "salinity_gkg"]], on="lake_id", how="left")

    reg = pd.read_parquet(DATA / "regional_hydroobs_predictions.parquet")
    shallow_obs = (
        reg[reg["depth_m"] <= 3.0]
        .groupby(["lake_id", "date"], as_index=False)["observed_c"]
        .mean()
        .rename(columns={"observed_c": "insitu_0_3m_c"})
    )
    m = m.merge(shallow_obs, on=["lake_id", "date"], how="left")
    m["target_bulk_c"] = m["cci_skin_c"]
    m.to_parquet(DATA / "modis_daynight_enriched.parquet", index=False)

    # 2A: Diurnal Warm Layer (DWL) Physics Audit
    both_dn = m[m["day_gate"] & m["night_gate"] & (m["ice_fraction"].fillna(0) == 0)].copy()
    both_dn["dwl_amp_c"] = both_dn["day_skin_c"] - both_dn["night_skin_c"]
    both_dn["day_minus_cci_c"] = both_dn["day_skin_c"] - both_dn["cci_skin_c"]
    both_dn["night_minus_cci_c"] = both_dn["night_skin_c"] - both_dn["cci_skin_c"]
    both_dn["day_minus_insitu_c"] = both_dn["day_skin_c"] - both_dn["insitu_0_3m_c"]
    both_dn["night_minus_insitu_c"] = both_dn["night_skin_c"] - both_dn["insitu_0_3m_c"]
    both_dn.to_csv(RESULTS / "modis_dwl_physics_pairs.csv", index=False)

    dwl_summary = both_dn.groupby("platform").agg(
        n_pairs=("dwl_amp_c", "size"),
        n_lakes=("lake_id", "nunique"),
        day_hour_med=("day_hour_lt", "median"),
        night_hour_med=("night_hour_lt", "median"),
        dwl_mean_c=("dwl_amp_c", "mean"),
        dwl_median_c=("dwl_amp_c", "median"),
        dwl_std_c=("dwl_amp_c", "std"),
        day_minus_cci_mean=("day_minus_cci_c", "mean"),
        night_minus_cci_mean=("night_minus_cci_c", "mean"),
        day_minus_insitu_mean=("day_minus_insitu_c", "mean"),
        night_minus_insitu_mean=("night_minus_insitu_c", "mean"),
    ).reset_index()
    corr_rows = []
    for var in ["sw_day_wm2", "wind_day_ms", "dwl_index", "kd_landsat_m_inv", "day_hour_lt"]:
        valid = both_dn[["dwl_amp_c", var]].dropna()
        r = float(valid["dwl_amp_c"].corr(valid[var])) if len(valid) > 5 else np.nan
        corr_rows.append(dict(covariate=var, pearson_r_with_dwl=round(r, 4), n=len(valid)))
    dwl_summary.to_csv(RESULTS / "modis_dwl_platform_summary.csv", index=False)
    pd.DataFrame(corr_rows).to_csv(RESULTS / "modis_dwl_physical_correlations.csv", index=False)

    # 2B: Strict LOLO DWL Correction & Lag-1 Smoothness Audit
    def build_daily_composite(df_in: pd.DataFrame, beta_day: np.ndarray, beta_night: np.ndarray) -> pd.DataFrame:
        dc, nc = predict_dwl_correction(df_in, beta_day, beta_night)
        w = df_in.copy()
        w["day_corr_c"] = dc
        w["night_corr_c"] = nc
        rows = []
        for (lk, dt), g in w.groupby(["lake_id", "date"]):
            gd = g[g["day_gate"]].sort_values(["day_pix", "platform"], ascending=[False, True])
            gn = g[g["night_gate"]].sort_values(["night_pix", "platform"], ascending=[False, True])
            has_d, has_n = len(gd) > 0, len(gn) > 0
            day_raw = float(gd.iloc[0]["day_skin_c"]) if has_d else np.nan
            day_plat = str(gd.iloc[0]["platform"]) if has_d else ""
            day_corr = float(np.average(gd["day_corr_c"], weights=gd["day_pix"])) if has_d else np.nan
            night_raw = float(np.average(gn["night_skin_c"], weights=gn["night_pix"])) if has_n else np.nan
            night_corr = float(np.average(gn["night_corr_c"], weights=gn["night_pix"])) if has_n else np.nan
            raw_dn_mean = 0.5 * (day_raw + night_raw) if (has_n and has_d) else np.nan
            if has_n and has_d:
                fused = 0.55 * night_corr + 0.45 * day_corr
                night_prio = 0.85 * night_corr + 0.15 * day_corr
            elif has_n:
                fused = night_prio = night_corr
            elif has_d:
                fused = night_prio = day_corr
            else:
                fused = night_prio = np.nan
            rows.append(dict(
                lake_id=lk, date=dt,
                has_day=has_d, has_night=has_n, has_any=has_d or has_n,
                day_platform=day_plat,
                day_raw_c=day_raw, day_corr_c=day_corr,
                night_raw_c=night_raw, night_corr_c=night_corr,
                raw_dn_mean_c=raw_dn_mean, fused_dn_c=fused, night_prio_c=night_prio,
                cci_skin_c=float(g["cci_skin_c"].iloc[0]),
                day_pix_max=int(gd["day_pix"].max()) if has_d else 0,
                night_pix_max=int(gn["night_pix"].max()) if has_n else 0,
            ))
        return pd.DataFrame(rows)

    comp_parts, dwl_params_rows = [], []
    for lk in sorted(m["lake_id"].unique()):
        b_day, b_night = fit_physical_dwl_model(m[m["lake_id"] != lk])
        dwl_params_rows.append(dict(
            held_out_lake=lk,
            c0_intercept=round(float(b_day[0]), 4), c1_sw=round(float(b_day[1]), 4),
            c2_sw_wind=round(float(b_day[2]), 4), c3_solar_phase=round(float(b_day[3]), 4),
            c4_vza=round(float(b_day[4]), 4),
            n0_intercept=round(float(b_night[0]), 4), n1_inv_wind=round(float(b_night[1]), 4),
            n2_air_water=round(float(b_night[2]), 4),
        ))
        comp_parts.append(build_daily_composite(m[m["lake_id"] == lk], b_day, b_night))

    comp = pd.concat(comp_parts, ignore_index=True)
    comp.to_csv(RESULTS / "modis_daily_composites_lolo.csv", index=False)
    pd.DataFrame(dwl_params_rows).to_csv(RESULTS / "modis_dwl_lolo_params.csv", index=False)

    comp_prev = comp.copy()
    comp_prev["date"] = comp_prev["date"] + pd.Timedelta(days=1)
    pairs = comp.merge(comp_prev, on=["lake_id", "date"], suffixes=("_t", "_t1"))
    lag_rows = []
    for label, col_t, col_t1 in [
        ("ESA CCI L4 (DINEOF)", "cci_skin_c_t", "cci_skin_c_t1"),
        ("MODIS L3 Day Raw (Causal)", "day_raw_c_t", "day_raw_c_t1"),
        ("MODIS L3 Day DWL-Corr (Causal)", "day_corr_c_t", "day_corr_c_t1"),
        ("MODIS L3 Night Raw (Causal)", "night_raw_c_t", "night_raw_c_t1"),
        ("MODIS L3 Night Corr (Causal)", "night_corr_c_t", "night_corr_c_t1"),
        ("MODIS L3 Day+Night Fused (Causal)", "fused_dn_c_t", "fused_dn_c_t1"),
    ]:
        need_cols = list(dict.fromkeys([col_t, col_t1, "cci_skin_c_t", "cci_skin_c_t1"]))
        sub = pairs[need_cols].dropna()
        if len(sub) < 5:
            continue
        x_t, x_t1 = sub[col_t].to_numpy(float), sub[col_t1].to_numpy(float)
        diff = x_t - x_t1
        cci_diff = sub["cci_skin_c_t"].to_numpy(float) - sub["cci_skin_c_t1"].to_numpy(float)
        lag_rows.append(dict(
            product=label, matched_lag1_pairs=len(sub),
            day_to_day_rmsd_c=round(float(np.sqrt(np.mean(diff**2))), 4),
            day_to_day_mae_c=round(float(np.mean(np.abs(diff))), 4),
            cci_same_pairs_rmsd_c=round(float(np.sqrt(np.mean(cci_diff**2))), 4),
            lag1_corr=round(float(np.corrcoef(x_t, x_t1)[0, 1]), 4),
        ))
    pd.DataFrame(lag_rows).to_csv(RESULTS / "causal_l3_vs_l4_lag1_audit.csv", index=False)

    # 2C-1: Paiku Co Disjoint 39-Donor Benchmark
    pk_pre = pd.read_parquet(INPUTS / "paiku_late_pretruth.parquet")
    ref_fv = pd.read_parquet(INPUTS / "native_references.parquet", filters=[("reference_panel", "=", "FV")])
    pk_pre = pk_pre.merge(ref_fv[["query_id", "observed_c", "series"]], on="query_id", validate="one_to_one")
    pk_pre["donor"] = pk_pre["date"] - pd.to_timedelta(np.nan_to_num(pk_pre["donor_age"], nan=0.0), unit="D")
    pk_gap = pk_pre[pk_pre["gap_eligible"]].copy()

    comp_pk = comp[comp["lake_id"] == "paiku_co"].rename(columns={"date": "donor"})
    pk_gap = pk_gap.merge(comp_pk, on=["lake_id", "donor"], how="left")
    pk_gap = pk_gap.merge(wx_full[wx_full.lake_id == "paiku_co"][["date", "air_c", "wind_ms"]], on="date", how="left")
    pk_gap = pk_gap.merge(
        wx_full[wx_full.lake_id == "paiku_co"][["date", "air_c"]].rename(columns={"date": "donor", "air_c": "air_c_donor"}),
        on="donor", how="left",
    )
    pk_gap["delta_air_c"] = (pk_gap["air_c"] - pk_gap["air_c_donor"]).fillna(0.0)
    pk_gap["salinity_gkg"] = 1.70
    pk_gap["max_depth_m"] = 72.8
    pk_gap["t_max_dens_c"] = t_max_density_c(1.70)
    pk_gap = pk_gap.sort_values(["lake_id", "series", "date", "depth_m"]).reset_index(drop=True)
    pk_gap["day_static_off_c"] = pk_gap["day_raw_c"] - pk_gap["day_platform"].map({"terra": 0.649, "aqua": 0.703})

    adap_params = pd.read_csv(RESULTS / "lolo_adaptive_assimilation_params.csv")
    p = adap_params[adap_params["held_out_lake"] == "paiku_co"].iloc[0]
    strat = compute_profile_stratification(pk_gap, "prior")
    z = pk_gap["depth_m"].to_numpy(float)
    bg = pk_gap["prior"].to_numpy(float)
    bgs = strat["bg_surf_c"].to_numpy(float)
    cd = strat["cum_drho"].to_numpy(float)
    zm = strat["z_mix_m"].to_numpy(float)
    tau = strat["tau_phys_d"].to_numpy(float)
    age = pk_gap["donor_age"].to_numpy(float)
    da = pk_gap["delta_air_c"].to_numpy(float)
    ac = np.nan_to_num(pk_gap["air_c"].to_numpy(float), nan=5.0)

    g_adap = (
        p["g0"] * np.exp(-cd / p["rho_c"])
        * np.exp(-((np.maximum(z - zm, 0.0) / p["Lz_m"]) ** 2))
        * np.exp(-((np.maximum(z - 22.0, 0.0) / 10.0) ** 2))
    )
    alpha = np.exp(-age / (p["kappa_tau"] * tau) - p["gamma_air"] * np.abs(da))

    sensor_arms = {
        "cci_adap": "cci_skin_c", "modis_day_raw": "day_raw_c",
        "modis_day_static_off": "day_static_off_c", "modis_day_dwl_corr": "day_corr_c",
        "modis_night_raw": "night_raw_c", "modis_night_corr": "night_corr_c",
        "modis_dn_raw5050": "raw_dn_mean_c", "modis_dn_fused": "fused_dn_c",
        "modis_night_prio": "night_prio_c",
    }
    for arm_name, col in sensor_arms.items():
        sk = pk_gap[col].to_numpy(float)
        ok = np.isfinite(sk)
        t_bulk = np.nan_to_num(sk, nan=0.0) + p["c_bias"] + p["c_air_diff"] * (ac - np.nan_to_num(sk, nan=0.0)) + p["c_drift"] * da
        pred = bg + np.where(ok, g_adap * alpha, 0.0) * (t_bulk - bgs)
        pk_gap[arm_name] = apply_convective_stability(pk_gap, pred, ok)

    pk_rows = []
    for sub_name, mask in [
        ("common_day_qualified", pk_gap["has_day"].fillna(False)),
        ("common_day_and_night", pk_gap["has_day"].fillna(False) & pk_gap["has_night"].fillna(False)),
        ("all_any_modis_dn", pk_gap["has_any"].fillna(False)),
    ]:
        s = pk_gap[mask].copy()
        if s.empty:
            continue
        arms_eval = ["prior", "decay", "cci_adap", "modis_day_raw", "modis_day_static_off", "modis_day_dwl_corr",
                     "modis_night_raw", "modis_night_corr", "modis_dn_raw5050", "modis_dn_fused", "modis_night_prio"]
        loss = quadrature_profiles(s, arms_eval, group_cols=["lake_id", "station", "date"])
        if loss.empty:
            continue
        for metric in ["mse", "shape_mse"]:
            sc = loss[metric].mean().pow(0.5)
            pk_rows.append(dict(subset=sub_name, metric=metric, profiles=len(loss), donors=int(s["donor"].nunique()),
                                **{a: round(float(sc[a]), 4) for a in arms_eval}))
    pd.DataFrame(pk_rows).to_csv(RESULTS / "paiku_modis_daynight_benchmark.csv", index=False)

    # 2C-2: Regional Multi-Lake Causal L3 MODIS Benchmark
    reg_m = reg.merge(comp, on=["lake_id", "date"], how="inner")
    reg_m = reg_m[reg_m["has_any"].fillna(False)].sort_values(["lake_id", "series", "date", "depth_m"]).reset_index(drop=True)
    p_map = adap_params.set_index("held_out_lake")
    col_map = {
        "cci_l4": "cci_skin_c", "modis_day_raw": "day_raw_c", "modis_day_dwl": "day_corr_c",
        "modis_night_raw": "night_raw_c", "modis_night_corr": "night_corr_c",
        "modis_dn_raw5050": "raw_dn_mean_c", "modis_dn_fused": "fused_dn_c", "modis_night_prio": "night_prio_c",
    }
    t_bulk_arms = {k: np.empty(len(reg_m), dtype=float) for k in col_map}
    for lk, idx in reg_m.groupby("lake_id", sort=False).indices.items():
        if lk not in p_map.index:
            continue
        pr = p_map.loc[lk]
        z = reg_m["depth_m"].to_numpy(float)[idx]
        cd = reg_m["cum_drho_uni"].to_numpy(float)[idx]
        zm = reg_m["z_mix_uni_m"].to_numpy(float)[idx]
        sal = float(meta.loc[meta.lake_id == lk, "salinity_gkg"].iloc[0])
        mero_ex = max((sal - 20.0) / 30.0, 0.0)
        gv = (
            pr["g0"] * np.exp(-cd / pr["rho_c"])
            * np.exp(-((np.maximum(z - zm, 0.0) / pr["Lz_m"]) ** 2))
            * np.exp(-pr["lam_mero"] * mero_ex * np.maximum(z - 3.0, 0.0) / 10.0)
            * np.exp(-((np.maximum(z - 22.0, 0.0) / 10.0) ** 2))
        )
        bg = reg_m["prior_uni"].to_numpy(float)[idx]
        bgs = reg_m["bg_surf_uni_c"].to_numpy(float)[idx]
        ac = np.nan_to_num(reg_m["air_c"].to_numpy(float)[idx], nan=5.0)
        for aname, col in col_map.items():
            sk = reg_m[col].to_numpy(float)[idx]
            ok = np.isfinite(sk)
            tb = np.nan_to_num(sk, nan=0.0) + pr["c_bias"] + pr["c_air_diff"] * (ac - np.nan_to_num(sk, nan=0.0))
            t_bulk_arms[aname][idx] = bg + np.where(ok, gv, 0.0) * (tb - bgs)

    for aname, arr in t_bulk_arms.items():
        reg_m[aname] = arr
    reg_m.to_parquet(DATA / "regional_modis_benchmark_points.parquet", index=False)

    reg_rows = []
    arms_r = ["prior_uni", "cci_l4", "modis_day_raw", "modis_day_dwl", "modis_night_raw", "modis_night_corr",
              "modis_dn_raw5050", "modis_dn_fused", "modis_night_prio"]
    for sub_name, mask in [
        ("common_day_and_night", reg_m["has_day"] & reg_m["has_night"]),
        ("all_any_modis_dn", reg_m["has_any"]),
    ]:
        s = reg_m[mask].copy()
        loss = quadrature_profiles(s, arms_r)
        if loss.empty:
            continue
        pl_mse = loss["mse"].groupby(level="lake_id").mean().pow(0.5)
        pl_shp = loss["shape_mse"].groupby(level="lake_id").mean().pow(0.5)
        for metric, pl in [("rmse_c", pl_mse), ("shape_rmse_c", pl_shp)]:
            reg_rows.append(dict(subset=sub_name, metric=metric, lakes=len(pl), profiles=len(loss),
                                 **{a: round(float(pl[a].mean()), 4) for a in arms_r}))
    reg_mod_df = pd.DataFrame(reg_rows)
    reg_mod_df.to_csv(RESULTS / "regional_modis_daynight_benchmark.csv", index=False)
    print("=== Step 3: Multi-Lake MODIS Day+Night Benchmark ===")
    print(reg_mod_df[reg_mod_df.subset == "common_day_and_night"][["metric", "prior_uni", "modis_day_raw", "modis_night_corr", "modis_night_prio", "cci_l4"]].to_string(index=False))


def main() -> None:
    modis_raw = pd.read_csv(INPUTS / "modis_daynight_multilake.csv")
    run_modis_analyses(modis_raw)


if __name__ == "__main__":
    main()
