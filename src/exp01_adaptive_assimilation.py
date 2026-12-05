"""Step 2 (Experiment 1): HydroObs-PINO — Unified Dual-Scale Hydro-Physical Prior,
Stratification-Aware Kalman-Style Adaptive Vertical Gain, and Thermal-Inertia Lag Decay.

100% standalone & portable: reads exclusively from `data/inputs/` and fits ALL
hyperparameters strictly inside Leave-One-Lake-Out (LOLO) folds.
"""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

from config import (
    DATA, INPUTS, RESULTS, SYS_COLS,
    write_json, water_density_kgm3, t_max_density_c,
    peak_depth_index, can_bracket, quadrature_profiles, bootstrap_ci,
)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def load_regional_master() -> pd.DataFrame:
    sp = pd.read_parquet(INPUTS / "surface_pretruth.parquet")
    gp = pd.read_parquet(INPUTS / "gap_predictions.parquet")
    ref = pd.read_parquet(INPUTS / "native_references.parquet", filters=[("reference_panel", "=", "regional")])
    meta = pd.read_csv(RESULTS / "lake_hydrological_metadata.csv")
    wx = pd.read_parquet(INPUTS / "daily_weather_11lakes.parquet")

    df = (
        sp[
            SYS_COLS
            + [
                "satellite_off_c", "satellite_on_c", "candidate_off", "memory_on",
                "satellite_head_c", "gate_pass", "active", "skin_c", "last_skin_c",
                "same_day_pixels", "lake_pixels", "ice_fraction",
            ]
        ]
        .merge(
            gp[
                [
                    "query_id", "gap_eligible", "clim_eligible", "donor_age", "donor_skin",
                    "v29_decay", "v29_full", "v29_simple", "v29_clim",
                    "memory_decay", "memory_full", "memory_simple", "memory_clim",
                ]
            ],
            on="query_id",
            validate="one_to_one",
        )
        .merge(ref[["query_id", "series", "observed_c"]], on="query_id", validate="one_to_one")
        .merge(
            meta[
                [
                    "lake_id", "area_km2", "fetch_km", "max_depth_m", "mean_depth_m",
                    "salinity_gkg", "t_freeze_c", "t_max_dens_c", "kd_landsat_m_inv", "regime",
                ]
            ],
            on="lake_id",
            validate="many_to_one",
        )
        .merge(wx, on=["lake_id", "date"], how="left", validate="many_to_one")
    )

    df["obs_eligible"] = df["active"] | df["gap_eligible"]
    df["obs_age"] = np.where(df["active"], 0.0, np.where(df["gap_eligible"], df["donor_age"], np.nan))
    df["obs_skin"] = np.where(df["active"], df["last_skin_c"], np.where(df["gap_eligible"], df["donor_skin"], np.nan))
    df["obs_donor_date"] = df["date"] - pd.to_timedelta(np.nan_to_num(df["obs_age"], nan=0.0), unit="D")

    wx_donor = wx[["lake_id", "date", "air_c", "wind_ms", "sw_day_wm2"]].rename(
        columns={"date": "obs_donor_date", "air_c": "air_c_donor", "wind_ms": "wind_ms_donor", "sw_day_wm2": "sw_day_donor"}
    )
    df = df.merge(wx_donor, on=["lake_id", "obs_donor_date"], how="left")
    df["delta_air_c"] = np.where(df["obs_eligible"], df["air_c"] - df["air_c_donor"], 0.0)
    df["delta_air_c"] = df["delta_air_c"].fillna(0.0)

    rnp = pd.read_parquet(
        INPUTS / "regional_native_profiles.parquet",
        columns=["lake", "series", "date", "near_full"],
    ).drop_duplicates().rename(columns={"lake": "lake_id"})
    df = df.merge(rnp, on=["lake_id", "series", "date"], how="left")
    df["near_full"] = df["near_full"].fillna(False)

    m = df["date"].dt.month
    df["season"] = np.select([m.isin([3, 4, 5]), m.isin([6, 7, 8]), m.isin([9, 10, 11])], ["MAM", "JJA", "SON"], default="DJF")
    return df.sort_values(["lake_id", "series", "date", "depth_m"]).reset_index(drop=True)


def compute_profile_stratification(df: pd.DataFrame, bg_col: str) -> pd.DataFrame:
    """Compute prior-only UNESCO density stratification (cum_drho, z_mix, tau_phys, N^2)."""
    n = len(df)
    bg_surf = np.empty(n, dtype=np.float64)
    cum_drho = np.zeros(n, dtype=np.float64)
    z_mix = np.empty(n, dtype=np.float64)
    n2_local = np.zeros(n, dtype=np.float64)

    z_arr = df["depth_m"].to_numpy(np.float64)
    t_arr = df[bg_col].to_numpy(np.float64)
    s_arr = df["salinity_gkg"].to_numpy(np.float64)
    h_arr = df["max_depth_m"].to_numpy(np.float64)
    rho_arr = water_density_kgm3(t_arr, s_arr)

    g_const = 9.81
    drho_thresh = 0.10

    for _, idx in df.groupby(["lake_id", "series", "date"], sort=False).indices.items():
        z = z_arr[idx]
        t = t_arr[idx]
        rho = rho_arr[idx]
        hmax = h_arr[idx[0]]

        if len(z) == 1:
            bg_surf[idx] = t[0]
            cum_drho[idx] = 0.0
            z_mix[idx] = min(hmax, 10.0)
            continue

        dz = np.diff(z)
        if z[0] > 0.1 and dz[0] > 0.1:
            top_dt_dz = np.clip((t[1] - t[0]) / dz[0], -0.4, 0.2)
            t0_est = t[0] - top_dt_dz * min(z[0], 4.0)
        else:
            t0_est = t[0]
        bg_surf[idx] = t0_est

        rho0_est = float(water_density_kgm3(np.array([t0_est]), s_arr[idx[0]])[0])
        drho_top = max(rho[0] - rho0_est, 0.0)
        drho = np.diff(rho)
        pos_drho = np.maximum(drho, 0.0)
        cd = drho_top + np.concatenate([[0.0], np.cumsum(pos_drho)])
        cum_drho[idx] = cd

        n2_seg = (g_const / 1000.0) * np.maximum(drho, 0.0) / np.maximum(dz, 0.1)
        n2_node = np.empty(len(z), dtype=np.float64)
        n2_node[0] = n2_seg[0]
        n2_node[-1] = n2_seg[-1]
        if len(z) > 2:
            n2_node[1:-1] = 0.5 * (n2_seg[:-1] + n2_seg[1:])
        n2_local[idx] = n2_node

        above = np.flatnonzero(cd >= drho_thresh)
        if len(above) == 0:
            zm = min(float(hmax), max(float(z[-1]), 20.0), 35.0)
        else:
            k = above[0]
            if k == 0:
                zm = max(float(z[0]) * drho_thresh / max(drho_top, drho_thresh), 2.0)
            else:
                frac = (drho_thresh - cd[k - 1]) / max(cd[k] - cd[k - 1], 1e-9)
                zm = float(z[k - 1] + np.clip(frac, 0.0, 1.0) * (z[k] - z[k - 1]))
            zm = float(np.clip(zm, 2.0, min(float(hmax), 35.0)))
        z_mix[idx] = zm

    wind = np.nan_to_num(df["wind_ms"].to_numpy(np.float64), nan=3.5)
    lambda_ex = 15.0 + 4.5 * np.clip(wind, 0.5, 15.0)
    tau_phys = np.clip(4.186e6 * z_mix / (86400.0 * lambda_ex), 1.5, 35.0)

    return pd.DataFrame(
        {"bg_surf_c": bg_surf, "cum_drho": cum_drho, "z_mix_m": z_mix, "tau_phys_d": tau_phys, "n2_local": n2_local},
        index=df.index,
    )


def apply_convective_stability(df: pd.DataFrame, pred: np.ndarray, active_mask: np.ndarray) -> np.ndarray:
    """Top-down pairwise convective stability adjustment above T_md(S) for non-meromictic columns."""
    out = pred.copy()
    z_arr = df["depth_m"].to_numpy(np.float64)
    s_arr = df["salinity_gkg"].to_numpy(np.float64)
    tmd_arr = df["t_max_dens_c"].to_numpy(np.float64)

    for _, idx in df.groupby(["lake_id", "series", "date"], sort=False).indices.items():
        if not active_mask[idx].any() or s_arr[idx[0]] >= 20.0:
            continue
        t = out[idx].copy()
        tmd = tmd_arr[idx[0]]
        if np.all(t[: min(len(t), 4)] > tmd + 0.5):
            z = z_arr[idx]
            upper = np.flatnonzero(z <= 25.0)
            if len(upper) >= 2:
                tu = t[upper]
                for _ in range(len(upper)):
                    changed = False
                    for j in range(len(upper) - 1):
                        if tu[j] < tu[j + 1] and tu[j] > tmd + 0.5:
                            m_val = 0.5 * (tu[j] + tu[j + 1])
                            tu[j] = m_val
                            tu[j + 1] = m_val
                            changed = True
                    if not changed:
                        break
                t[upper] = tu
                out[idx] = t
    return out


def build_profile_weights(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    n = len(df)
    w_pt = np.zeros(n, dtype=np.float64)
    lakes = sorted(df["lake_id"].unique())
    lake_idx = df["lake_id"].map({lk: i for i, lk in enumerate(lakes)}).to_numpy(np.int64)
    z_arr = df["depth_m"].to_numpy(np.float64)

    prof_counts = {lk: 0 for lk in lakes}
    for (lk, _, _), idx in df.groupby(["lake_id", "series", "date"], sort=False).indices.items():
        z = z_arr[idx]
        if len(z) < 4 or (z[-1] - z[0]) < 6.0:
            continue
        dz = np.diff(z)
        if np.any(dz <= 0):
            continue
        w = np.empty(len(z), dtype=np.float64)
        w[0] = dz[0]
        w[-1] = dz[-1]
        if len(z) > 2:
            w[1:-1] = dz[:-1] + dz[1:]
        w /= 2.0 * (z[-1] - z[0])
        w_pt[idx] = w
        prof_counts[lk] += 1

    for lk in lakes:
        mask = df["lake_id"].eq(lk).to_numpy()
        if prof_counts[lk] > 0:
            w_pt[mask] /= prof_counts[lk]
    return w_pt, lake_idx, lakes


def fit_dual_scale_stack_lolo(df: pd.DataFrame, col_a: str, col_b: str) -> tuple[np.ndarray, pd.DataFrame]:
    w_pt, lake_idx, lakes = build_profile_weights(df)
    pa = df[col_a].to_numpy(np.float64)
    pb = df[col_b].to_numpy(np.float64)
    obs = df["observed_c"].to_numpy(np.float64)
    small_ind = sigmoid((50.0 - df["area_km2"].to_numpy(np.float64)) / 15.0)

    pred = np.empty(len(df), dtype=np.float64)
    rows = []
    for test_i, test_lake in enumerate(lakes):
        tr_mask = (lake_idx != test_i) & (w_pt > 0)
        te_mask = lake_idx == test_i
        tr_lakes = [i for i in range(len(lakes)) if i != test_i]
        li_tr, wp_tr = lake_idx[tr_mask], w_pt[tr_mask]

        def loss_fn(theta):
            b0, b_s = theta
            w = sigmoid(b0 + b_s * small_ind[tr_mask])
            p = w * pa[tr_mask] + (1.0 - w) * pb[tr_mask]
            e2 = (p - obs[tr_mask]) ** 2
            l_mses = [np.sqrt(np.sum(wp_tr[li_tr == li] * e2[li_tr == li])) for li in tr_lakes]
            return float(np.mean(l_mses)) + 0.002 * (b0**2 + b_s**2)

        res = minimize(loss_fn, x0=np.array([-1.5, 2.5]), method="BFGS")
        b0, b_s = res.x
        w_te = sigmoid(b0 + b_s * small_ind[te_mask])
        pred[te_mask] = w_te * pa[te_mask] + (1.0 - w_te) * pb[te_mask]
        rows.append(dict(
            held_out_lake=test_lake, b0=round(float(b0), 4), b_small=round(float(b_s), 4),
            w_pino_test=round(float(w_te.mean()), 4),
        ))
    return pred, pd.DataFrame(rows)


def adaptive_update_formula(
    theta: np.ndarray,
    bg: np.ndarray,
    bg_surf: np.ndarray,
    skin: np.ndarray,
    h_old: np.ndarray,
    depth: np.ndarray,
    cum_drho: np.ndarray,
    z_mix: np.ndarray,
    tau_phys: np.ndarray,
    age: np.ndarray,
    sal: np.ndarray,
    delta_air: np.ndarray,
    air_c: np.ndarray,
    eligible: np.ndarray,
    mode: str = "full",
) -> tuple[np.ndarray, np.ndarray]:
    g0 = sigmoid(theta[0])
    rho_c = np.exp(np.clip(theta[1], -2.5, 2.0))
    lz = np.exp(np.clip(theta[2], 0.5, 3.3))
    kappa_tau = np.exp(np.clip(theta[3], -2.5, 2.0))
    gamma_air = np.exp(np.clip(theta[4], -6.0, 0.5))
    c_bias = theta[5]
    c_air_diff = theta[6]
    c_drift = theta[7]
    lam_mero = np.exp(np.clip(theta[8], -4.0, 2.0))

    if mode == "static_gain":
        u = np.clip((depth - 3.0) / 17.0, 0.0, 1.0)
        g_vert = g0 * (1.0 - u * u * (3.0 - 2.0 * u))
    else:
        strat_barrier = np.exp(-cum_drho / rho_c)
        below_mld = np.maximum(depth - z_mix, 0.0)
        mld_taper = np.exp(-((below_mld / lz) ** 2))
        mero_excess = np.maximum((sal - 20.0) / 30.0, 0.0)
        mero_barrier = np.exp(-lam_mero * mero_excess * np.maximum(depth - 3.0, 0.0) / 10.0)
        deep_cap = np.exp(-((np.maximum(depth - 22.0, 0.0) / 10.0) ** 2))
        g_vert = g0 * strat_barrier * mld_taper * mero_barrier * deep_cap

    a_safe = np.nan_to_num(age, nan=0.0)
    if mode == "fixed_decay":
        alpha_age = np.exp(-a_safe / 3.0)
    elif mode == "undamped":
        alpha_age = np.ones_like(a_safe)
    else:
        alpha_age = np.exp(-a_safe / (kappa_tau * tau_phys) - gamma_air * np.abs(delta_air) * (a_safe > 0))

    skin_safe = np.nan_to_num(skin, nan=0.0)
    t_bulk_est = skin_safe + c_bias + c_air_diff * (air_c - skin_safe) + c_drift * delta_air * (a_safe > 0)
    innov = t_bulk_est - bg_surf

    eff_gain = np.where(eligible, g_vert * alpha_age, 0.0)
    pred = bg + eff_gain * innov
    return pred, eff_gain


def fit_adaptive_assimilation_lolo(
    df: pd.DataFrame, bg_col: str, strat: pd.DataFrame, mode: str = "full"
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    w_pt, lake_idx, lakes = build_profile_weights(df)

    bg = df[bg_col].to_numpy(np.float64)
    bg_surf = strat["bg_surf_c"].to_numpy(np.float64)
    cum_drho = strat["cum_drho"].to_numpy(np.float64)
    z_mix = strat["z_mix_m"].to_numpy(np.float64)
    tau_phys = strat["tau_phys_d"].to_numpy(np.float64)
    skin = df["obs_skin"].to_numpy(np.float64)
    h_old = df["satellite_head_c"].to_numpy(np.float64)
    depth = df["depth_m"].to_numpy(np.float64)
    age = df["obs_age"].to_numpy(np.float64)
    sal = df["salinity_gkg"].to_numpy(np.float64)
    delta_air = df["delta_air_c"].to_numpy(np.float64)
    air_c = np.nan_to_num(df["air_c"].to_numpy(np.float64), nan=5.0)
    eligible = df["obs_eligible"].to_numpy(bool)
    obs = df["observed_c"].to_numpy(np.float64)

    pred_out = np.empty(len(df), dtype=np.float64)
    gain_out = np.zeros(len(df), dtype=np.float64)
    fold_rows = []
    theta0 = np.array([1.2, np.log(0.45), np.log(10.0), np.log(0.6), np.log(0.05), -0.15, -0.04, 0.20, np.log(0.5)])

    for test_i, test_lake in enumerate(lakes):
        tr_lakes = [i for i in range(len(lakes)) if i != test_i]
        tr_mask = (lake_idx != test_i) & (w_pt > 0) & eligible
        te_mask = lake_idx == test_i

        bg_tr, bgs_tr, sk_tr, ho_tr = bg[tr_mask], bg_surf[tr_mask], skin[tr_mask], h_old[tr_mask]
        z_tr, cd_tr, zm_tr, tau_tr = depth[tr_mask], cum_drho[tr_mask], z_mix[tr_mask], tau_phys[tr_mask]
        ag_tr, s_tr, da_tr, ac_tr = age[tr_mask], sal[tr_mask], delta_air[tr_mask], air_c[tr_mask]
        el_tr, ob_tr = eligible[tr_mask], obs[tr_mask]
        li_tr, wp_tr = lake_idx[tr_mask], w_pt[tr_mask]
        tr_norm_groups = [(wp_tr[li_tr == li] / wp_tr[li_tr == li].sum(), li_tr == li) for li in tr_lakes if (li_tr == li).any()]

        def obj(theta):
            p, _ = adaptive_update_formula(
                theta, bg_tr, bgs_tr, sk_tr, ho_tr, z_tr, cd_tr, zm_tr, tau_tr,
                ag_tr, s_tr, da_tr, ac_tr, el_tr, mode=mode
            )
            e2 = (p - ob_tr) ** 2
            l_rmses = [np.sqrt(np.sum(wn * e2[m])) for wn, m in tr_norm_groups]
            return float(np.mean(l_rmses)) + 0.003 * np.sum((theta - theta0) ** 2)

        res = minimize(obj, x0=theta0, method="L-BFGS-B", options={"maxiter": 120})
        th = res.x
        p_te, g_te = adaptive_update_formula(
            th, bg[te_mask], bg_surf[te_mask], skin[te_mask], h_old[te_mask],
            depth[te_mask], cum_drho[te_mask], z_mix[te_mask], tau_phys[te_mask],
            age[te_mask], sal[te_mask], delta_air[te_mask], air_c[te_mask],
            eligible[te_mask], mode=mode
        )
        pred_out[te_mask] = p_te
        gain_out[te_mask] = g_te
        fold_rows.append(dict(
            held_out_lake=test_lake, mode=mode,
            g0=round(float(sigmoid(th[0])), 4),
            rho_c=round(float(np.exp(np.clip(th[1], -2.5, 2.0))), 4),
            Lz_m=round(float(np.exp(np.clip(th[2], 0.5, 3.3))), 3),
            kappa_tau=round(float(np.exp(np.clip(th[3], -2.5, 2.0))), 4),
            gamma_air=round(float(np.exp(np.clip(th[4], -6.0, 0.5))), 4),
            c_bias=round(float(th[5]), 4),
            c_air_diff=round(float(th[6]), 4),
            c_drift=round(float(th[7]), 4),
            lam_mero=round(float(np.exp(np.clip(th[8], -4.0, 2.0))), 4),
        ))

    pred_out = apply_convective_stability(df, pred_out, eligible)
    return pred_out, gain_out, pd.DataFrame(fold_rows)


def evaluate_thermocline(df: pd.DataFrame, arms: list[str]) -> pd.DataFrame:
    stats = {a: dict(pos=0, hit=0, neg=0, fa=0, tde_list=[]) for a in arms}
    z_arr = df["depth_m"].to_numpy(np.float64)
    obs_arr = df["observed_c"].to_numpy(np.float64)
    arm_arrs = {a: df[a].to_numpy(np.float64) for a in arms}

    for _, idx in df.groupby(["lake_id", "series", "date"], sort=False).indices.items():
        z = z_arr[idx]
        if len(z) < 4 or (z[-1] - z[0]) < 6.0 or np.any(np.diff(z) <= 0):
            continue
        obs = obs_arr[idx]
        obs_idx = peak_depth_index(z, obs)
        is_pos = obs_idx >= 0
        is_neg = (obs_idx == -2) and can_bracket(z)
        z_obs_tc = 0.5 * (z[obs_idx] + z[obs_idx + 1]) if is_pos else np.nan
        for a in arms:
            pr = arm_arrs[a][idx]
            pr_idx = peak_depth_index(z, pr)
            if is_pos:
                stats[a]["pos"] += 1
                if pr_idx == obs_idx:
                    stats[a]["hit"] += 1
                if pr_idx >= 0:
                    z_pr_tc = 0.5 * (z[pr_idx] + z[pr_idx + 1])
                    stats[a]["tde_list"].append(abs(z_pr_tc - z_obs_tc))
            elif is_neg:
                stats[a]["neg"] += 1
                if pr_idx >= 0:
                    stats[a]["fa"] += 1

    rows = []
    for a in arms:
        s = stats[a]
        tpr = s["hit"] / max(s["pos"], 1)
        fpr = s["fa"] / max(s["neg"], 1)
        prec = s["hit"] / max(s["hit"] + s["fa"], 1)
        f1 = 2 * prec * tpr / max(prec + tpr, 1e-9)
        tde = float(np.mean(s["tde_list"])) if s["tde_list"] else np.nan
        rows.append(dict(
            method=a, positives=s["pos"], hits=s["hit"], negatives=s["neg"], false_alarms=s["fa"],
            recall_pct=round(100 * tpr, 1), fpr_pct=round(100 * fpr, 1),
            precision_pct=round(100 * prec, 1), f1_pct=round(100 * f1, 1),
            tde_m=round(tde, 2) if np.isfinite(tde) else np.nan,
        ))
    return pd.DataFrame(rows)


def evaluate_qinghai_external(median_params: dict) -> pd.DataFrame:
    q = pd.read_parquet(INPUTS / "qinghai_2020_pretruth.parquet")
    readings = pd.read_csv(INPUTS / "qinghai_figure_readings.csv")
    cci = pd.read_csv(INPUTS / "qinghai_cci_history.csv", parse_dates=["date"])
    qh_wx = pd.read_parquet(INPUTS / "daily_weather_qinghai2020.parquet")

    q = q.merge(cci[["date", "skin_c", "ice_fraction", "same_day_pixels"]], on="date", how="left")
    q = q.merge(qh_wx, on="date", how="left")
    q = q.sort_values(["date", "depth_m"]).reset_index(drop=True)

    q["salinity_gkg"] = 14.2
    q["max_depth_m"] = 32.8
    q["t_max_dens_c"] = t_max_density_c(14.2)
    q["series"] = "qinghai"

    strat = compute_profile_stratification(q, "background_c")
    el = q["active"].to_numpy(bool)
    z = q["depth_m"].to_numpy(np.float64)
    bg = q["background_c"].to_numpy(np.float64)
    bg_surf = strat["bg_surf_c"].to_numpy(np.float64)
    cd = strat["cum_drho"].to_numpy(np.float64)
    zm = strat["z_mix_m"].to_numpy(np.float64)
    skin = np.nan_to_num(q["skin_c"].to_numpy(np.float64), nan=0.0)
    ac = np.nan_to_num(q["air_c"].to_numpy(np.float64), nan=10.0)

    g_adap = (
        median_params["g0"]
        * np.exp(-cd / median_params["rho_c"])
        * np.exp(-((np.maximum(z - zm, 0.0) / median_params["Lz_m"]) ** 2))
        * np.exp(-((np.maximum(z - 22.0, 0.0) / 10.0) ** 2))
    )
    t_bulk = skin + median_params["c_bias"] + median_params["c_air_diff"] * (ac - skin)
    q["adaptive"] = bg + np.where(el, g_adap, 0.0) * (t_bulk - bg_surf)
    q["adaptive"] = apply_convective_stability(q, q["adaptive"].to_numpy(), el)
    q["g_adap"] = np.where(el, g_adap, 0.0)
    q["z_mix_m"] = zm

    q["month"] = q["date"].dt.month
    merged = q.merge(readings, on=["month", "depth_m"], how="inner")
    merged.to_parquet(RESULTS / "qinghai_2020_comparison.parquet", index=False)

    rows = []
    for m, g in merged.groupby("month"):
        truth = g.groupby("depth_m")["figure_C"].first().sort_index()
        zv = truth.index.to_numpy(float)
        w = (np.r_[0, np.diff(zv)] + np.r_[np.diff(zv), 0]) / (2 * np.ptp(zv))
        for arm in ["background_c", "actual", "adaptive"]:
            wide = g.pivot(index="date", columns="depth_m", values=arm)[zv]
            er = wide.to_numpy() - truth.to_numpy()
            mean_er = er.mean(axis=0)
            bias = float(mean_er @ w)
            m_rmse = float(np.sqrt((mean_er**2) @ w))
            m_shape = float(np.sqrt(max(0.0, m_rmse**2 - bias**2)))
            contrast = float((wide.iloc[:, 0] - wide.iloc[:, -1]).mean())
            obs_contrast = float(truth.iloc[0] - truth.iloc[-1])
            rows.append(dict(
                month=int(m), method=arm,
                monthly_rmse_c=round(m_rmse, 3), monthly_shape_c=round(m_shape, 3),
                monthly_bias_c=round(bias, 3),
                obs_contrast_0p5_15m=round(obs_contrast, 3),
                model_contrast_0p5_15m=round(contrast, 3),
                contrast_err_c=round(contrast - obs_contrast, 3),
                mean_zmix_m=round(float(g["z_mix_m"].mean()), 2),
                mean_g_15m=round(float(g.loc[g.depth_m == 15.0, "g_adap"].mean()), 3),
            ))
    res_df = pd.DataFrame(rows)
    res_df.to_csv(RESULTS / "qinghai_2020_adaptive_scores.csv", index=False)
    return res_df


def evaluate_paiku_disjoint(fold_params_df: pd.DataFrame) -> pd.DataFrame:
    pk = pd.read_parquet(INPUTS / "paiku_late_pretruth.parquet")
    ref = pd.read_parquet(INPUTS / "native_references.parquet", filters=[("reference_panel", "=", "FV")])
    pk = pk.merge(ref[["query_id", "observed_c", "series"]], on="query_id", validate="one_to_one")

    cci_pk = pd.read_parquet(INPUTS / "cci_daily.parquet", filters=[("lake_id", "=", "paiku_co")])
    pk["obs_eligible"] = pk["gap_eligible"].astype(bool)
    pk["obs_age"] = np.where(pk["obs_eligible"], pk["donor_age"], np.nan)
    pk["obs_donor_date"] = pk["date"] - pd.to_timedelta(np.nan_to_num(pk["obs_age"], nan=0.0), unit="D")
    pk = pk.merge(
        cci_pk[["date", "skin_c"]].rename(columns={"date": "obs_donor_date", "skin_c": "donor_skin"}),
        on="obs_donor_date", how="left",
    )

    wx_pk = pd.read_parquet(INPUTS / "daily_weather_paiku_full.parquet")
    pk = pk.merge(wx_pk[["date", "air_c", "wind_ms"]], on="date", how="left")
    pk = pk.merge(
        wx_pk[["date", "air_c"]].rename(columns={"date": "obs_donor_date", "air_c": "air_c_donor"}),
        on="obs_donor_date", how="left",
    )
    pk["delta_air_c"] = (pk["air_c"] - pk["air_c_donor"]).fillna(0.0)
    pk["salinity_gkg"] = 1.70
    pk["max_depth_m"] = 72.8
    pk["t_max_dens_c"] = t_max_density_c(1.70)
    pk = pk.sort_values(["lake_id", "series", "date", "depth_m"]).reset_index(drop=True)

    p = fold_params_df[fold_params_df.held_out_lake.eq("paiku_co")].iloc[0]
    strat = compute_profile_stratification(pk, "prior")
    z = pk["depth_m"].to_numpy(float)
    bg = pk["prior"].to_numpy(float)
    bgs = strat["bg_surf_c"].to_numpy(float)
    cd = strat["cum_drho"].to_numpy(float)
    zm = strat["z_mix_m"].to_numpy(float)
    tau = strat["tau_phys_d"].to_numpy(float)
    el = pk["obs_eligible"].to_numpy(bool) & pk["donor_skin"].notna().to_numpy(bool)
    age = np.nan_to_num(pk["obs_age"].to_numpy(float), nan=0.0)
    skin = np.nan_to_num(pk["donor_skin"].to_numpy(float), nan=0.0)
    da = pk["delta_air_c"].to_numpy(float)
    ac = np.nan_to_num(pk["air_c"].to_numpy(float), nan=5.0)

    g_adap = (
        p["g0"]
        * np.exp(-cd / p["rho_c"])
        * np.exp(-((np.maximum(z - zm, 0.0) / p["Lz_m"]) ** 2))
        * np.exp(-((np.maximum(z - 22.0, 0.0) / 10.0) ** 2))
    )
    alpha = np.exp(-age / (p["kappa_tau"] * tau) - p["gamma_air"] * np.abs(da) * (age > 0))
    t_bulk = skin + p["c_bias"] + p["c_air_diff"] * (ac - skin) + p["c_drift"] * da * (age > 0)
    pk["adaptive"] = bg + np.where(el, g_adap * alpha, 0.0) * (t_bulk - bgs)
    pk["adaptive"] = apply_convective_stability(pk, pk["adaptive"].to_numpy(), el)

    sub = pk[pk.gap_eligible].copy()
    sub[["lake_id", "station", "date", "depth_m", "observed_c", "prior", "decay", "undamped", "adaptive"]].to_parquet(
        RESULTS / "paiku_disjoint_comparison.parquet", index=False
    )
    arms = ["prior", "decay", "undamped", "adaptive"]
    rows = []
    for label, g in [("both", sub), *list(sub.groupby("station"))]:
        loss = quadrature_profiles(g, arms, group_cols=["lake_id", "station", "date"])
        for metric in ["mse", "shape_mse"]:
            sc = loss[metric].mean().pow(0.5)
            rows.append(dict(station=label, metric=metric, profiles=len(loss), **{a: round(float(sc[a]), 4) for a in arms}))
    res_df = pd.DataFrame(rows)
    res_df.to_csv(RESULTS / "paiku_disjoint_adaptive_scores.csv", index=False)
    return res_df


def main() -> None:
    print("=== Step 2: HydroObs-PINO Dual-Scale Prior & Stratification-Aware Adaptive Assimilation ===")
    df = load_regional_master()
    print(f"Loaded {len(df)} native points across {df.lake_id.nunique()} lakes.")

    df["prior_uni"], prior_params = fit_dual_scale_stack_lolo(df, "satellite_off_c", "candidate_off")
    prior_params.to_csv(RESULTS / "lolo_prior_fusion_params.csv", index=False)
    df["prior_5050"] = 0.5 * (df["satellite_off_c"] + df["candidate_off"])

    strat_uni = compute_profile_stratification(df, "prior_uni")
    strat_pino = compute_profile_stratification(df, "satellite_off_c")
    strat_mem = compute_profile_stratification(df, "candidate_off")

    df["z_mix_uni_m"] = strat_uni["z_mix_m"]
    df["tau_phys_uni_d"] = strat_uni["tau_phys_d"]
    df["cum_drho_uni"] = strat_uni["cum_drho"]
    df["bg_surf_uni_c"] = strat_uni["bg_surf_c"]

    df["hydroobs_uni"], df["g_adap_uni"], params_uni = fit_adaptive_assimilation_lolo(df, "prior_uni", strat_uni, mode="full")
    df["ablation_static_gain"], _, _ = fit_adaptive_assimilation_lolo(df, "prior_uni", strat_uni, mode="static_gain")
    df["ablation_fixed_decay"], _, _ = fit_adaptive_assimilation_lolo(df, "prior_uni", strat_uni, mode="fixed_decay")
    df["ablation_undamped"], _, _ = fit_adaptive_assimilation_lolo(df, "prior_uni", strat_uni, mode="undamped")
    df["hydroobs_pino"], _, _ = fit_adaptive_assimilation_lolo(df, "satellite_off_c", strat_pino, mode="full")
    df["hydroobs_mem"], df["g_adap_mem"], params_mem = fit_adaptive_assimilation_lolo(df, "candidate_off", strat_mem, mode="full")
    df["hydroobs_uni_sameday"] = np.where(df["active"], df["hydroobs_uni"], df["prior_uni"])

    params_uni.to_csv(RESULTS / "lolo_adaptive_assimilation_params.csv", index=False)
    params_mem.to_csv(RESULTS / "lolo_adaptive_mem_params.csv", index=False)

    save_cols = SYS_COLS + [
        "series", "observed_c", "season", "near_full", "active", "gap_eligible", "obs_eligible",
        "obs_age", "obs_skin", "delta_air_c", "air_c", "wind_ms", "sw_day_wm2", "dwl_index",
        "same_day_pixels", "lake_pixels", "ice_fraction",
        "satellite_off_c", "satellite_on_c", "v29_decay", "v29_full", "v29_simple",
        "candidate_off", "memory_on", "memory_decay", "memory_full", "memory_simple",
        "prior_5050", "prior_uni", "hydroobs_pino", "hydroobs_mem",
        "hydroobs_uni_sameday", "ablation_static_gain", "ablation_fixed_decay", "ablation_undamped",
        "hydroobs_uni", "g_adap_uni", "g_adap_mem", "z_mix_uni_m", "tau_phys_uni_d", "cum_drho_uni", "bg_surf_uni_c",
    ]
    df[save_cols].to_parquet(DATA / "regional_hydroobs_predictions.parquet", index=False)

    arms = [
        "satellite_off_c", "satellite_on_c", "v29_decay", "v29_simple", "v29_full",
        "candidate_off", "memory_on", "memory_decay",
        "prior_5050", "prior_uni",
        "hydroobs_pino", "hydroobs_mem",
        "hydroobs_uni_sameday", "ablation_static_gain", "ablation_fixed_decay", "ablation_undamped",
        "hydroobs_uni",
    ]
    summary_rows = []
    for subset_name, sub_df in [
        ("all_regional", df),
        ("same_day_active", df[df["active"]]),
        ("short_gaps", df[df["gap_eligible"]]),
        ("near_full", df[df["near_full"]]),
    ]:
        loss = quadrature_profiles(sub_df, arms)
        per_lake_rmse = loss["mse"].groupby(level="lake_id").mean().pow(0.5)
        per_lake_shape = loss["shape_mse"].groupby(level="lake_id").mean().pow(0.5)
        per_lake_heat = loss["heat_mae"].groupby(level="lake_id").mean()
        if subset_name == "all_regional":
            per_lake_rmse.round(4).to_csv(RESULTS / "per_lake_rmse_all.csv")
            per_lake_shape.round(4).to_csv(RESULTS / "per_lake_shape_all.csv")
            per_lake_heat.round(2).to_csv(RESULTS / "per_lake_heat_all.csv")
        elif subset_name == "short_gaps":
            per_lake_rmse.round(4).to_csv(RESULTS / "per_lake_rmse_gaps.csv")
        for a in arms:
            diff_vs_prior = (per_lake_rmse[a] - per_lake_rmse["prior_uni"]).to_numpy()
            ci_lo, ci_hi = bootstrap_ci(diff_vs_prior)
            diff_vs_old = (per_lake_rmse[a] - per_lake_rmse["satellite_on_c"]).to_numpy()
            old_lo, old_hi = bootstrap_ci(diff_vs_old)
            summary_rows.append(dict(
                subset=subset_name, method=a, lakes=len(per_lake_rmse), profiles=len(loss),
                rmse_c=round(float(per_lake_rmse[a].mean()), 4),
                shape_rmse_c=round(float(per_lake_shape[a].mean()), 4),
                heat_mae_mjm2=round(float(per_lake_heat[a].mean()), 2),
                delta_vs_prior_uni=round(float(diff_vs_prior.mean()), 4),
                ci95_lo=round(ci_lo, 4), ci95_hi=round(ci_hi, 4),
                wins_vs_prior_uni=int((diff_vs_prior < -1e-6).sum()),
                delta_vs_old_sat=round(float(diff_vs_old.mean()), 4),
                old_ci95_lo=round(old_lo, 4), old_ci95_hi=round(old_hi, 4),
            ))
    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(RESULTS / "benchmark_summary_all_subsets.csv", index=False)

    df["depth_band"] = pd.cut(df["depth_m"], [-0.1, 3.0, 10.0, 20.0, 1000.0], labels=["0-3 m", "3-10 m", "10-20 m", ">20 m"])
    key_arms = ["satellite_off_c", "v29_decay", "candidate_off", "memory_decay", "prior_uni", "ablation_static_gain", "hydroobs_uni"]
    depth_rows = []
    for band, g in df.groupby("depth_band", observed=True):
        err_lk = g[key_arms].sub(g["observed_c"], axis=0).pow(2).groupby(g["lake_id"]).mean().pow(0.5)
        row = {"depth_band": str(band), "lakes": len(err_lk), "points": len(g)}
        for a in key_arms:
            row[a] = round(float(err_lk[a].mean()), 4)
        depth_rows.append(row)
    pd.DataFrame(depth_rows).to_csv(RESULTS / "depth_band_rmse.csv", index=False)

    season_rows = []
    for sea, g in df.groupby("season"):
        loss = quadrature_profiles(g, key_arms)
        if loss.empty:
            continue
        sc = loss["mse"].groupby(level="lake_id").mean().pow(0.5)
        row = {"season": sea, "lakes": len(sc), "profiles": len(loss)}
        for a in key_arms:
            row[a] = round(float(sc[a].mean()), 4)
        season_rows.append(row)
    pd.DataFrame(season_rows).to_csv(RESULTS / "season_rmse.csv", index=False)

    evaluate_thermocline(df, key_arms).to_csv(RESULTS / "thermocline_all.csv", index=False)
    evaluate_thermocline(df[df["gap_eligible"]], key_arms).to_csv(RESULTS / "thermocline_gaps.csv", index=False)

    med_params = params_uni[["g0", "rho_c", "Lz_m", "kappa_tau", "gamma_air", "c_bias", "c_air_diff", "c_drift", "lam_mero"]].median().to_dict()
    write_json(RESULTS / "hydroobs_median_params.json", med_params)
    qh_df = evaluate_qinghai_external(med_params)
    pk_df = evaluate_paiku_disjoint(params_uni)

    b_all = sum_df[(sum_df.subset == "all_regional") & (sum_df.method.isin(["satellite_on_c", "memory_decay", "prior_uni", "hydroobs_uni", "hydroobs_mem"]))]
    print("\nKey Regional LOLO Metrics:")
    print(b_all[["method", "rmse_c", "shape_rmse_c", "heat_mae_mjm2"]].to_string(index=False))
    print("\nQinghai Lake 2020 Adaptive RMSE:", qh_df[qh_df.method == "adaptive"][["month", "monthly_rmse_c"]].to_dict("records"))
    print("Paiku Disjoint Both-Station RMSE:", pk_df[(pk_df.station == "both") & (pk_df.metric == "mse")][["prior", "decay", "adaptive"]].to_dict("records"))


if __name__ == "__main__":
    main()
