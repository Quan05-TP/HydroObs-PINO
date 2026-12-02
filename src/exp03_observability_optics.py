"""Step 4A (Experiment 3): Formal Vertical Observability, Surface-to-Depth Sensitivity Kernel,
Compensated-Interior Null-Space Persistence by Stratification Regime, and
Optical Water Clarity (Kd) Synergy Diagnostics.

100% standalone & portable: computes all impulse kernels and compensated dipole null-space
metrics directly from the bundled 64-layer finite-volume NetCDF archives (`data/inputs/fv_nc/`).
"""
from __future__ import annotations

import shutil
import warnings
import numpy as np
import pandas as pd
import xarray as xr

warnings.filterwarnings("ignore")

from config import INPUTS, FV_NC, RESULTS, FV_LAKES, water_density_kgm3


def analyze_surface_sensitivity_and_nullspace() -> None:
    meta = pd.read_csv(RESULTS / "lake_hydrological_metadata.csv").set_index("lake_id")
    kernel_rows, event_obs_rows, null_rows = [], [], []

    for lake in FV_LAKES:
        sal = float(meta.loc[lake, "salinity_gkg"])
        with xr.open_dataset(FV_NC / f"pulses_{lake}.nc") as dsp, \
             xr.open_dataset(FV_NC / f"twins_{lake}.nc") as dst:
            z = dsp["depth_m"].values.astype(float)
            vol = dst["relative_layer_volume_m"].values.astype(float)
            p_dates = pd.to_datetime(dsp["event_date"].values)
            t_dates = pd.to_datetime(dst["event"].values)
            t_map = {d: i for i, d in enumerate(t_dates)}

            t_plus = dsp["daily_temperature_C"].sel(case="plus").values.astype(float)
            t_minus = dsp["daily_temperature_C"].sel(case="minus").values.astype(float)
            t_none = dsp["daily_temperature_C"].sel(case="none").values.astype(float)
            K = 0.5 * (t_plus - t_minus)

            tw_vals = dst["daily_mean_C"].values.astype(float)
            tw_pert = dst["positive_perturbation_C"].values.astype(float)

            for ei, dt in enumerate(p_dates):
                mo = dt.month
                season = "MAM" if mo in (3, 4, 5) else ("JJA" if mo in (6, 7, 8) else ("SON" if mo in (9, 10, 11) else "DJF"))
                t0 = t_none[ei, 0, :]
                rho0 = water_density_kgm3(t0, sal)
                cd = np.concatenate([[0.0], np.cumsum(np.maximum(np.diff(rho0), 0.0))])
                above = np.flatnonzero(cd >= 0.10)
                z_mix0 = float(z[above[0]]) if len(above) > 0 else float(z[-1])
                dt_top_15 = float(t0[0] - np.interp(15.0, z, t0))
                strat_state = "Stratified (dT>=2C)" if dt_top_15 >= 2.0 else "Weak/Mixed (dT<2C)"

                for lag in [1, 3, 7, 14, 30]:
                    kl = np.maximum(K[ei, lag, :], 0.0)
                    k_surf = max(kl[0], 1e-6)
                    below_e = np.flatnonzero(kl < k_surf / np.e)
                    z_obs_efold = float(z[below_e[0]]) if len(below_e) > 0 else float(z[-1])
                    above_01 = np.flatnonzero(kl >= 0.05)
                    z_obs_005 = float(z[above_01[-1]]) if len(above_01) > 0 else 0.0
                    fwc = float(np.sum(vol * kl) / np.sum(vol))

                    event_obs_rows.append(dict(
                        lake_id=lake, event_date=dt, month=mo, season=season,
                        strat_state=strat_state, z_mix_init_m=z_mix0, dt_top_15_c=dt_top_15,
                        lag_day=lag, k_surf=float(kl[0]), z_obs_efold_m=z_obs_efold,
                        z_obs_005_m=z_obs_005, col_frac_sensitive=fwc,
                    ))
                    for bname, mask in [("0-3 m", z <= 3), ("3-10 m", (z > 3) & (z <= 10)),
                                        ("10-20 m", (z > 10) & (z <= 20)), (">20 m", z > 20)]:
                        if mask.any():
                            kernel_rows.append(dict(
                                lake_id=lake, event_date=dt, season=season, strat_state=strat_state,
                                lag_day=lag, band=bname,
                                mean_kernel=float(np.average(kl[mask], weights=vol[mask])),
                            ))

                if dt in t_map:
                    ti = t_map[dt]
                    delta_tw = np.abs(tw_vals[ti, 1] - tw_vals[ti, 0])
                    init_gap = np.abs(2.0 * tw_pert)
                    for day_idx, elapsed in [(0, 1), (6, 7), (13, 14), (29, 30)]:
                        for bname, mask in [("0-3 m", z <= 3), ("3-10 m", (z > 3) & (z <= 10)),
                                            ("10-20 m", (z > 10) & (z <= 20)), (">20 m", z > 20)]:
                            if not mask.any():
                                continue
                            gap_now = float(np.average(delta_tw[day_idx, mask], weights=vol[mask]))
                            gap_init = float(np.average(init_gap[mask], weights=vol[mask]))
                            null_rows.append(dict(
                                lake_id=lake, event_date=dt, season=season, strat_state=strat_state,
                                z_mix_init_m=z_mix0, elapsed_day=elapsed, band=bname,
                                abs_gap_c=gap_now, init_gap_c=gap_init,
                                persistence_ratio=gap_now / gap_init if gap_init > 1e-4 else np.nan,
                                surface_gap_c=float(delta_tw[day_idx, 0]),
                            ))

    obs_df = pd.DataFrame(event_obs_rows)
    kern_df = pd.DataFrame(kernel_rows)
    null_df = pd.DataFrame(null_rows)
    obs_df.to_csv(RESULTS / "observability_depth_events.csv", index=False)
    kern_df.to_csv(RESULTS / "sensitivity_kernel_bands.csv", index=False)
    null_df.to_csv(RESULTS / "nullspace_persistence_by_regime.csv", index=False)

    obs_sum = (
        obs_df.groupby(["lag_day", "strat_state", "lake_id"])[["z_mix_init_m", "z_obs_efold_m", "z_obs_005_m", "k_surf", "col_frac_sensitive"]]
        .mean().groupby(level=["lag_day", "strat_state"]).mean().round(3).reset_index()
    )
    obs_sum.to_csv(RESULTS / "observability_depth_summary.csv", index=False)

    null_sum = (
        null_df.groupby(["elapsed_day", "strat_state", "band", "lake_id"])[["abs_gap_c", "persistence_ratio", "surface_gap_c"]]
        .mean().groupby(level=["elapsed_day", "strat_state", "band"]).mean().round(4).reset_index()
    )
    null_sum.to_csv(RESULTS / "nullspace_regime_summary.csv", index=False)

    shutil.copy2(INPUTS / "optical_clarity_observability_fv.csv", RESULTS / "optical_clarity_observability_fv.csv")
    shutil.copy2(INPUTS / "optical_replay_scores.csv", RESULTS / "optical_replay_tangra_zhari.csv")

    print("=== Step 4A: Vertical Observability Depth z_obs (Lake-Equal) ===")
    print(obs_sum[obs_sum["lag_day"].isin([1, 7, 30])].to_string(index=False))
    print("\n=== Day-30 Compensated-Interior Null-Space Persistence (>20 m) ===")
    print(null_sum[(null_sum["elapsed_day"] == 30) & (null_sum["band"] == ">20 m")].to_string(index=False))


def main() -> None:
    analyze_surface_sensitivity_and_nullspace()


if __name__ == "__main__":
    main()
