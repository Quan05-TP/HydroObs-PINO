"""Step 1: Verify hydrological remote-sensing metadata and compute multi-sensor
spatial-resolution coverage scaling across the 199-lake Tibetan Plateau catalog."""
from __future__ import annotations

import shutil
import numpy as np
import pandas as pd

from config import INPUTS, RESULTS


def compute_202_lake_sensor_scaling() -> pd.DataFrame:
    """Quantify pure-water eroded-core pixel availability across 199 cataloged TP lakes
    under 1000 m (MODIS/CCI), 100 m (Landsat 8/9 TIRS), and 30 m (SDGSAT-1 TIS) resolutions."""
    sqc = pd.read_csv(INPUTS / "SITES_QC.csv")
    emp_df = pd.read_csv(INPUTS / "cci_empirical_core_pixels.csv")
    emp_df.to_csv(RESULTS / "cci_empirical_core_pixels.csv", index=False)

    d_cci = np.sqrt(emp_df["pix_km2"].mean())
    c_vals = (np.sqrt(emp_df["cci_area_km2"]) - np.sqrt(emp_df["cci_core_pix"]) * d_cci) / d_cci
    c_shore = float(np.median(c_vals))
    c_shore_iqr = (float(np.quantile(c_vals, 0.25)), float(np.quantile(c_vals, 0.75)))

    areas = sqc["area_m2"].dropna().to_numpy(float) / 1e6
    sensors = [
        ("MODIS / ESA CCI (1000 m)", 1.00),
        ("Landsat 8/9 TIRS (100 m)", 0.10),
        ("SDGSAT-1 TIS (30 m)", 0.03),
    ]
    scale_rows = []
    for sname, d_km in sensors:
        n_core = np.maximum(0.0, (np.sqrt(areas) - c_shore * d_km) / d_km) ** 2
        a_thresh_10 = (c_shore * d_km + np.sqrt(10.0) * d_km) ** 2
        a_thresh_1 = (c_shore * d_km + 1.0 * d_km) ** 2
        scale_rows.append(dict(
            sensor=sname,
            pixel_km=d_km,
            c_shore_calibrated=round(c_shore, 3),
            c_shore_q25=round(c_shore_iqr[0], 3),
            c_shore_q75=round(c_shore_iqr[1], 3),
            area_thresh_10core_km2=round(float(a_thresh_10), 3),
            area_thresh_1core_km2=round(float(a_thresh_1), 3),
            tp202_eligible_10core=int((n_core >= 10).sum()),
            tp202_total=len(areas),
            tp202_pct_eligible=round(100.0 * float((n_core >= 10).mean()), 1),
            tp202_area_pct_eligible=round(100.0 * float(areas[n_core >= 10].sum() / areas.sum()), 1),
        ))
    scale_df = pd.DataFrame(scale_rows)
    scale_df.to_csv(RESULTS / "sensor_resolution_scaling_tp202.csv", index=False)
    print("\n=== Sensor Spatial-Resolution Scaling across 199 Cataloged TP Lakes ===")
    print(scale_df.to_string(index=False))
    return scale_df


def main() -> None:
    print("=== Step 1: Verifying Hydrological Metadata & Multi-Sensor Spatial Scaling ===")
    shutil.copy2(INPUTS / "lake_hydrological_metadata.csv", RESULTS / "lake_hydrological_metadata.csv")
    meta = pd.read_csv(RESULTS / "lake_hydrological_metadata.csv")
    cols_show = [
        "display_name", "elev_m", "area_km2", "max_depth_m", "mean_depth_m",
        "salinity_gkg", "sdd_2010_2018_m", "kd_landsat_m_inv", "ice_days_yr",
        "field_profiles", "cci_warm_clear_pct",
    ]
    print(meta[cols_show].to_string(index=False))
    compute_202_lake_sensor_scaling()


if __name__ == "__main__":
    main()
