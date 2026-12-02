"""Central portable configuration and shared utilities for HydroObs-PINO.

All paths resolve relative to the repository root so the entire benchmark,
all tables, and all figures reproduce cleanly on Linux, macOS, and Windows
without external local directory dependencies.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

# Portable repository paths
PROJ = Path(__file__).resolve().parents[1]
SRC = PROJ / "src"
DATA = PROJ / "data"
INPUTS = DATA / "inputs"
FV_NC = INPUTS / "fv_nc"
RESULTS = PROJ / "results"
FIGURES = PROJ / "figures"
PAPER = PROJ / "paper"
PAPER_FIGS = PAPER / "figures"

for _d in (DATA, INPUTS, RESULTS, FIGURES):
    _d.mkdir(parents=True, exist_ok=True)

SYS_COLS = ["query_id", "lake_id", "date", "depth_m"]

LAKE_DISPLAY = {
    "bangong_co_east": "Bangong (E)",
    "longmu_co": "Longmu",
    "langa_co": "Langa",
    "paiku_co": "Paiku",
    "dagze_co": "Dagze",
    "selin_co": "Siling",
    "bamu_co": "Bamu",
    "nam_co": "Nam",
    "pangduo_reservoir": "Pangduo",
    "ngoring": "Ngoring",
    "mang_co_se": "Mang (SE)",
}

LAKE_ORDER = [
    "bangong_co_east",
    "longmu_co",
    "langa_co",
    "paiku_co",
    "dagze_co",
    "selin_co",
    "bamu_co",
    "nam_co",
    "pangduo_reservoir",
    "ngoring",
    "mang_co_se",
]

LAKE_REGIME = {
    "bangong_co_east": "Freshwater dimictic",
    "longmu_co": "Hypersaline meromictic",
    "langa_co": "Brackish dimictic",
    "paiku_co": "Brackish dimictic",
    "dagze_co": "Saline meromictic",
    "selin_co": "Brackish dimictic",
    "bamu_co": "Brackish dimictic",
    "nam_co": "Brackish dimictic",
    "pangduo_reservoir": "Freshwater reservoir",
    "ngoring": "Freshwater dimictic",
    "mang_co_se": "Freshwater dimictic",
}

LAKE_ELEV_M = {
    "bangong_co_east": 4241.0,
    "longmu_co": 5004.0,
    "langa_co": 4572.0,
    "paiku_co": 4591.0,
    "dagze_co": 4459.0,
    "selin_co": 4542.0,
    "bamu_co": 4561.0,
    "nam_co": 4724.0,
    "pangduo_reservoir": 4095.0,
    "ngoring": 4272.0,
    "mang_co_se": 4313.0,
}

FV_LAKES = ("bamu_co", "langa_co", "ngoring", "paiku_co")


def read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path: str | Path, obj: dict) -> None:
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256_file(path: str | Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def water_density_kgm3(temp_c: np.ndarray, salinity_gkg: float | np.ndarray = 0.0) -> np.ndarray:
    """UNESCO 1981 / Millero-Poisson 1-atm equation of state for lake/saline water (kg m^-3)."""
    t = np.asarray(temp_c, dtype=np.float64)
    s = np.asarray(salinity_gkg, dtype=np.float64)
    rho0 = (
        999.842594
        + 6.793952e-2 * t
        - 9.095290e-3 * t**2
        + 1.001685e-4 * t**3
        - 1.120083e-6 * t**4
        + 6.536332e-9 * t**5
    )
    a = 8.24493e-1 - 4.0899e-3 * t + 7.6438e-5 * t**2 - 8.2467e-7 * t**3 + 5.3875e-9 * t**4
    b = -5.72466e-3 + 1.0227e-4 * t - 1.6546e-6 * t**2
    c = 4.8314e-4
    return rho0 + a * s + b * np.power(np.maximum(s, 0.0), 1.5) + c * s**2


def t_max_density_c(salinity_gkg: float) -> float:
    """Temperature of maximum density (deg C) as a function of salinity (g/kg)."""
    return max(-0.054 * salinity_gkg, 3.98 - 0.216 * salinity_gkg)


def peak_depth_index(z: np.ndarray, temperatures: np.ndarray) -> int:
    """Native-depth bracketed peak-cooling thermocline detector.

    Returns interval index (>=0) for a resolvable thermocline, -2 for weak cooling,
    or -1 when sampling geometry cannot bracket a unique peak.
    """
    n = len(z)
    if n < 4 or (z[-1] - z[0]) < 6.0:
        return -1
    max_cooling = -np.inf
    runner_up = -np.inf
    peak = -1
    for i in range(n - 1):
        dz = z[i + 1] - z[i]
        cooling = (temperatures[i] - temperatures[i + 1]) / dz
        if cooling > max_cooling:
            runner_up = max_cooling
            max_cooling = cooling
            peak = i
        elif cooling > runner_up:
            runner_up = cooling
    if max_cooling < 0.1 or (temperatures[peak] - temperatures[peak + 1]) < 0.5:
        return -2
    if peak == 0 or peak == n - 2:
        return -1
    if (
        (z[peak] - z[peak - 1]) > 5.0
        or (z[peak + 1] - z[peak]) > 5.0
        or (z[peak + 2] - z[peak + 1]) > 5.0
        or (max_cooling - runner_up) < 0.02
    ):
        return -1
    return peak


def can_bracket(z: np.ndarray) -> bool:
    """True if at least three consecutive measurement gaps are <=5 m across >=6 m span."""
    n = len(z)
    if n < 4 or (z[-1] - z[0]) < 6.0:
        return False
    for i in range(n - 3):
        if max(z[i + 1] - z[i], z[i + 2] - z[i + 1], z[i + 3] - z[i + 2]) <= 5.0:
            return True
    return False


def quadrature_profiles(df: pd.DataFrame, arms: list[str], group_cols: list[str] | None = None) -> pd.DataFrame:
    """Trapezoidal native-depth weighted MSE, centered shape MSE, bias, and heat MAE per profile."""
    if group_cols is None:
        group_cols = ["lake_id", "series", "date"]
    out_rows = []
    idx_tuples = []
    df_s = df.sort_values(group_cols + ["depth_m"])
    obs_arr = df_s["observed_c"].to_numpy(np.float64)
    z_arr = df_s["depth_m"].to_numpy(np.float64)
    arm_mat = np.column_stack([df_s[a].to_numpy(np.float64) for a in arms])

    for key, idx in df_s.groupby(group_cols, sort=False).indices.items():
        z = z_arr[idx]
        if len(z) < 4:
            continue
        span = z[-1] - z[0]
        if span < 6.0:
            continue
        dz = np.diff(z)
        if np.any(dz <= 0):
            sub = df_s.iloc[idx].groupby("depth_m", as_index=True)[["observed_c", *arms]].mean()
            z = sub.index.to_numpy(np.float64)
            if len(z) < 4 or (z[-1] - z[0]) < 6.0:
                continue
            obs = sub["observed_c"].to_numpy(np.float64)
            preds = sub[arms].to_numpy(np.float64)
            dz = np.diff(z)
            span = z[-1] - z[0]
        else:
            obs = obs_arr[idx]
            preds = arm_mat[idx]
        w = np.empty(len(z), dtype=np.float64)
        w[0] = dz[0]
        w[-1] = dz[-1]
        if len(z) > 2:
            w[1:-1] = dz[:-1] + dz[1:]
        w /= 2.0 * span
        err = preds - obs[:, None]
        mse = w @ (err**2)
        bias = w @ err
        shape_mse = np.maximum(0.0, mse - bias**2)
        heat_abs_err = np.abs(bias) * span * 4.186  # MJ m^-2
        row = {}
        for j, a in enumerate(arms):
            row[("mse", a)] = mse[j]
            row[("shape_mse", a)] = shape_mse[j]
            row[("bias", a)] = bias[j]
            row[("heat_mae", a)] = heat_abs_err[j]
        out_rows.append(row)
        idx_tuples.append(key)
    if not out_rows:
        return pd.DataFrame()
    res = pd.DataFrame(out_rows, index=pd.MultiIndex.from_tuples(idx_tuples, names=group_cols))
    res.columns = pd.MultiIndex.from_tuples(res.columns)
    return res


def bootstrap_ci(values: np.ndarray, draws: int = 2000, seed: int = 20261127) -> tuple[float, float]:
    """Paired bootstrap 95% confidence interval for the mean of `values`."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(draws, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)
