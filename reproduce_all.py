"""One-command full reproduction and verification suite for HydroObs-PINO (IEEE TGRS).

Runs Experiments 00 through 05 and regenerates all data-driven figures from the
bundled standalone inputs in `data/inputs/`, then verifies exact agreement with
all headline benchmark numbers reported in the manuscript.

Usage:
    python reproduce_all.py
    python reproduce_all.py --skip-figures
    python reproduce_all.py --rebuild-schematic
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
RESULTS = ROOT / "results"

PIPELINE = [
    ("Exp 00: Hydrological Metadata & Multi-Sensor Scaling", SRC / "exp00_hydro_metadata.py"),
    ("Exp 01: Strict LOLO Adaptive Assimilation & External Checks", SRC / "exp01_adaptive_assimilation.py"),
    ("Exp 02: Multi-Lake Causal L3 MODIS Skin-to-Bulk Transfer", SRC / "exp02_modis_skin_to_bulk.py"),
    ("Exp 03: 64-Layer FV Vertical Observability & Optical Controls", SRC / "exp03_observability_optics.py"),
    ("Exp 04: Hydrological Attribution & Ice-Edge Proximity Audit", SRC / "exp04_hydrological_controls.py"),
    ("Exp 05: CRPS-Optimal Conformal UQ & 4-Tier Observability Flags", SRC / "exp05_calibrated_uq.py"),
]


def run_step(label: str, script: Path, extra_args: list[str] | None = None) -> float:
    t0 = time.perf_counter()
    print(f"\n{'=' * 78}\n>>> {label}\n    Script: {script.relative_to(ROOT)}\n{'=' * 78}")
    cmd = [sys.executable, str(script), *(extra_args or [])]
    proc = subprocess.run(cmd, cwd=str(ROOT), check=False)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise SystemExit(f"[FAILED] {label} exited with code {proc.returncode} after {elapsed:.1f}s")
    print(f"[OK] {label} completed in {elapsed:.1f}s")
    return elapsed


def verify_headline_metrics() -> None:
    """Assert exact numerical reproduction of key manuscript tables and metrics."""
    print(f"\n{'=' * 78}\n>>> Verifying Reproduced Headline Metrics Against Manuscript\n{'=' * 78}")
    checks: list[tuple[str, float, float, float]] = []

    bench = pd.read_csv(RESULTS / "benchmark_summary_all_subsets.csv")
    def _bench(subset: str, method: str, col: str = "rmse_c") -> float:
        row = bench[(bench["subset"] == subset) & (bench["method"] == method)]
        assert len(row) == 1, f"Missing row {(subset, method)} in benchmark_summary_all_subsets.csv"
        return float(row[col].iloc[0])

    checks.extend([
        ("All-regional (11 lakes, 6,960 prof) Prior_uni RMSE (C)", _bench("all_regional", "prior_uni"), 1.6372, 1e-3),
        ("All-regional HydroObs_uni RMSE (C)", _bench("all_regional", "hydroobs_uni"), 1.5413, 1e-3),
        ("All-regional HydroObs_mem RMSE (C)", _bench("all_regional", "hydroobs_mem"), 1.5256, 1e-3),
        ("Same-day active (6 lakes, 1,866 prof) HydroObs_uni RMSE (C)", _bench("same_day_active", "hydroobs_uni"), 1.3890, 1e-3),
        ("Short gaps (8 lakes, 581 prof) HydroObs_uni RMSE (C)", _bench("short_gaps", "hydroobs_uni"), 1.6587, 1e-3),
    ])

    modis_reg = pd.read_csv(RESULTS / "regional_modis_daynight_benchmark.csv")
    r_dn = modis_reg[(modis_reg["subset"] == "common_day_and_night") & (modis_reg["metric"] == "rmse_c")].iloc[0]
    checks.extend([
        ("MODIS 8-lake common D/N Raw Daytime RMSE (C)", float(r_dn["modis_day_raw"]), 2.1492, 1e-3),
        ("MODIS 8-lake common D/N DWL-Corrected Daytime RMSE (C)", float(r_dn["modis_day_dwl"]), 1.9006, 1e-3),
        ("MODIS 8-lake common D/N Bias-Corrected Nighttime RMSE (C)", float(r_dn["modis_night_corr"]), 1.6447, 1e-3),
        ("MODIS 8-lake common D/N Night-Priority Multi-Pass RMSE (C)", float(r_dn["modis_night_prio"]), 1.6576, 1e-3),
    ])

    paiku_m = pd.read_csv(RESULTS / "paiku_modis_daynight_benchmark.csv")
    p_dq = paiku_m[(paiku_m["subset"] == "common_day_qualified") & (paiku_m["metric"] == "mse")].iloc[0]
    checks.append(("Paiku Co disjoint MODIS Night-Priority RMSE (C)", float(p_dq["modis_night_prio"]), 1.8033, 1e-3))

    obs = pd.read_csv(RESULTS / "observability_depth_summary.csv")
    o1_s = obs[(obs["lag_day"] == 1) & (obs["strat_state"].str.startswith("Stratified"))].iloc[0]
    o1_m = obs[(obs["lag_day"] == 1) & (obs["strat_state"].str.startswith("Weak"))].iloc[0]
    checks.extend([
        ("64-layer FV Stratified z_obs (1 d, m)", float(o1_s["z_obs_efold_m"]), 5.722, 1e-2),
        ("64-layer FV Weak/Mixed z_obs (1 d, m)", float(o1_m["z_obs_efold_m"]), 19.038, 1e-2),
    ])

    scaling = pd.read_csv(RESULTS / "sensor_resolution_scaling_tp202.csv")
    s1k = scaling[scaling["pixel_km"] == 1.0].iloc[0]
    checks.extend([
        ("1 km sensor >=10-core-pixel area threshold (km^2)", float(s1k["area_thresh_10core_km2"]), 31.856, 1e-2),
        ("1 km sensor eligible TP lakes (out of 199)", float(s1k["tp202_eligible_10core"]), 185.0, 1e-6),
    ])

    uq = pd.read_csv(RESULTS / "uq_conformal_calibration_summary.csv")
    u90 = uq[(uq["scope"] == "All depths") & (uq["nominal_pct"] == 90)].iloc[0]
    checks.extend([
        ("Strict LOLO 90% Conformal Coverage (%)", float(u90["het_cov_pct"]), 88.8, 0.2),
        ("Strict LOLO Heteroscedastic CRPS (C)", float(u90["het_crps_c"]), 0.8877, 1e-3),
    ])

    qh = pd.read_csv(RESULTS / "qinghai_2020_adaptive_scores.csv")
    qh_sep = qh[(qh["month"] == 9) & (qh["method"] == "adaptive")].iloc[0]
    checks.append(("Zero-shot Qinghai 2020 Sep Adaptive RMSE (C)", float(qh_sep["monthly_rmse_c"]), 1.265, 2e-3))

    failures = []
    for name, got, expected, tol in checks:
        ok = abs(got - expected) <= tol
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name:<58s} got={got:.4f}  expected={expected:.4f} (±{tol})")
        if not ok:
            failures.append((name, got, expected, tol))

    if failures:
        raise SystemExit(f"\nVerification FAILED for {len(failures)} metric(s)!")
    print(f"\nAll {len(checks)}/{len(checks)} headline manuscript metrics verified cleanly!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Full offline reproduction pipeline for HydroObs-PINO.")
    parser.add_argument("--skip-figures", action="store_true", help="Skip figure regeneration.")
    parser.add_argument(
        "--rebuild-schematic",
        action="store_true",
        help="Also overwrite fig2_framework_architecture with the matplotlib schematic.",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    for label, script in PIPELINE:
        run_step(label, script)

    if not args.skip_figures:
        extra = ["--rebuild-schematic"] if args.rebuild_schematic else []
        run_step("Step 06: Generate Publication-Grade Figures", SRC / "make_figures.py", extra)

    verify_headline_metrics()
    total = time.perf_counter() - t_start
    print(f"\n=== HydroObs-PINO full reproduction finished in {total:.1f}s ===")


if __name__ == "__main__":
    main()
