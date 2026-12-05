# HydroObs-PINO

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)
[![Reproducibility](https://img.shields.io/badge/Reproducibility-100%25%20Offline-138D75.svg)](reproduce_all.py)

Self-contained code, minimal bundled datasets (`data/inputs/`), experiment tables (`results/`), and publication-grade figures (`figures/`) for:

> **HydroObs-PINO: Vertical Observability, Diurnal Skin-to-Bulk Transfer, and Adaptive Physics-Informed Assimilation of Thermal Infrared Observations for Tibetan Plateau Lake Temperature Profiles**

---

## Overview

Satellite thermal infrared (TIR) sensors measure only the sub-millimeter skin temperature of high-altitude lakes, whereas ecological, cryospheric, and energy-budget applications require full depth–time thermal profiles $T(z,t)$ with trustworthy uncertainty bounds. **HydroObs-PINO** addresses three fundamental remote-sensing challenges across the Tibetan Plateau (TP):

1. **Physical Skin-to-Bulk Transfer (Causal L3 MODIS Terra/Aqua)**: Replaces non-causal L4 DINEOF smoothing with causal L3 MODIS Collection 6.1 day/night observations (471 lake-dates across 8 TP lakes) coupled with a strict Leave-One-Lake-Out (LOLO) Zeng–Beljaars diurnal warm-layer (DWL) & nocturnal cool-skin transfer model and night-priority multi-pass fusion.
2. **Stratification-Aware Adaptive Assimilation & Vertical Observability**: Combines a dual-scale hydro-physical prior with stratification-aware Kalman vertical localization $g_t^{\text{adap}}(z)$ and mixed-layer thermal-inertia lag decay $\tau_{\text{phys}}$, backed by a 64-layer finite-volume sensitivity kernel $K(z,\Delta t)$ and controlled optical attenuation ($K_d$) sweep.
3. **Calibrated Heteroscedastic Uncertainty & Operational Quality Flags**: Delivers strict LOLO CRPS-optimal uncertainty decomposition, split-conformal prediction intervals, and a 4-tier operational observability flag taxonomy, plus 199-lake multi-sensor spatial-resolution scaling (1 km MODIS/CCI vs. 100 m Landsat TIRS vs. 30 m SDGSAT-1 TIS).

![HydroObs-PINO Architecture](figures/fig2_framework_architecture.png)

### Flagship Benchmark & Independent Verification Gallery

| Regional 11-Lake LOLO & Peer-Model Raincloud | Independent External & Disjoint Profile Checks |
|---|---|
| ![Benchmark Raincloud & Scatters](figures/fig3_assimilation_benchmark_seasons.png) | ![Qinghai & Disjoint Paiku Profiles](figures/fig8_external_qinghai_profiles.png) |

*(Complete 11-lake held-out seasonal scatter gallery available at [`figures/figS1_all11_lakes_test_scatter.png`](figures/figS1_all11_lakes_test_scatter.png).)*

---

## Quickstart: One-Command Full Reproduction

All required inputs are self-contained inside `data/inputs/` (~31 MB; zero external paths, zero network calls required).

```bash
# 1. Clone the repository
git clone https://github.com/Quan05-TP/HydroObs-PINO.git
cd HydroObs-PINO

# 2. Install Python dependencies (Python 3.10+ recommended)
pip install -r requirements.txt

# 3. Run all 6 experiments, regenerate figures, and assert every headline metric
python reproduce_all.py
```

Running `python reproduce_all.py` completes in ~1–2 minutes on a standard CPU workstation, regenerates every CSV/Parquet table in `results/` and every data-driven figure in `figures/`, and automatically checks **17 headline manuscript metrics** against published values.

Optional flags:
- `python reproduce_all.py --skip-figures` — run experiments and numerical checks only.
- `python reproduce_all.py --rebuild-schematic` — also overwrite `fig2_framework_architecture.*` with the matplotlib vector schematic (by default, the pre-rendered publication illustrations `fig2_framework_architecture.*` and `fig_workflow_observability.*` are preserved).

---

## Key Verified Results

All results below are strictly **Leave-One-Lake-Out (LOLO)** with zero target-lake field label leakage (or zero-shot / temporally disjoint external validation):

| Experiment / Benchmark | Subset / Scope | Key Result |
|---|---|---|
| **Exp 01 — Regional LOLO Assimilation** | 11 TP lakes, 6,960 profiles | `HydroObs_uni` **1.541 °C** (`HydroObs_mem` **1.526 °C**) vs. `Prior_uni` 1.637 °C & `Old Sat-On` 1.781 °C |
| **Exp 01 — Same-Day Active / Short Gaps** | 1,866 / 581 profiles | Same-day **1.389 °C** (Δ = −0.448 °C); Short cloud gaps **1.659 °C** (Δ = −0.114 °C) |
| **Exp 02 — Causal L3 MODIS Skin-to-Bulk** | 8 lakes, 291 common D/N profiles | Raw Day 2.149 °C → DWL-Corr Day **1.901 °C** → Bias-Corr Night **1.645 °C** (matching non-causal CCI L4 1.643 °C) |
| **Exp 02 — Disjoint Paiku Co MODIS** | 104 profiles (2020–2023) | Night-Priority Multi-Pass **1.803 °C** vs. Raw Day 2.541 °C (matches CCI adaptive 1.787 °C) |
| **Exp 03 — 64-Layer FV Observability** | 4 TP lakes (269,568 state-depths) | 1-day $z_{\text{obs}}$: **5.72 m** (stratified) vs. **19.04 m** (weak/mixed); optical $K_d$ shifts $z_{\text{obs}}$ by >2× |
| **Exp 00 — Multi-Sensor Lake Scaling** | 199 TP lakes ($\ge$10 pure core pixels) | 1 km MODIS/CCI threshold **31.86 km²** (185/199 lakes, 99.5% area); 100 m TIRS & 30 m SDGSAT-1 unlock **199/199** |
| **Exp 05 — Conformal UQ & 4-Tier Flags** | 11 lakes, 62,493 obs points | Strict LOLO 90% coverage **88.8%** (width 5.03 °C), CRPS **0.888 °C**; Tier-1 epilimnion RMSE **1.35 °C** |
| **Exp 01 — Zero-Shot External Qinghai** | Qinghai Lake, Jul–Sep 2020 | September adaptive RMSE **1.265 °C** (vs. background 2.262 °C) |

---

## Repository Layout

```text
├── reproduce_all.py             # One-command pipeline runner + 17-metric verification suite
├── requirements.txt             # Minimal Python package requirements
├── LICENSE                      # MIT License
├── src/
│   ├── config.py                # Portable paths, UNESCO-1981 EOS, thermocline & quadrature utilities
│   ├── exp00_hydro_metadata.py  # 11-lake hydrological metadata & 199-lake multi-sensor scaling
│   ├── exp01_adaptive_assimilation.py  # LOLO prior, adaptive Kalman gain, thermal-memory lag, Qinghai/Paiku checks
│   ├── exp02_modis_skin_to_bulk.py     # Multi-lake causal L3 MODIS DWL/cool-skin physics & night-priority fusion
│   ├── exp03_observability_optics.py   # 64-layer FV vertical sensitivity kernel, dipole null-space & Kd sweep
│   ├── exp04_hydrological_controls.py  # Cross-lake hydrological attribution, Season×Depth matrix & ice-edge audit
│   ├── exp05_calibrated_uq.py          # LOLO CRPS-optimal heteroscedastic UQ, split-conformal & 4-tier flags
│   └── make_figures.py                 # Generates publication-grade vector PDF + 300 DPI PNG figures
├── data/
│   └── inputs/                  # Minimal self-contained inputs (~31 MB) + 8 FV NetCDF files in fv_nc/
├── results/                     # All reproduced CSV/JSON/Parquet quantitative tables
└── figures/                     # Publication-grade figures (vector PDF + 300 DPI PNG)
```

---

## Data Provenance & Notes

- **Satellite Thermal Observations**: ESA Lakes_cci v2.1 daily L4 LSWT (`cci_daily.parquet`) and NASA MODIS Collection 6.1 MOD11A1/MYD11A1 causal L3 Day/Night lake-core extractions (`modis_daynight_multilake.csv`; 471 lake-dates across 8 TP lakes, summarized from raw GeoTIFF tiles excluded via `.gitignore` to keep the repository lightweight).
- **Meteorological Forcing & Ice Phenology**: ERA5-Land daily meteorological forcing (`daily_weather_*.parquet`) and Tibetan Plateau Lake Ice Phenology / LI-CCR records (`li_ccr_daily.parquet`, `paiku_LI_CCR_1474.xls`).
- **Optical & Morphometric Metadata**: TPDC Landsat Secchi-disk depth ($K_d$) and basin morphometry (`lake_hydrological_metadata.csv`, `SITES_QC.csv`, `cci_empirical_core_pixels.csv`).
- **Physics-Informed Priors & 64-Layer FV Twin/Pulse Experiments**: Bundled pre-truth prior predictions and 8 compact NetCDF finite-volume sensitivity/null-space ensembles (`data/inputs/fv_nc/`).
- **In-Situ Reference Profiles**: Aggregated daily native-depth evaluation profiles across 11 TP mooring/field lakes plus digitized external Qinghai Lake 2020 profiles (`native_references.parquet`, `regional_native_profiles.parquet`, `qinghai_figure_readings.csv`).

---

## Citation

If you use this code or benchmark in your research, please cite the accompanying manuscript:

```bibtex
@article{hydroobs_pino_tgrs2026,
  title   = {HydroObs-PINO: Vertical Observability, Diurnal Skin-to-Bulk Transfer, and Adaptive Physics-Informed Assimilation of Thermal Infrared Observations for Tibetan Plateau Lake Temperature Profiles},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  year    = {2026},
  note    = {Submitted / Preprint}
}
```
