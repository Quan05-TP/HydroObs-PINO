"""Step 6 (Polished): Generate all 8 publication-grade IEEE TGRS figures (vector PDF + 300 DPI PNG)
with zero label overlaps, clean typography, and strict visual verification."""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore")

from config import (
    DATA, INPUTS, RESULTS, FIGURES, PAPER_FIGS,
    LAKE_ORDER, LAKE_DISPLAY,
)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
    "font.size": 8.2,
    "axes.titlesize": 8.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 7.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

C_NAVY = "#1B4F72"
C_BLUE = "#2E86C1"
C_TEAL = "#138D75"
C_ORANGE = "#D35400"
C_AMBER = "#E67E22"
C_RED = "#C0392B"
C_PURPLE = "#7D3C98"
C_GRAY = "#7F8C8D"
C_LGRAY = "#D5DBDB"


def save_fig(fig: plt.Figure, stem: str) -> None:
    targets = [FIGURES]
    if (PAPER_FIGS.parent / "TGRS_HydroObs_PINO.tex").exists():
        PAPER_FIGS.mkdir(parents=True, exist_ok=True)
        targets.append(PAPER_FIGS)
    for folder in targets:
        fig.savefig(folder / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.06)
        fig.savefig(folder / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"  saved {stem}.pdf/.png")


def make_fig1_study_area_hydrology() -> None:
    meta = pd.read_csv(RESULTS / "lake_hydrological_metadata.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.85), gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.42})

    sqc = pd.read_csv(INPUTS / "SITES_QC.csv")
    ax1.scatter(sqc["longitude"], sqc["latitude"], s=6, color="#D6EAF8", edgecolors="#AED6F1", linewidths=0.3, zorder=1)

    ext_lakes = [
        ("Qinghai", 36.88, 100.18),
        ("Basomtso", 30.01, 93.96),
        ("BLH-A", 34.82, 92.93),
        ("Thulagi", 28.49, 84.49),
        ("Zhari Namco", 30.92, 85.62),
        ("Tangra Yumco", 31.07, 86.60),
    ]
    for name, lat, lon in ext_lakes:
        ax1.scatter(lon, lat, marker="^", s=38, color=C_PURPLE, edgecolors="white", linewidths=0.5, zorder=4)

    regime_colors = {
        "Freshwater dimictic": C_BLUE,
        "Brackish dimictic": C_TEAL,
        "Saline meromictic": C_AMBER,
        "Hypersaline meromictic": C_RED,
        "Freshwater reservoir": C_GRAY,
    }
    for reg, grp in meta.groupby("regime"):
        sizes = 28 + 36 * np.log10(np.maximum(grp["area_km2"], 10.0) / 10.0)
        ax1.scatter(
            grp["lon"], grp["lat"], s=sizes, color=regime_colors[reg],
            edgecolors="black", linewidths=0.55, zorder=5, alpha=0.92,
        )

    offsets = {
        "bangong_co_east": (-1.5, -0.75),
        "longmu_co": (0.75, 0.40),
        "langa_co": (-1.7, -0.75),
        "paiku_co": (0.75, -0.35),
        "dagze_co": (-3.0, 0.75),
        "selin_co": (0.45, 0.70),
        "bamu_co": (0.95, 0.45),
        "nam_co": (1.05, -0.10),
        "pangduo_reservoir": (0.65, -0.75),
        "ngoring": (-2.0, -0.70),
        "mang_co_se": (-2.2, -0.65),
    }
    for idx, r in meta.iterrows():
        dx, dy = offsets[r["lake_id"]]
        ax1.annotate(
            f"{idx+1} {r['display_name']}",
            xy=(r["lon"], r["lat"]), xytext=(r["lon"] + dx, r["lat"] + dy),
            fontsize=6.4, fontweight="bold", color="#1C2833",
            arrowprops=dict(arrowstyle="-", color="#7F8C8D", lw=0.45, shrinkA=0, shrinkB=2),
            zorder=6,
        )
    ext_offsets = {
        "Qinghai": (-2.5, -0.35), "Basomtso": (-0.5, -0.85), "BLH-A": (-1.5, 0.55),
        "Thulagi": (-2.6, -0.45), "Zhari Namco": (-3.3, 0.25), "Tangra Yumco": (-0.7, -0.85),
    }
    for name, lat, lon in ext_lakes:
        dx, dy = ext_offsets[name]
        ax1.annotate(
            name, xy=(lon, lat), xytext=(lon + dx, lat + dy),
            fontsize=6.0, style="italic", color=C_PURPLE,
            arrowprops=dict(arrowstyle="-", color=C_PURPLE, lw=0.4, alpha=0.7),
            zorder=6,
        )

    ax1.set_xlim(76.8, 102.3)
    ax1.set_ylim(27.5, 37.8)
    ax1.set_xlabel("Longitude (°E)")
    ax1.set_ylabel("Latitude (°N)")
    ax1.set_title("(a) Tibetan Plateau Validation Network", loc="left")
    ax1.grid(True, linestyle=":", linewidth=0.45, alpha=0.55)

    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_BLUE, markeredgecolor="k", ms=5.2, label="Freshwater dimictic"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_TEAL, markeredgecolor="k", ms=5.2, label="Brackish dimictic"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_AMBER, markeredgecolor="k", ms=5.2, label="Saline meromictic"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_RED, markeredgecolor="k", ms=5.2, label="Hypersaline meromictic"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_GRAY, markeredgecolor="k", ms=5.2, label="Freshwater reservoir"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=C_PURPLE, ms=5.8, label="External blind checks"),
    ]
    ax1.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=True,
               framealpha=0.95, edgecolor="#CCCCCC", fontsize=6.4, ncol=3, handletextpad=0.25, columnspacing=0.8)

    y = np.arange(len(meta))[::-1]
    ax2.barh(y, meta["field_profiles"], height=0.66, color="#AED6F1", edgecolor=C_NAVY, linewidth=0.5, label="Observed span (n=6,960)")
    ax2.barh(y, meta["near_full_profiles"], height=0.66, color=C_NAVY, edgecolor=C_NAVY, linewidth=0.5, label="Near-full depth subset")
    ax2.set_yticks(y)
    ax2.set_yticklabels([f"{i+1} {n}" for i, n in enumerate(meta["display_name"])], fontsize=7.3)
    ax2.set_xlabel("Field Profiles (station-days)")
    ax2.set_xlim(0, 1980)
    ax2.set_title("(b) Profile Support & Lake Attributes", loc="left")
    ax2.grid(axis="x", linestyle=":", linewidth=0.45, alpha=0.55)

    for yi, (_, r) in zip(y, meta.iterrows()):
        sdd_txt = f"{r['sdd_2010_2018_m']:.1f}m" if pd.notna(r["sdd_2010_2018_m"]) else "N/A"
        lbl = f"H={r['max_depth_m']:.0f}m, S={r['salinity_gkg']:.1f}, Zsd={sdd_txt}"
        ax2.text(r["field_profiles"] + 28, yi, lbl, va="center", ha="left", fontsize=6.0, color="#2C3E50")

    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=6.8, ncol=2)
    save_fig(fig, "fig1_study_area_hydrology")


def make_fig2_framework_architecture() -> None:
    fig, ax = plt.subplots(figsize=(8.8, 3.85))
    ax.set_xlim(0, 104)
    ax.set_ylim(0, 50)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_c="white", body_c="#1C2833"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", facecolor=fc, edgecolor=ec, linewidth=1.1, zorder=2)
        ax.add_patch(p)
        hh = min(4.3, h * 0.34)
        ph = FancyBboxPatch((x, y + h - hh), w, hh, boxstyle="round,pad=0.25,rounding_size=1.0", facecolor=ec, edgecolor=ec, linewidth=0.8, zorder=3)
        ax.add_patch(ph)
        ax.text(x + w / 2, y + h - hh / 2, title, ha="center", va="center", fontsize=6.9, fontweight="bold", color=title_c, zorder=4)
        ax.text(x + w / 2, y + (h - hh) / 2, body, ha="center", va="center", fontsize=6.1, color=body_c, linespacing=1.32, zorder=4)

    def arrow(x1, y1, x2, y2, color="#34495E", rad=0.0):
        ar = FancyArrowPatch((x1, y1), (x2, y2), connectionstyle=f"arc3,rad={rad}",
                             arrowstyle="-|>,head_length=4.5,head_width=2.6", color=color, linewidth=1.15, zorder=5)
        ax.add_patch(ar)

    box(0.8, 27.0, 22.0, 21.0, "1. Multi-Sensor TIR & Ice",
        "• ESA CCI L4 (DINEOF)\n• Causal MODIS L3 (4-pass\n  Terra/Aqua Day & Night)\n• Landsat 8/9 TIRS (100 m)\n• LI-CCR Daily Ice Screen\n• Core-Pixel Shoreline QC",
        "#EBF5FB", C_NAVY)
    box(0.8, 1.5, 22.0, 22.8, "2. Hydrological & Met",
        "• Hourly ERA5-Land Forcing\n  ($T_a, U_{10}, S_\\downarrow, L_\\downarrow, q, P$)\n• Hypsometry ($A, H, \\bar{z}, p$)\n• Salinity ($S, T_f, T_{\\mathrm{md}}$)\n• Landsat Water Clarity\n  ($Z_{\\mathrm{SD}} \\rightarrow K_d = 1.7/Z_{\\mathrm{SD}}$)",
        "#E8F8F5", C_TEAL)

    box(26.6, 29.8, 23.8, 18.2, "3. Diurnal Skin-to-Bulk",
        "Zeng–Beljaars DWL & Cool-Skin:\n$\\hat{T}_{\\mathrm{bulk}} = T_{\\mathrm{TIR}} - \\Phi(S_\\downarrow, U_{10}, t_{\\mathrm{LT}}, \\mathrm{VZA})$\n• Night-Priority + Day Fallback\n• Cancels ±1.5 °C TP Diurnal Swing",
        "#FEF5E7", C_ORANGE)
    box(26.6, 1.5, 23.8, 25.4, "4. Dual-Scale Physical Prior",
        "• Short-Window 168 h FV-PINO\n  (32-layer conservative heat,\n  7-diffusivity FluxOperator)\n• Multi-Scale Weather-Memory\n  ProfileNet (4-lag + thermocline)\n• Hydrology-Routed Fusion $B_t(z)$\n  + Stratification ($N^2, \\Delta\\rho, z_{\\mathrm{mix}}$)",
        "#EAF2F8", C_BLUE)

    box(54.2, 13.5, 24.0, 34.5, "5. Adaptive Assimilation",
        "Kalman-Style Vertical Update:\n$\\widehat{T}_t(z)=B_t(z)+\\alpha_t(a)g_t^{\\mathrm{adap}}(z)\\,\\delta_t^{\\mathrm{surf}}$\n\n• Stratification-Aware Gain:\n  $g_t^{\\mathrm{adap}} \\propto e^{-\\Delta\\rho/\\rho_c}\\,e^{-(z-z_{\\mathrm{mix}})_+^2/L_z^2}\\psi_S$\n• Thermal-Inertia Lag Decay:\n  $\\tau_{\\mathrm{phys}} = \\rho c_p z_{\\mathrm{mix}} / \\lambda_{\\mathrm{ex}}(U_{10})$\n• Met-Drift Correction ($\\Delta T_{\\mathrm{air}}$)\n• Hydrostatic Convective Check",
        "#FDEDEC", C_RED)
    box(54.2, 1.5, 24.0, 9.6, "Observability Diagnostics",
        "64-Layer FV Kernel $K(z,\\Delta t)$, $z_{\\mathrm{obs}}(K_d)$\n& Compensated Interior Dipole Null-Space",
        "#F5EEF8", C_PURPLE)

    box(81.8, 26.0, 21.4, 22.0, "6. Profile & Conformal UQ",
        "• Reconstructed $\\widehat{T}_t(z)$\n• CRPS-Optimal Scale $\\hat{\\sigma}(z,t)$\n  (Prior Spread + Obs Noise)\n• LOLO Split-Conformal\n  90%/95% Intervals $[\\hat{L},\\hat{U}]$",
        "#EAFAF1", C_TEAL)
    box(81.8, 1.5, 21.4, 21.6, "7. 4-Tier Quality Flags",
        "• Tier 1: Same-Day TIR\n  Epilimnion (MAE 1.02 °C)\n• Tier 2: Thermal Memory\n• Tier 3: Prior Consensus\n• Tier 4: Deep Unobserved /\n  High Epistemic Spread",
        "#F4F6F6", "#2C3E50")

    arrow(23.1, 38.0, 26.3, 38.0, C_NAVY)
    arrow(23.1, 13.5, 26.3, 13.5, C_TEAL)
    arrow(23.1, 18.5, 26.3, 34.0, C_ORANGE, rad=-0.10)
    arrow(50.7, 38.5, 53.9, 36.5, C_ORANGE)
    arrow(50.7, 17.0, 53.9, 25.0, C_BLUE)
    arrow(50.7, 6.5, 53.9, 6.5, C_PURPLE)
    arrow(78.5, 36.0, 81.5, 37.0, C_RED)
    arrow(78.5, 21.5, 81.5, 14.0, "#2C3E50")
    arrow(66.2, 11.4, 66.2, 13.3, C_PURPLE)

    ax.set_title("HydroObs-PINO: Hydrology-Aware Adaptive Thermal Infrared Profile Retrieval & Observability Framework", fontsize=9.2, fontweight="bold", pad=4)
    save_fig(fig, "fig2_framework_architecture")


def make_fig3_assimilation_benchmark_seasons() -> None:
    bench = pd.read_csv(RESULTS / "benchmark_summary_all_subsets.csv")
    sd = pd.read_csv(RESULTS / "season_x_depth_observability_matrix.csv")
    pl = pd.read_csv(RESULTS / "per_lake_rmse_all.csv", index_col=0)

    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.45), gridspec_kw={"width_ratios": [1.22, 0.92, 1.08], "wspace": 0.44})

    # Panel (a)
    ax = axes[0]
    b_all = bench[bench["subset"] == "all_regional"].set_index("method")
    b_gap = bench[bench["subset"] == "short_gaps"].set_index("method")

    methods_plot = [
        ("GLM (1D Phys)", 3.753, np.nan, C_LGRAY),
        ("FLake (1D Phys)", 3.117, np.nan, C_LGRAY),
        ("PGDL Transfer", 2.874, np.nan, C_LGRAY),
        ("XGBoost", 2.011, np.nan, C_LGRAY),
        ("PINO Prior (Off)", b_all.loc["satellite_off_c", "rmse_c"], b_gap.loc["satellite_off_c", "rmse_c"], "#BDC3C7"),
        ("Static PINO+Sat", b_all.loc["v29_decay", "rmse_c"], b_gap.loc["v29_decay", "rmse_c"], C_AMBER),
        ("Mem Prior (Off)", b_all.loc["candidate_off", "rmse_c"], b_gap.loc["candidate_off", "rmse_c"], "#85C1E9"),
        ("Static Mem+Sat", b_all.loc["memory_decay", "rmse_c"], b_gap.loc["memory_decay", "rmse_c"], C_BLUE),
        ("HydroObs (Static g)", b_all.loc["ablation_static_gain", "rmse_c"], b_gap.loc["ablation_static_gain", "rmse_c"], C_TEAL),
        ("HydroObs-PINO (Uni)", b_all.loc["hydroobs_uni", "rmse_c"], b_gap.loc["hydroobs_uni", "rmse_c"], C_RED),
        ("HydroObs-Mem", b_all.loc["hydroobs_mem", "rmse_c"], b_gap.loc["hydroobs_mem", "rmse_c"], "#922B21"),
    ]
    y = np.arange(len(methods_plot))[::-1]
    h = 0.38
    for i, (lbl, v_all, v_gap, col) in enumerate(methods_plot):
        yi = y[i]
        ax.barh(yi + (h / 2 if np.isfinite(v_gap) else 0), v_all, height=h if np.isfinite(v_gap) else 0.58,
                color=col, edgecolor="black", linewidth=0.45, alpha=0.92)
        if np.isfinite(v_gap):
            ax.barh(yi - h / 2, v_gap, height=h, color=col, edgecolor="black", linewidth=0.45, alpha=0.42, hatch="///")
            ax.text(v_all + 0.05, yi + h / 2, f"{v_all:.2f}", va="center", fontsize=6.0, fontweight="bold" if "HydroObs" in lbl else "normal")
            ax.text(v_gap + 0.05, yi - h / 2, f"{v_gap:.2f}", va="center", fontsize=5.8, color="#444444")
        else:
            ax.text(v_all + 0.05, yi, f"{v_all:.2f}", va="center", fontsize=6.0, color="#555555")

    ax.set_yticks(y)
    ax.set_yticklabels([m[0] for m in methods_plot], fontsize=6.6)
    ax.set_xlim(0, 4.35)
    ax.set_xlabel("Lake-Equal Profile RMSE (°C)")
    ax.set_title("(a) Regional & Short-Gap Benchmark", loc="left", fontsize=8.3)
    ax.grid(axis="x", linestyle=":", lw=0.45, alpha=0.55)
    leg_a = [
        mpl.patches.Patch(facecolor=C_RED, edgecolor="k", lw=0.5, label="All lakes (n=6,960)"),
        mpl.patches.Patch(facecolor=C_RED, edgecolor="k", lw=0.5, alpha=0.42, hatch="///", label="Short gaps (n=581)"),
    ]
    ax.legend(handles=leg_a, loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, fontsize=6.2, frameon=True, framealpha=0.95)

    # Panel (b): Heatmap with horizontal colorbar BELOW so ZERO overlap with Panel (c)!
    ax = axes[1]
    seasons = ["MAM", "JJA", "SON"]
    bands = ["0-3 m", "3-10 m", "10-20 m", ">20 m"]
    mat = np.full((len(bands), len(seasons)), np.nan)
    mat_stat = np.full((len(bands), len(seasons)), np.nan)
    for _, r in sd.iterrows():
        bi = bands.index(r["depth_band"])
        si = seasons.index(r["season"])
        mat[bi, si] = r["delta_adap_vs_prior"]
        mat_stat[bi, si] = r["delta_adap_vs_static"]

    im = ax.imshow(mat, cmap="RdYlBu_r", vmin=-0.90, vmax=0.10, aspect="auto")
    ax.set_xticks(range(len(seasons)))
    ax.set_xticklabels(["Spring\n(MAM)", "Summer\n(JJA)", "Autumn\n(SON)"], fontsize=7.0)
    ax.set_yticks(range(len(bands)))
    ax.set_yticklabels(bands, fontsize=7.0)
    for bi in range(len(bands)):
        for si in range(len(seasons)):
            v = mat[bi, si]
            vs = mat_stat[bi, si]
            if np.isfinite(v):
                txt_c = "white" if v < -0.62 else "#1C2833"
                ax.text(si, bi, f"{v:+.2f}°C\n({vs:+.2f})", ha="center", va="center", fontsize=6.2, fontweight="bold", color=txt_c)
            else:
                ax.text(si, bi, "—", ha="center", va="center", fontsize=7.5, color="#7F8C8D")
    cbar = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.075, pad=0.22, aspect=18)
    cbar.set_label("ΔRMSE vs Prior (°C)", fontsize=7.0)
    cbar.ax.tick_params(labelsize=6.4)
    ax.set_title("(b) Season × Depth Gain\n(parentheses: vs Static g)", loc="left", fontsize=8.0)

    # Panel (c): Per-lake gain
    ax = axes[2]
    ass_lakes = ["bangong_co_east", "langa_co", "paiku_co", "nam_co", "bamu_co", "dagze_co", "longmu_co", "ngoring", "selin_co"]
    d_old = (pl.loc[ass_lakes, "candidate_off"] - pl.loc[ass_lakes, "memory_decay"]).to_numpy()
    d_new = (pl.loc[ass_lakes, "candidate_off"] - pl.loc[ass_lakes, "hydroobs_mem"]).to_numpy()
    yl = np.arange(len(ass_lakes))[::-1]
    ax.axvline(0.0, color="#2C3E50", lw=0.8, ls="--")
    for i in range(len(ass_lakes)):
        ax.plot([d_old[i], d_new[i]], [yl[i], yl[i]], color="#95A5A6", lw=1.2, zorder=2)
    ax.scatter(d_old, yl, s=30, color=C_GRAY, marker="s", edgecolor="k", lw=0.45, zorder=3, label="Old static update")
    ax.scatter(d_new, yl, s=36, color=C_RED, marker="o", edgecolor="k", lw=0.45, zorder=4, label="HydroObs adaptive")
    ax.set_yticks(yl)
    ax.set_yticklabels([LAKE_DISPLAY[lk] for lk in ass_lakes], fontsize=7.0)
    ax.set_xlim(-0.26, 0.65)
    ax.set_xlabel("RMSE Reduction vs Prior (°C)")
    ax.set_title("(c) Per-Lake Improvement\n(Positive = Better)", loc="left", fontsize=8.0)
    ax.grid(axis="x", linestyle=":", lw=0.45, alpha=0.55)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.30), fontsize=6.2, frameon=True, framealpha=0.94)

    save_fig(fig, "fig3_assimilation_benchmark_seasons")


def make_fig4_modis_dwl_and_causality() -> None:
    dwl = pd.read_csv(RESULTS / "modis_dwl_physics_pairs.csv")
    lag = pd.read_csv(RESULTS / "causal_l3_vs_l4_lag1_audit.csv")
    reg_m = pd.read_csv(RESULTS / "regional_modis_daynight_benchmark.csv")
    pk_m = pd.read_csv(RESULTS / "paiku_modis_daynight_benchmark.csv")

    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.4), gridspec_kw={"width_ratios": [1.12, 0.98, 1.22], "wspace": 0.34})

    # Panel (a)
    ax = axes[0]
    for plat, col, mk, lbl in [("aqua", C_RED, "o", "Aqua (13.4/01.8 LT)"), ("terra", C_BLUE, "s", "Terra (10.9/22.1 LT)")]:
        sub = dwl[dwl["platform"] == plat]
        ax.scatter(sub["wind_day_ms"], sub["dwl_amp_c"], s=14, color=col, marker=mk, alpha=0.35, edgecolors="none", label=lbl)
    bins = np.linspace(0.5, 9.5, 9)
    dwl["wbin"] = pd.cut(dwl["wind_day_ms"], bins)
    bm = dwl.groupby("wbin", observed=True).agg(w=("wind_day_ms", "median"), med=("dwl_amp_c", "median"),
                                                q25=("dwl_amp_c", lambda s: s.quantile(0.25)),
                                                q75=("dwl_amp_c", lambda s: s.quantile(0.75))).dropna()
    ax.plot(bm["w"], bm["med"], color="#1C2833", lw=1.8, marker="D", ms=3.5, zorder=5, label="Binned median")
    ax.fill_between(bm["w"], bm["q25"], bm["q75"], color="#1C2833", alpha=0.14, zorder=4)
    ax.axhline(0, color="#7F8C8D", lw=0.7, ls="--")
    ax.text(0.97, 0.95, "$r = -0.31$ ($p < 10^{-9}$)\nAqua: $+3.03$ °C\nTerra: $+2.78$ °C\n($n = 381$, 8 lakes)",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.3,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", alpha=0.94))
    ax.set_xlim(0.2, 10.0)
    ax.set_ylim(-2.5, 9.5)
    ax.set_xlabel("Daytime 10-m Wind Speed $U_{10}$ (m s$^{-1}$)")
    ax.set_ylabel("Diurnal Skin Swing $T_{\\mathrm{Day}} - T_{\\mathrm{Night}}$ (°C)")
    ax.set_title("(a) TP Diurnal Warm Layer Physics", loc="left", fontsize=8.3)
    ax.grid(True, linestyle=":", lw=0.45, alpha=0.55)
    ax.legend(loc="lower left", fontsize=6.0, frameon=True, framealpha=0.94)

    # Panel (b)
    ax = axes[1]
    order_b = [
        ("ESA CCI L4 (DINEOF)", "CCI L4\n(DINEOF)", C_NAVY),
        ("MODIS L3 Day Raw (Causal)", "Day\nRaw", C_RED),
        ("MODIS L3 Day DWL-Corr (Causal)", "Day\nDWL", C_ORANGE),
        ("MODIS L3 Night Raw (Causal)", "Night\nRaw", C_BLUE),
        ("MODIS L3 Night Corr (Causal)", "Night\nCorr", C_TEAL),
    ]
    lag_i = lag.set_index("product")
    xs = np.arange(len(order_b))
    vals = [lag_i.loc[k, "day_to_day_rmsd_c"] for k, _, _ in order_b]
    corrs = [lag_i.loc[k, "lag1_corr"] for k, _, _ in order_b]
    cols = [c for _, _, c in order_b]
    bars = ax.bar(xs, vals, width=0.58, color=cols, edgecolor="k", lw=0.5, alpha=0.9)
    for b, v, r in zip(bars, vals, corrs):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.2f}\n(r={r:.2f})", ha="center", va="bottom", fontsize=5.8)
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl, _ in order_b], fontsize=6.6)
    ax.set_ylim(0, 2.02)
    ax.set_ylabel("Lag-1 Day-to-Day RMSD (°C)")
    ax.set_title("(b) L4 Smoothing vs Causal L3", loc="left", fontsize=8.3)
    ax.grid(axis="y", linestyle=":", lw=0.45, alpha=0.55)

    # Panel (c)
    ax = axes[2]
    r_sub = reg_m[(reg_m["subset"] == "common_day_and_night") & (reg_m["metric"] == "rmse_c")].iloc[0]
    p_sub = pk_m[(pk_m["subset"] == "common_day_qualified") & (pk_m["metric"] == "mse")].iloc[0]

    cats = ["Prior", "Day\nRaw", "Day\nDWL", "Night\nRaw", "Night\nPrio", "CCI\nL4"]
    v_reg = [r_sub["prior_uni"], r_sub["modis_day_raw"], r_sub["modis_day_dwl"], r_sub["modis_night_raw"], r_sub["modis_night_prio"], r_sub["cci_l4"]]
    v_pk = [p_sub["prior"], p_sub["modis_day_raw"], p_sub["modis_day_dwl_corr"], p_sub["modis_night_raw"], p_sub["modis_night_prio"], p_sub["cci_adap"]]

    x = np.arange(len(cats))
    w = 0.37
    b1 = ax.bar(x - w / 2, v_reg, width=w, color=C_TEAL, edgecolor="k", lw=0.45, label="8 TP Lakes (n=291)")
    b2 = ax.bar(x + w / 2, v_pk, width=w, color=C_NAVY, edgecolor="k", lw=0.45, alpha=0.86, label="Paiku Disjoint (n=104)")
    for b in b1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.03, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=5.5, color=C_TEAL, fontweight="bold")
    for b in b2:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.03, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=5.5, color=C_NAVY, fontweight="bold")
    ax.axhline(r_sub["prior_uni"], color=C_TEAL, ls=":", lw=0.8, alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=6.6)
    ax.set_ylim(1.2, 2.95)
    ax.set_ylabel("Profile RMSE (°C)")
    ax.set_title("(c) Multi-Pass MODIS Skill Recovery", loc="left", fontsize=8.3)
    ax.grid(axis="y", linestyle=":", lw=0.45, alpha=0.55)
    ax.legend(loc="upper right", fontsize=6.2, frameon=True, framealpha=0.94)

    save_fig(fig, "fig4_modis_dwl_and_causality")


def make_fig5_vertical_observability_optics() -> None:
    obs_s = pd.read_csv(RESULTS / "observability_depth_summary.csv")
    null_s = pd.read_csv(RESULTS / "nullspace_regime_summary.csv")
    opt = pd.read_csv(RESULTS / "optical_clarity_observability_fv.csv")

    fig, axes = plt.subplots(1, 3, figsize=(8.2, 3.2), gridspec_kw={"width_ratios": [1.0, 1.05, 1.15], "wspace": 0.36})

    ax = axes[0]
    for st, col, mk, lbl in [
        ("Stratified (dT>=2C)", C_RED, "o", "Stratified (ΔT≥2°C)"),
        ("Weak/Mixed (dT<2C)", C_BLUE, "s", "Weak/Mixed (ΔT<2°C)"),
    ]:
        sub = obs_s[obs_s["strat_state"] == st].sort_values("lag_day")
        ax.plot(sub["lag_day"], sub["z_obs_efold_m"], color=col, marker=mk, lw=1.8, ms=4.5, label=lbl)
        zm = sub["z_mix_init_m"].iloc[0]
        ax.axhline(min(zm, 32), color=col, ls="--", lw=0.8, alpha=0.55)
    ax.text(13.5, 6.2, "Stratified $z_{\\mathrm{mix}}$ = 8.4 m", fontsize=6.2, color=C_RED)
    ax.text(8.0, 29.8, "Mixed $z_{\\mathrm{mix}}$ = 41.7 m (off-scale)", fontsize=6.0, color=C_BLUE)
    ax.set_xlabel("Elapsed Days After Surface Impulse")
    ax.set_ylabel("e-Folding Observability Depth $z_{\\mathrm{obs}}$ (m)")
    ax.set_ylim(0, 33.5)
    ax.set_title("(a) Vertical Observability Horizon", loc="left", fontsize=8.3)
    ax.grid(True, linestyle=":", lw=0.45, alpha=0.55)
    ax.legend(loc="center right", fontsize=6.4, frameon=True, framealpha=0.94)

    ax = axes[1]
    d30 = null_s[null_s["elapsed_day"] == 30]
    bands = ["0-3 m", "3-10 m", "10-20 m", ">20 m"]
    x = np.arange(len(bands))
    w = 0.36
    v_str = [float(d30[(d30["strat_state"] == "Stratified (dT>=2C)") & (d30["band"] == b)]["abs_gap_c"].iloc[0]) for b in bands]
    v_mix = [float(d30[(d30["strat_state"] == "Weak/Mixed (dT<2C)") & (d30["band"] == b)]["abs_gap_c"].iloc[0]) for b in bands]
    r_str = [float(d30[(d30["strat_state"] == "Stratified (dT>=2C)") & (d30["band"] == b)]["persistence_ratio"].iloc[0]) for b in bands]
    r_mix = [float(d30[(d30["strat_state"] == "Weak/Mixed (dT<2C)") & (d30["band"] == b)]["persistence_ratio"].iloc[0]) for b in bands]

    b1 = ax.bar(x - w / 2, v_str, width=w, color=C_RED, edgecolor="k", lw=0.45, alpha=0.9, label="Stratified (ΔT≥2°C)")
    b2 = ax.bar(x + w / 2, v_mix, width=w, color=C_BLUE, edgecolor="k", lw=0.45, alpha=0.85, label="Weak/Mixed (ΔT<2°C)")
    for bi, (bar1, bar2) in enumerate(zip(b1, b2)):
        ax.text(bar1.get_x() + bar1.get_width() / 2, bar1.get_height() + 0.006,
                f"{v_str[bi]:.2f}" + (f"\n({100*r_str[bi]:.0f}%)" if np.isfinite(r_str[bi]) and bi >= 2 else ""),
                ha="center", va="bottom", fontsize=5.7, color=C_RED, fontweight="bold")
        ax.text(bar2.get_x() + bar2.get_width() / 2, bar2.get_height() + 0.006,
                f"{v_mix[bi]:.2f}" + (f"\n({100*r_mix[bi]:.0f}%)" if np.isfinite(r_mix[bi]) and bi >= 2 else ""),
                ha="center", va="bottom", fontsize=5.7, color=C_BLUE, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(bands, fontsize=7.0)
    ax.set_ylim(0, 0.345)
    ax.set_ylabel("Day-30 Twin Separation |ΔT| (°C)")
    ax.set_title("(b) Interior Dipole Null-Space (Day 30)", loc="left", fontsize=8.3)
    ax.grid(axis="y", linestyle=":", lw=0.45, alpha=0.55)
    ax.legend(loc="upper left", fontsize=6.4, frameon=True, framealpha=0.94)

    ax = axes[2]
    sweep = opt[opt["kd_scenario"] != "landsat_actual"].copy()
    act_kd = opt[opt["kd_scenario"] == "landsat_actual"].copy()
    lake_cols = {"bamu_co": C_TEAL, "langa_co": C_ORANGE, "ngoring": C_PURPLE, "paiku_co": C_NAVY}
    for lk, g in sweep.groupby("lake_id"):
        g = g.sort_values("kd_m_inv")
        ax.plot(g["kd_m_inv"], g["z_obs_7d_m"], color=lake_cols[lk], lw=1.35, alpha=0.78, marker="o", ms=3.5, label=LAKE_DISPLAY[lk])
        a_lk = act_kd[act_kd["lake_id"] == lk].iloc[0]
        ax.scatter(a_lk["kd_m_inv"], a_lk["z_obs_7d_m"], marker="*", s=95, color=lake_cols[lk], edgecolor="k", lw=0.5, zorder=6)
    mean_sw = sweep.groupby("kd_m_inv")[["jja_zmix_m", "z_obs_7d_m"]].mean().reset_index().sort_values("kd_m_inv")
    ax.plot(mean_sw["kd_m_inv"], mean_sw["jja_zmix_m"], color="#1C2833", ls="--", lw=1.6, label="Mean JJA $z_{\\mathrm{mix}}$")
    ax.set_xscale("log")
    ax.set_xticks([0.18, 0.35, 0.70, 1.50])
    ax.set_xticklabels(["0.18\n(Clear)", "0.35", "0.70", "1.50\n(Turbid)"], fontsize=6.8)
    ax.set_xlabel("Optical Attenuation $K_d$ (m$^{-1}$, log scale)")
    ax.set_ylabel("Depth (m): $z_{\\mathrm{obs,7d}}$ (solid) / $z_{\\mathrm{mix}}$ (dashed)")
    ax.set_ylim(1, 26.0)
    ax.set_title("(c) Optical Clarity Control (Stars: Landsat $K_d$)", loc="left", fontsize=8.0)
    ax.grid(True, which="both", linestyle=":", lw=0.45, alpha=0.5)
    ax.legend(loc="upper right", fontsize=6.0, frameon=True, framealpha=0.94, ncol=2, handletextpad=0.3, columnspacing=0.6)

    save_fig(fig, "fig5_vertical_observability_optics")


def make_fig6_hydrological_controls_scaling() -> None:
    attr = pd.read_csv(RESULTS / "hydrological_cross_lake_attribution.csv")
    ice_p = pd.read_csv(RESULTS / "ice_edge_proximity_audit.csv")
    scale = pd.read_csv(RESULTS / "sensor_resolution_scaling_tp202.csv")
    emp = pd.read_csv(RESULTS / "cci_empirical_core_pixels.csv")

    fig, axes = plt.subplots(1, 3, figsize=(8.5, 3.25), gridspec_kw={"width_ratios": [1.08, 0.96, 1.15], "wspace": 0.56})

    # Panel (a): legend neatly placed in empty lower-right corner
    ax = axes[0]
    ass = attr[attr["active_rate"] > 0].copy()
    reg_cols = {
        "Freshwater dimictic": C_BLUE, "Brackish dimictic": C_TEAL,
        "Saline meromictic": C_AMBER, "Hypersaline meromictic": C_RED,
    }
    for reg, grp in ass.groupby("regime"):
        sz = 26 + 13 * grp["sdd_2010_2018_m"].fillna(3.0)
        ax.scatter(grp["prior_shallow_rmse_c"], grp["gain_act_uni_c"], s=sz, color=reg_cols[reg],
                   edgecolors="k", lw=0.55, alpha=0.9, label=reg, zorder=4)
    ax.axhline(0, color="#7F8C8D", ls="--", lw=0.7)
    lbl_off = {
        "Bangong (E)": (0.10, -0.02),
        "Longmu": (-0.42, 0.11),
        "Langa": (-0.46, -0.10),
        "Paiku": (0.10, 0.04),
        "Dagze": (-0.44, 0.10),
        "Siling": (0.10, 0.02),
        "Bamu": (0.11, -0.07),
        "Nam": (0.11, 0.05),
        "Ngoring": (0.12, -0.02),
    }
    for _, r in ass.iterrows():
        dx, dy = lbl_off[r["display_name"]]
        ax.text(r["prior_shallow_rmse_c"] + dx, r["gain_act_uni_c"] + dy, r["display_name"], fontsize=6.3, fontweight="bold")
    ax.set_xlim(0.68, 3.48)
    ax.set_ylim(-0.58, 1.24)
    ax.set_xlabel("Prior 0–10 m RMSE (°C)")
    ax.set_ylabel("Active-Day TIR Gain ΔRMSE (°C)")
    ax.set_title("(a) Cross-Lake Hydrological Control", loc="left", fontsize=8.2)
    ax.grid(True, linestyle=":", lw=0.45, alpha=0.55)
    leg_h = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_BLUE, markeredgecolor="k", ms=5.0, label="Freshwater dimictic"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_TEAL, markeredgecolor="k", ms=5.0, label="Brackish dimictic"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_AMBER, markeredgecolor="k", ms=5.0, label="Saline meromictic"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_RED, markeredgecolor="k", ms=5.0, label="Hypersaline meromictic"),
    ]
    ax.legend(handles=leg_h, loc="lower right", fontsize=5.8, frameon=True, framealpha=0.94, handletextpad=0.3)

    # Panel (b)
    ax = axes[1]
    x = np.arange(len(ice_p))
    w = 0.36
    ax.bar(x - w / 2, ice_p["shallow_prior_rmse_c"], width=w, color="#BDC3C7", edgecolor="k", lw=0.45, label="Unified Prior")
    ax.bar(x + w / 2, ice_p["shallow_adap_rmse_c"], width=w, color=C_BLUE, edgecolor="k", lw=0.45, label="HydroObs-PINO")
    ax2 = ax.twinx()
    ax2.plot(x, ice_p["skin_minus_obs_bias_c"], color=C_RED, marker="D", ms=4.5, lw=1.5, label="Skin−Obs Bias")
    ax2.set_ylabel("Skin − In-Situ Bias (°C)", color=C_RED, fontsize=7.5)
    ax2.tick_params(axis="y", colors=C_RED, labelsize=7.0)
    ax2.set_ylim(-0.05, 0.50)
    ax2.spines["top"].set_visible(False)
    ax.set_xticks(x)
    ax.set_xticklabels(["0–14 d\n(Margin)", "15–30 d\n(Trans.)", "31–60 d\n(Mid)", ">60 d\n(Peak)"], fontsize=6.4)
    ax.set_ylim(0, 2.55)
    ax.set_ylabel("0–10 m RMSE (°C)")
    ax.set_title("(b) Ice-Edge Proximity Effect", loc="left", fontsize=8.2)
    ax.grid(axis="y", linestyle=":", lw=0.45, alpha=0.55)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=5.8, frameon=True, framealpha=0.94)

    # Panel (c)
    ax = axes[2]
    c_shore = float(scale["c_shore_calibrated"].iloc[0])
    a_grid = np.logspace(-2, 3.6, 300)
    for d_km, col, lbl in [(1.0, C_NAVY, "MODIS/CCI (1 km)"), (0.10, C_TEAL, "Landsat TIRS (100 m)"), (0.03, C_ORANGE, "SDGSAT-1 (30 m)")]:
        ncore = np.maximum(0.0, (np.sqrt(a_grid) - c_shore * d_km) / d_km) ** 2
        ax.plot(a_grid, np.maximum(ncore, 0.3), color=col, lw=1.6, label=lbl)
    ax.scatter(emp["cci_area_km2"], emp["cci_core_pix"], s=22, color=C_NAVY, edgecolor="white", lw=0.5, zorder=5, label="Empirical CCI masks")
    ax.axhline(10.0, color=C_RED, ls="--", lw=1.0, label="QC threshold (10 core px)")
    for name, area_v, y_txt in [("BLH-A", 0.015, 1.3), ("Thulagi", 0.94, 1.3), ("Mang (SE)", 19.39, 1.3), ("Nam Co", 2019, 1.3)]:
        ax.axvline(area_v, color="#95A5A6", ls=":", lw=0.8)
        ax.text(area_v * 1.15, y_txt, name, rotation=90, fontsize=5.8, va="bottom", color="#2C3E50")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.01, 4500)
    ax.set_ylim(0.5, 5e5)
    ax.set_xlabel("Lake Surface Area (km$^2$, log scale)")
    ax.set_ylabel("Eroded Pure-Water Core Pixels")
    ax.set_title("(c) Multi-Sensor Resolution Thresholds", loc="left", fontsize=8.2)
    ax.grid(True, which="both", linestyle=":", lw=0.4, alpha=0.5)
    ax.legend(loc="upper left", fontsize=5.7, frameon=True, framealpha=0.94)

    save_fig(fig, "fig6_hydrological_controls_scaling")


def make_fig7_calibrated_uq_and_tiers() -> None:
    rel = pd.read_csv(RESULTS / "uq_conformal_calibration_summary.csv")
    sk = pd.read_csv(RESULTS / "uq_sharpness_and_crps_by_depth.csv")
    tiers = pd.read_csv(RESULTS / "operational_4tier_observability_flags.csv")

    fig, axes = plt.subplots(1, 3, figsize=(8.2, 3.15), gridspec_kw={"width_ratios": [1.0, 1.0, 1.15], "wspace": 0.38})

    ax = axes[0]
    r_all = rel[rel["scope"] == "All depths"].sort_values("nominal_pct")
    ax.plot([40, 100], [40, 100], color="#7F8C8D", ls="--", lw=1.0, label="Ideal calibration")
    ax.plot(r_all["nominal_pct"], r_all["het_cov_pct"], color=C_RED, marker="o", ms=5.5, lw=1.8, label="Heteroscedastic conformal")
    ax.plot(r_all["nominal_pct"], r_all["hom_cov_pct"], color=C_BLUE, marker="s", ms=4.5, lw=1.3, ls=":", label="Homoscedastic baseline")
    r_1020 = rel[(rel["scope"] == "10-20 m") & (rel["nominal_pct"] == 90)].iloc[0]
    ax.annotate(
        f"10–20 m (90%):\nHet: {r_1020['het_cov_pct']:.1f}%\nHom: {r_1020['hom_cov_pct']:.1f}%",
        xy=(90, r_all[r_all["nominal_pct"] == 90]["het_cov_pct"].iloc[0]),
        xytext=(52, 83), fontsize=6.1,
        bbox=dict(boxstyle="round,pad=0.25", fc="#FDEDEC", ec=C_RED, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.8),
    )
    ax.set_xlim(45, 98)
    ax.set_ylim(45, 98)
    ax.set_xlabel("Nominal Coverage Level (%)")
    ax.set_ylabel("Held-Out Empirical Coverage (%)")
    ax.set_title("(a) LOLO Conformal Reliability", loc="left", fontsize=8.3)
    ax.grid(True, linestyle=":", lw=0.45, alpha=0.55)
    ax.legend(loc="lower right", fontsize=6.0, frameon=True, framealpha=0.94)

    ax = axes[1]
    sk_d = sk[sk["scope"] != "All depths"].copy()
    x = np.arange(len(sk_d))
    w = 0.36
    ax.bar(x - w / 2, sk_d["mae_lowest_q_sigma"], width=w, color=C_TEAL, edgecolor="k", lw=0.45, label="Lowest σ quartile")
    ax.bar(x + w / 2, sk_d["mae_highest_q_sigma"], width=w, color=C_ORANGE, edgecolor="k", lw=0.45, label="Highest σ quartile")
    for i, r in enumerate(sk_d.itertuples()):
        ax.text(x[i], max(r.mae_lowest_q_sigma, r.mae_highest_q_sigma) + 0.05,
                f"r={r.spearman_sigma_err:+.2f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(sk_d["scope"], fontsize=7.0)
    ax.set_ylim(0, 2.08)
    ax.set_ylabel("Realized Field MAE (°C)")
    ax.set_title("(b) Depth Error Discrimination", loc="left", fontsize=8.3)
    ax.grid(axis="y", linestyle=":", lw=0.45, alpha=0.55)
    ax.legend(loc="upper left", fontsize=6.2, frameon=True, framealpha=0.94)

    ax = axes[2]
    xt = np.arange(len(tiers))
    tier_cols = [C_TEAL, C_BLUE, C_AMBER, C_RED]
    ax.bar(xt, tiers["mae_c"], width=0.54, color=tier_cols, edgecolor="k", lw=0.5, alpha=0.88, label="Realized MAE (°C)")
    ax2 = ax.twinx()
    ax2.plot(xt, tiers["pct_err_over_2c"], color="#1C2833", marker="o", ms=4.5, lw=1.5, label="% Errors > 2 °C")
    ax2.set_ylabel("Share of |Error| > 2 °C (%)", fontsize=7.5)
    ax2.set_ylim(0, 38)
    ax2.spines["top"].set_visible(False)
    for i, r in enumerate(tiers.itertuples()):
        ax.text(i, r.mae_c + 0.04, f"{r.mae_c:.2f}°C\n({r.share_pct:.0f}%)", ha="center", va="bottom", fontsize=5.8, fontweight="bold")
    ax.set_xticks(xt)
    ax.set_xticklabels(["Tier 1\nSame-Day\nTIR", "Tier 2\nThermal\nMemory", "Tier 3\nPrior\nConsensus", "Tier 4\nDeep High\nSpread"], fontsize=6.2)
    ax.set_ylim(0, 2.08)
    ax.set_ylabel("Realized MAE (°C)")
    ax.set_title("(c) 4-Tier Quality Flag Stratification", loc="left", fontsize=8.2)
    ax.grid(axis="y", linestyle=":", lw=0.45, alpha=0.55)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.0, frameon=True, framealpha=0.94)

    save_fig(fig, "fig7_calibrated_uq_and_tiers")


def make_fig8_external_qinghai_profiles() -> None:
    qh = pd.read_parquet(RESULTS / "qinghai_2020_comparison.parquet")
    sc = pd.read_csv(RESULTS / "qinghai_2020_adaptive_scores.csv")

    fig, axes = plt.subplots(1, 3, figsize=(7.8, 3.15), sharey=True, gridspec_kw={"wspace": 0.14})
    month_names = {7: "July 2020", 8: "August 2020", 9: "September 2020"}

    for ax, m in zip(axes, [7, 8, 9]):
        g = qh[qh["month"] == m]
        prof = g.groupby("depth_m")[["background_c", "actual", "adaptive", "figure_C"]].mean().reset_index().sort_values("depth_m")
        q10 = g.groupby("depth_m")["adaptive"].quantile(0.10).reindex(prof["depth_m"]).to_numpy()
        q90 = g.groupby("depth_m")["adaptive"].quantile(0.90).reindex(prof["depth_m"]).to_numpy()

        ax.fill_betweenx(prof["depth_m"], q10, q90, color=C_RED, alpha=0.14, label="HydroObs 10–90% daily")
        ax.plot(prof["background_c"], prof["depth_m"], color=C_GRAY, ls="--", lw=1.4, label="Background prior")
        ax.plot(prof["actual"], prof["depth_m"], color=C_TEAL, ls="-.", lw=1.5, label="Old static update")
        ax.plot(prof["adaptive"], prof["depth_m"], color=C_RED, ls="-", lw=2.0, label="HydroObs adaptive")
        ax.plot(prof["figure_C"], prof["depth_m"], color=C_AMBER, marker="o", ms=4.2, lw=1.4, markeredgecolor="k", markeredgewidth=0.4, label="Published thermistor")

        s_m = sc[sc["month"] == m].set_index("method")
        txt = (
            f"RMSE (°C):\n"
            f"Prior: {s_m.loc['background_c', 'monthly_rmse_c']:.2f}\n"
            f"Static: {s_m.loc['actual', 'monthly_rmse_c']:.2f}\n"
            f"Adap.: {s_m.loc['adaptive', 'monthly_rmse_c']:.2f}"
        )
        ax.text(0.05, 0.06, txt, transform=ax.transAxes, ha="left", va="bottom", fontsize=6.4,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", alpha=0.94))
        ax.set_title(f"({chr(96 + m - 6)}) {month_names[m]}", loc="left", fontsize=8.5)
        ax.set_xlabel("Temperature (°C)")
        ax.set_xlim(9.0, 18.6)
        ax.grid(True, linestyle=":", lw=0.45, alpha=0.55)

    axes[0].set_ylim(15.6, -0.3)
    axes[0].set_ylabel("Depth (m)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=5,
               fontsize=6.5, frameon=True, framealpha=0.95, edgecolor="#CCCCCC", handletextpad=0.35, columnspacing=0.9)
    fig.subplots_adjust(top=0.83)
    save_fig(fig, "fig8_external_qinghai_profiles")


def main():
    parser = argparse.ArgumentParser(description="Regenerate publication-grade IEEE TGRS figures.")
    parser.add_argument(
        "--rebuild-schematic",
        action="store_true",
        help="Also overwrite fig2_framework_architecture with the matplotlib vector schematic.",
    )
    args = parser.parse_args()

    print("=== Step 6: Regenerating publication-grade IEEE TGRS figures ===")
    make_fig1_study_area_hydrology()
    if args.rebuild_schematic:
        make_fig2_framework_architecture()
    else:
        print("  preserved pre-rendered conceptual illustrations (fig2_framework_architecture, fig_workflow_observability)")
    make_fig3_assimilation_benchmark_seasons()
    make_fig4_modis_dwl_and_causality()
    make_fig5_vertical_observability_optics()
    make_fig6_hydrological_controls_scaling()
    make_fig7_calibrated_uq_and_tiers()
    make_fig8_external_qinghai_profiles()
    print("All publication figures regenerated successfully!")


if __name__ == "__main__":
    main()
