"""Step 6: Generate publication-grade IEEE TGRS figures (vector PDF + 300 DPI PNG)
with unified Nature/TGRS typography, refined colorblind-safe palette, raincloud
benchmark distributions, seasonal test-point scatters, and ribbon vertical profiles.
"""
from __future__ import annotations

import argparse
import warnings
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore")

from config import (
    DATA, INPUTS, RESULTS, FIGURES, PAPER_FIGS,
    LAKE_ORDER, LAKE_DISPLAY, quadrature_profiles, bootstrap_ci,
)

# ---------------------------------------------------------------------------
# Unified IEEE TGRS Typography & Refined Color Palette
# ---------------------------------------------------------------------------
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
    "font.size": 8.0,
    "axes.titlesize": 8.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.8,
    "axes.edgecolor": "#3A444C",
    "axes.labelcolor": "#1E272E",
    "text.color": "#1E272E",
    "xtick.color": "#2C3A47",
    "ytick.color": "#2C3A47",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

# Refined TGRS / Nature Journal Palette (colorblind-safe & print-harmonious)
C_NAVY = "#1F4E78"       # Primary deep ocean navy (RMSE bars, reconstructed profiles)
C_TEAL = "#16836B"       # Hero emerald teal (HydroObs-PINO highlight, MAE bars)
C_MINT = "#D9F0EA"       # Soft mint callout pill background
C_STEEL = "#4A7BB7"      # Cool cobalt blue (winter, mixed overturn, Terra/Night)
C_SAGE = "#4D9A57"       # Natural sage green (spring)
C_GOLD = "#E8B030"       # Highlight gold diamond marker
C_OCHRE = "#E6A23C"      # Warm ochre/amber (autumn, moderate salinity)
C_TERRA = "#D95F2B"      # Terracotta orange (summer, stratified, Aqua/DWL)
C_BRICK = "#B45A46"      # Muted brick rust (uncalibrated physical models, Tier 4)
C_PLUM = "#7A5195"       # Muted plum (external blind checks)
C_SLATE = "#607080"      # Neutral slate blue-gray (ML/prior baselines)
C_LGRAY = "#CFD8E0"      # Subtle grid/background accent
C_INK = "#1E272E"        # Deep charcoal ink

SEASON_STYLE = [
    ("DJF", "Winter", "#3B6EA5"),
    ("MAM", "Spring", "#4D9A57"),
    ("SON", "Autumn", "#E6A23C"),
    ("JJA", "Summer", "#D95F2B"),
]

# Custom refined diverging colormap: Emerald-Teal -> Off-White -> Terracotta
TGRS_DIV_CMAP = LinearSegmentedColormap.from_list(
    "tgrs_div",
    ["#126B58", "#2B947D", "#7CC8B7", "#F7F9FA", "#E8A286", "#C85A3A"],
)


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


def panel_tag(ax: plt.Axes, letter: str, x: float = -0.11, y: float = 1.07) -> None:
    """Place crisp bold lowercase journal panel tag cleanly at upper-left."""
    ax.text(
        x, y, letter, transform=ax.transAxes,
        fontsize=10.5, fontweight="bold", color=C_INK,
        va="bottom", ha="left",
    )


def draw_raincloud_panel(
    ax: plt.Axes,
    methods_data: list[dict],
    xlim: tuple[float, float],
    xlabel: str,
    title: str,
    callout_text: str | None = None,
    right_col_x: float | None = None,
    seed: int = 20261206,
) -> None:
    """Render Nature/TGRS-style horizontal raincloud comparison plot:
    upper KDE half-violin + horizontal IQR boxplot + jittered per-lake dots +
    lake-equal mean diamond + right-aligned numeric summary column.
    """
    rng = np.random.default_rng(seed)
    n_rows = len(methods_data)
    y_positions = np.arange(n_rows)[::-1]
    x_min, x_max = xlim
    if right_col_x is None:
        right_col_x = x_max + 0.04 * (x_max - x_min)

    for idx, item in enumerate(methods_data):
        y0 = float(y_positions[idx])
        vals = np.asarray(item["values"], dtype=float)
        vals = vals[np.isfinite(vals)]
        col = item["color"]
        is_hero = item.get("hero", False)
        mean_val = float(item.get("mean", np.mean(vals)))

        # 1. Smooth upper half-violin KDE
        if len(vals) >= 3 and np.std(vals) > 1e-4:
            kde = gaussian_kde(vals, bw_method=0.45)
            pad = max(0.35 * np.std(vals), 0.18)
            lo_g = max(x_min + 0.05, vals.min() - pad)
            hi_g = min(x_max - 0.02, vals.max() + pad)
            xs = np.linspace(lo_g, hi_g, 160)
            dens = kde(xs)
            if dens.max() > 0:
                dens = dens / dens.max() * 0.44
                ax.fill_between(
                    xs, y0 + 0.02, y0 + 0.02 + dens,
                    color=col, alpha=0.22 if not is_hero else 0.30,
                    linewidth=0, zorder=2,
                )
                ax.plot(
                    xs, y0 + 0.02 + dens,
                    color=col, lw=1.05 if is_hero else 0.85,
                    alpha=0.95 if is_hero else 0.78, zorder=3,
                )

        # 2. Horizontal boxplot (IQR + median + whiskers) centered near y0 - 0.04
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        w_lo = float(vals.min())
        w_hi = float(vals.max())
        yb = y0 - 0.05
        bh = 0.20
        ax.plot([w_lo, q25], [yb, yb], color=col, lw=0.85, alpha=0.80, zorder=3)
        ax.plot([q75, w_hi], [yb, yb], color=col, lw=0.85, alpha=0.80, zorder=3)
        rect = mpl.patches.Rectangle(
            (q25, yb - bh / 2), max(q75 - q25, 0.02), bh,
            facecolor="white", edgecolor=col, lw=1.0 if is_hero else 0.85, zorder=4,
        )
        ax.add_patch(rect)
        ax.plot([med, med], [yb - bh / 2, yb + bh / 2], color=C_INK, lw=1.25, zorder=5)

        # 3. Jittered individual per-lake scatter points just below the box
        jitter = rng.uniform(-0.18, -0.05, size=len(vals))
        ax.scatter(
            vals, y0 + jitter,
            s=11 if is_hero else 8.5,
            color=col, alpha=0.58 if is_hero else 0.42,
            edgecolors="none", zorder=4,
        )

        # 4. Lake-equal mean diamond marker
        ax.scatter(
            [mean_val], [yb],
            marker="D", s=34 if is_hero else 26,
            facecolor=C_GOLD if is_hero else "#243447",
            edgecolor=C_INK, linewidths=0.75, zorder=6,
        )

        # 5. Right-aligned mean column
        ax.text(
            right_col_x, y0 - 0.02, f"{mean_val:.2f}",
            ha="right", va="center",
            fontsize=7.6 if is_hero else 7.2,
            fontweight="bold" if is_hero else "normal",
            color=C_TEAL if is_hero else "#2C3A47",
            clip_on=False,
        )

    # Optional hero callout pill aligned with top row
    if callout_text:
        ax.text(
            x_min + 0.96 * (x_max - x_min), y_positions[0] + 0.14,
            f"♦  {callout_text}",
            ha="right", va="center", fontsize=6.5, fontweight="bold", color=C_TEAL,
            bbox=dict(
                boxstyle="round,pad=0.28,rounding_size=0.35",
                facecolor=C_MINT, edgecolor="#88CBB9", linewidth=0.75, alpha=0.95,
            ),
            zorder=7,
        )

    ax.set_yticks(y_positions)
    ax.set_yticklabels([m["label"] for m in methods_data], fontsize=7.3)
    # Highlight hero y-tick label in bold emerald teal
    for tick_lbl, item in zip(ax.get_yticklabels(), methods_data):
        if item.get("hero", False):
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(C_TEAL)

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(-0.62, n_rows - 0.35)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", pad=8)
    ax.grid(axis="x", linestyle=":", linewidth=0.55, color="#BFC9D2", alpha=0.8)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Figure 1: Study Area & Hydrological Support (Harmonized TGRS Style)
# ---------------------------------------------------------------------------
def make_fig1_study_area_hydrology() -> None:
    meta = pd.read_csv(RESULTS / "lake_hydrological_metadata.csv")
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(8.4, 3.95),
        gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.44},
    )

    sqc = pd.read_csv(INPUTS / "SITES_QC.csv")
    ax1.scatter(
        sqc["longitude"], sqc["latitude"],
        s=7, color="#DCE9F5", edgecolors="#B4CFE6", linewidths=0.3, zorder=1,
    )

    ext_lakes = [
        ("Qinghai", 36.88, 100.18),
        ("Basomtso", 30.01, 93.96),
        ("BLH-A", 34.82, 92.93),
        ("Thulagi", 28.49, 84.49),
        ("Zhari Namco", 30.92, 85.62),
        ("Tangra Yumco", 31.07, 86.60),
    ]
    for _, lat, lon in ext_lakes:
        ax1.scatter(lon, lat, marker="^", s=40, color=C_PLUM, edgecolors="white", linewidths=0.55, zorder=4)

    regime_colors = {
        "Freshwater dimictic": C_STEEL,
        "Brackish dimictic": C_TEAL,
        "Saline meromictic": C_OCHRE,
        "Hypersaline meromictic": C_TERRA,
        "Freshwater reservoir": C_SLATE,
    }
    for reg, grp in meta.groupby("regime"):
        sizes = 30 + 36 * np.log10(np.maximum(grp["area_km2"], 10.0) / 10.0)
        ax1.scatter(
            grp["lon"], grp["lat"], s=sizes, color=regime_colors[reg],
            edgecolors=C_INK, linewidths=0.55, zorder=5, alpha=0.92,
        )

    offsets = {
        "bangong_co_east": (-1.5, -0.78),
        "longmu_co": (0.78, 0.42),
        "langa_co": (-1.75, -0.78),
        "paiku_co": (0.78, -0.36),
        "dagze_co": (-3.05, 0.78),
        "selin_co": (0.48, 0.72),
        "bamu_co": (0.98, 0.46),
        "nam_co": (1.08, -0.10),
        "pangduo_reservoir": (0.68, -0.78),
        "ngoring": (-2.05, -0.72),
        "mang_co_se": (-2.25, -0.68),
    }
    for idx, r in meta.iterrows():
        dx, dy = offsets[r["lake_id"]]
        ax1.annotate(
            f"{idx+1} {r['display_name']}",
            xy=(r["lon"], r["lat"]), xytext=(r["lon"] + dx, r["lat"] + dy),
            fontsize=6.3, fontweight="bold", color=C_INK,
            arrowprops=dict(arrowstyle="-", color="#7F8C8D", lw=0.45, shrinkA=0, shrinkB=2),
            zorder=6,
        )
    ext_offsets = {
        "Qinghai": (-2.55, -0.35), "Basomtso": (-0.5, -0.88), "BLH-A": (-1.55, 0.56),
        "Thulagi": (-2.65, -0.45), "Zhari Namco": (-3.35, 0.26), "Tangra Yumco": (-0.7, -0.88),
    }
    for name, lat, lon in ext_lakes:
        dx, dy = ext_offsets[name]
        ax1.annotate(
            name, xy=(lon, lat), xytext=(lon + dx, lat + dy),
            fontsize=5.9, style="italic", color=C_PLUM,
            arrowprops=dict(arrowstyle="-", color=C_PLUM, lw=0.4, alpha=0.72),
            zorder=6,
        )

    ax1.set_xlim(76.8, 102.3)
    ax1.set_ylim(27.5, 37.8)
    ax1.set_xlabel("Longitude (°E)")
    ax1.set_ylabel("Latitude (°N)")
    ax1.set_title("Tibetan Plateau Validation Network", loc="left", pad=8)
    panel_tag(ax1, "a", x=-0.12, y=1.03)
    ax1.grid(True, linestyle=":", linewidth=0.5, color="#BFC9D2", alpha=0.75)

    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_STEEL, markeredgecolor=C_INK, ms=5.2, label="Freshwater dimictic"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_TEAL, markeredgecolor=C_INK, ms=5.2, label="Brackish dimictic"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_OCHRE, markeredgecolor=C_INK, ms=5.2, label="Saline meromictic"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_TERRA, markeredgecolor=C_INK, ms=5.2, label="Hypersaline meromictic"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_SLATE, markeredgecolor=C_INK, ms=5.2, label="Freshwater reservoir"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=C_PLUM, ms=5.8, label="External blind checks"),
    ]
    ax1.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.16),
        frameon=True, framealpha=0.96, edgecolor="#D0D7DE",
        fontsize=6.3, ncol=3, handletextpad=0.25, columnspacing=0.8,
    )

    y = np.arange(len(meta))[::-1]
    ax2.barh(y, meta["field_profiles"], height=0.64, color="#C9DCEB", edgecolor=C_NAVY, linewidth=0.55, label="Observed span (n=6,960)")
    ax2.barh(y, meta["near_full_profiles"], height=0.64, color=C_NAVY, edgecolor=C_NAVY, linewidth=0.55, label="Near-full depth subset")
    ax2.set_yticks(y)
    ax2.set_yticklabels([f"{i+1} {n}" for i, n in enumerate(meta["display_name"])], fontsize=7.2)
    ax2.set_xlabel("Field Profiles (station-days)")
    ax2.set_xlim(0, 2020)
    ax2.set_title("Profile Support & Lake Attributes", loc="left", pad=8)
    panel_tag(ax2, "b", x=-0.18, y=1.03)
    ax2.grid(axis="x", linestyle=":", linewidth=0.5, color="#BFC9D2", alpha=0.75)
    ax2.set_axisbelow(True)

    for yi, (_, r) in zip(y, meta.iterrows()):
        sdd_txt = f"{r['sdd_2010_2018_m']:.1f}m" if pd.notna(r["sdd_2010_2018_m"]) else "N/A"
        lbl = f"H={r['max_depth_m']:.0f}m, S={r['salinity_gkg']:.1f}, Zsd={sdd_txt}"
        ax2.text(r["field_profiles"] + 28, yi, lbl, va="center", ha="left", fontsize=5.9, color="#2C3A47")

    ax2.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.16),
        frameon=True, framealpha=0.96, edgecolor="#D0D7DE", fontsize=6.6, ncol=2,
    )
    save_fig(fig, "fig1_study_area_hydrology")


def make_fig2_framework_architecture() -> None:
    """Optional vector schematic fallback (only run if --rebuild-schematic is passed)."""
    fig, ax = plt.subplots(figsize=(8.8, 3.85))
    ax.set_xlim(0, 104)
    ax.set_ylim(0, 50)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_c="white", body_c=C_INK):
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
        "#EBF3FA", C_NAVY)
    box(0.8, 1.5, 22.0, 22.8, "2. Hydrological & Met",
        "• Hourly ERA5-Land Forcing\n  ($T_a, U_{10}, S_\\downarrow, L_\\downarrow, q, P$)\n• Hypsometry ($A, H, \\bar{z}, p$)\n• Salinity ($S, T_f, T_{\\mathrm{md}}$)\n• Landsat Water Clarity\n  ($Z_{\\mathrm{SD}} \\rightarrow K_d = 1.7/Z_{\\mathrm{SD}}$)",
        "#E7F5F1", C_TEAL)
    box(26.6, 29.8, 23.8, 18.2, "3. Diurnal Skin-to-Bulk",
        "Zeng–Beljaars DWL & Cool-Skin:\n$\\hat{T}_{\\mathrm{bulk}} = T_{\\mathrm{TIR}} - \\Phi(S_\\downarrow, U_{10}, t_{\\mathrm{LT}}, \\mathrm{VZA})$\n• Night-Priority + Day Fallback\n• Cancels ±1.5 °C TP Diurnal Swing",
        "#FDF3E7", C_TERRA)
    box(26.6, 1.5, 23.8, 25.4, "4. Dual-Scale Physical Prior",
        "• Short-Window 168 h FV-PINO\n  (32-layer conservative heat,\n  7-diffusivity FluxOperator)\n• Multi-Scale Weather-Memory\n  ProfileNet (4-lag + thermocline)\n• Hydrology-Routed Fusion $B_t(z)$\n  + Stratification ($N^2, \\Delta\\rho, z_{\\mathrm{mix}}$)",
        "#EDF3F9", C_STEEL)
    box(54.2, 13.5, 24.0, 34.5, "5. Adaptive Assimilation",
        "Kalman-Style Vertical Update:\n$\\widehat{T}_t(z)=B_t(z)+\\alpha_t(a)g_t^{\\mathrm{adap}}(z)\\,\\delta_t^{\\mathrm{surf}}$\n\n• Stratification-Aware Gain:\n  $g_t^{\\mathrm{adap}} \\propto e^{-\\Delta\\rho/\\rho_c}\\,e^{-(z-z_{\\mathrm{mix}})_+^2/L_z^2}\\psi_S$\n• Thermal-Inertia Lag Decay:\n  $\\tau_{\\mathrm{phys}} = \\rho c_p z_{\\mathrm{mix}} / \\lambda_{\\mathrm{ex}}(U_{10})$\n• Met-Drift Correction ($\\Delta T_{\\mathrm{air}}$)\n• Hydrostatic Convective Check",
        "#FBEFEB", C_BRICK)
    box(54.2, 1.5, 24.0, 9.6, "Observability Diagnostics",
        "64-Layer FV Kernel $K(z,\\Delta t)$, $z_{\\mathrm{obs}}(K_d)$\n& Compensated Interior Dipole Null-Space",
        "#F3EEF7", C_PLUM)
    box(81.8, 26.0, 21.4, 22.0, "6. Profile & Conformal UQ",
        "• Reconstructed $\\widehat{T}_t(z)$\n• CRPS-Optimal Scale $\\hat{\\sigma}(z,t)$\n  (Prior Spread + Obs Noise)\n• LOLO Split-Conformal\n  90%/95% Intervals $[\\hat{L},\\hat{U}]$",
        "#E7F5F1", C_TEAL)
    box(81.8, 1.5, 21.4, 21.6, "7. 4-Tier Quality Flags",
        "• Tier 1: Same-Day TIR\n  Epilimnion (MAE 1.02 °C)\n• Tier 2: Thermal Memory\n• Tier 3: Prior Consensus\n• Tier 4: Deep Unobserved /\n  High Epistemic Spread",
        "#F2F4F6", C_SLATE)

    arrow(23.1, 38.0, 26.3, 38.0, C_NAVY)
    arrow(23.1, 13.5, 26.3, 13.5, C_TEAL)
    arrow(23.1, 18.5, 26.3, 34.0, C_TERRA, rad=-0.10)
    arrow(50.7, 38.5, 53.9, 36.5, C_TERRA)
    arrow(50.7, 17.0, 53.9, 25.0, C_STEEL)
    arrow(50.7, 6.5, 53.9, 6.5, C_PLUM)
    arrow(78.5, 36.0, 81.5, 37.0, C_BRICK)
    arrow(78.5, 21.5, 81.5, 14.0, C_SLATE)
    arrow(66.2, 11.4, 66.2, 13.3, C_PLUM)

    ax.set_title("HydroObs-PINO: Hydrology-Aware Adaptive Thermal Infrared Profile Retrieval & Observability Framework", fontsize=9.2, fontweight="bold", pad=4)
    save_fig(fig, "fig2_framework_architecture")


# ---------------------------------------------------------------------------
# Figure 3 (HERO REDESIGN): Nature/TGRS Multi-Panel Benchmark & Test-Point Suite
#   a: Depth-band lake-equal RMSE & MAE paired horizontal bars
#   b: 11-Model Physical, ML & Assimilation Raincloud Comparison
#   c: Held-out test-point Observed vs. Predicted scatter across 5 TP lakes (by season)
#   d: Season x Depth assimilation gain heatmap
#   e: Per-lake static vs. adaptive RMSE improvement dumbbell
# ---------------------------------------------------------------------------
def make_fig3_assimilation_benchmark_seasons() -> None:
    hp = pd.read_parquet(DATA / "regional_hydroobs_predictions.parquet")
    uq = pd.read_parquet(DATA / "regional_uq_predictions.parquet")
    pl = pd.read_csv(RESULTS / "per_lake_rmse_all.csv", index_col=0).reindex(LAKE_ORDER)
    peer = pd.read_csv(INPUTS / "peer_models_per_lake_rmse.csv", index_col=0).reindex(LAKE_ORDER)
    sd = pd.read_csv(RESULTS / "season_x_depth_observability_matrix.csv")

    fig = plt.figure(figsize=(8.8, 8.65))
    outer = gridspec.GridSpec(
        3, 1, figure=fig,
        height_ratios=[1.52, 0.88, 0.96],
        hspace=0.34,
    )

    # ---- Row 1: Panel a (Depth Bars) + Panel b (11-Model Raincloud) ----
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[0.84, 1.38], wspace=0.40)

    # Panel a: Paired horizontal RMSE / MAE bars across depth bands
    ax_a = fig.add_subplot(gs_top[0])
    # Compute quadrature lake-equal RMSE & MAE for All depths (fast numpy path)
    df_s = hp.sort_values(["lake_id", "series", "date", "depth_m"])
    z_all = df_s["depth_m"].to_numpy(float)
    obs_all = df_s["observed_c"].to_numpy(float)
    pred_all = df_s["hydroobs_uni"].to_numpy(float)
    q_rows = []
    for key, idx in df_s.groupby(["lake_id", "series", "date"], sort=False).indices.items():
        z = z_all[idx]
        if len(z) < 4 or (z[-1] - z[0]) < 6.0:
            continue
        dz = np.diff(z)
        if np.any(dz <= 0):
            sub = df_s.iloc[idx].groupby("depth_m", as_index=True)[["observed_c", "hydroobs_uni"]].mean()
            z = sub.index.to_numpy(float)
            if len(z) < 4 or (z[-1] - z[0]) < 6.0:
                continue
            obs_v = sub["observed_c"].to_numpy(float)
            pred_v = sub["hydroobs_uni"].to_numpy(float)
            dz = np.diff(z)
        else:
            obs_v = obs_all[idx]
            pred_v = pred_all[idx]
        span = z[-1] - z[0]
        w = np.empty(len(z), dtype=float)
        w[0] = dz[0]
        w[-1] = dz[-1]
        if len(z) > 2:
            w[1:-1] = dz[:-1] + dz[1:]
        w /= 2.0 * span
        err = np.abs(pred_v - obs_v)
        q_rows.append((key[0], float(w @ err), float(w @ (err**2))))
    qdf = pd.DataFrame(q_rows, columns=["lake_id", "q_mae", "q_mse"])
    lk_all = qdf.groupby("lake_id").agg(rmse=("q_mse", lambda s: np.sqrt(s.mean())), mae=("q_mae", "mean"))

    depth_entries = [("All depths", float(lk_all["rmse"].mean()), float(lk_all["mae"].mean()))]
    for code, lbl in [("0-3 m", "0–3 m"), ("3-10 m", "3–10 m"), ("10-20 m", "10–20 m"), (">20 m", ">20 m")]:
        sub = uq[uq["depth_band"] == code]
        r_lk = sub.groupby("lake_id").apply(
            lambda g: np.sqrt(np.mean((g["hydroobs_uni"] - g["observed_c"]) ** 2)), include_groups=False
        )
        m_lk = sub.groupby("lake_id").apply(
            lambda g: np.mean(np.abs(g["hydroobs_uni"] - g["observed_c"])), include_groups=False
        )
        depth_entries.append((lbl, float(r_lk.mean()), float(m_lk.mean())))

    y_d = np.arange(len(depth_entries))[::-1]
    bh = 0.34
    for yi, (lbl, r_v, m_v) in zip(y_d, depth_entries):
        ax_a.barh(yi + bh / 2, r_v, height=bh, color=C_NAVY, edgecolor="none", zorder=3)
        ax_a.barh(yi - bh / 2, m_v, height=bh, color=C_TEAL, edgecolor="none", zorder=3)
        ax_a.text(r_v + 0.045, yi + bh / 2, f"{r_v:.2f}", va="center", ha="left", fontsize=7.2, fontweight="bold", color=C_NAVY)
        ax_a.text(m_v + 0.045, yi - bh / 2, f"{m_v:.2f}", va="center", ha="left", fontsize=7.2, fontweight="bold", color=C_TEAL)

    ax_a.set_yticks(y_d)
    ax_a.set_yticklabels([d[0] for d in depth_entries], fontsize=7.5)
    ax_a.set_xlim(0.0, 2.55)
    ax_a.set_xlabel("Lake-Equal Error (°C)")
    ax_a.set_title("11-Lake LOLO CV · N = 62,493", loc="left", pad=8)
    ax_a.grid(axis="x", linestyle=":", lw=0.55, color="#BFC9D2", alpha=0.8)
    ax_a.set_axisbelow(True)
    ax_a.legend(
        handles=[Patch(facecolor=C_NAVY, label="RMSE"), Patch(facecolor=C_TEAL, label="MAE")],
        loc="upper right", frameon=False, fontsize=7.1, handlelength=1.4,
    )
    panel_tag(ax_a, "a", x=-0.18, y=1.03)

    # Panel b: 11-Model Physical, ML & Assimilation Raincloud Comparison
    ax_b = fig.add_subplot(gs_top[1])
    ref_vals = pl["hydroobs_uni"].to_numpy()
    raincloud_specs = [
        ("HydroObs-PINO", pl["hydroobs_uni"].to_numpy(), C_TEAL, True),
        ("Unified Prior (Off)", pl["prior_uni"].to_numpy(), "#4D7B8B", False),
        ("Static PINO + Sat", pl["v29_decay"].to_numpy(), "#5E758C", False),
        ("XGBoost", peer["xgboost"].to_numpy(), "#6C7A89", False),
        ("Random Forest", peer["random_forest"].to_numpy(), "#738290", False),
        ("PGDL-Regional", peer["pgdl_regional"].to_numpy(), "#7C8B98", False),
        ("TCN", peer["tcn"].to_numpy(), "#8A949E", False),
        ("Simstrat (default)", peer["simstrat"].to_numpy(), "#9A8F8A", False),
        ("PGDL-MTL9", peer["pgdl_mtl9"].to_numpy(), "#B48472", False),
        ("FLake", peer["flake"].to_numpy(), "#C2765C", False),
        ("GLM", peer["glm"].to_numpy(), C_BRICK, False),
    ]
    # Verify strictly positive paired 95% bootstrap CIs against all 10 baselines
    sig_wins = 0
    for lbl, vals, _, is_hero in raincloud_specs:
        if not is_hero:
            lo, _ = bootstrap_ci(vals - ref_vals)
            if lo > 0:
                sig_wins += 1

    rc_data = [
        {"label": lbl, "values": vals, "color": col, "hero": is_hero, "mean": float(np.mean(vals))}
        for lbl, vals, col, is_hero in raincloud_specs
    ]
    draw_raincloud_panel(
        ax_b, rc_data,
        xlim=(0.4, 8.35),
        right_col_x=8.95,
        xlabel="Held-Out Per-Lake RMSE (°C; right column = 11-lake equal mean)",
        title="11 Physical, ML & Assimilation Benchmarks",
        callout_text=f"Lake-equal mean · {sig_wins}/10 paired 95% CI > 0",
    )
    panel_tag(ax_b, "b", x=-0.27, y=1.03)

    # ---- Row 2: Panel c (5 Representative TP Lakes Seasonal Test-Point Scatter) ----
    gs_mid = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=outer[1], wspace=0.22)
    scatter_lakes = [
        ("selin_co", "01 Siling Co"),
        ("bamu_co", "02 Bamu Co"),
        ("nam_co", "03 Nam Co"),
        ("paiku_co", "04 Paiku Co"),
        ("langa_co", "05 Langa Co"),
    ]
    for j, (lk, title_lk) in enumerate(scatter_lakes):
        ax = fig.add_subplot(gs_mid[j])
        sub = hp[hp["lake_id"] == lk]
        pt_rmse = float(np.sqrt(np.mean((sub["hydroobs_uni"] - sub["observed_c"]) ** 2)))

        ax.plot([-0.5, 19.0], [-0.5, 19.0], color="#566573", ls="--", lw=0.85, zorder=1)
        for s_code, s_lbl, s_col in SEASON_STYLE:
            sg = sub[sub["season"] == s_code]
            if len(sg):
                ax.scatter(
                    sg["observed_c"], sg["hydroobs_uni"],
                    s=5.5, color=s_col, alpha=0.45, edgecolors="none",
                    rasterized=True, label=s_lbl, zorder=3,
                )

        ax.text(
            0.06, 0.94, f"n = {len(sub):,}\n{pt_rmse:.2f} °C",
            transform=ax.transAxes, ha="left", va="top",
            fontsize=6.7, color=C_INK, linespacing=1.28,
        )
        ax.set_title(title_lk, loc="left", fontsize=7.8, fontweight="bold", pad=5)
        ax.set_xlim(-0.5, 18.8)
        ax.set_ylim(-0.5, 18.8)
        ax.set_xticks([0, 5, 10, 15])
        ax.set_yticks([0, 5, 10, 15])
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Observed (°C)", fontsize=7.3)
        if j == 0:
            ax.set_ylabel("Predicted (°C)", fontsize=7.3)
            panel_tag(ax, "c", x=-0.34, y=1.10)
        else:
            ax.set_yticklabels([])
        ax.grid(True, linestyle=":", lw=0.45, color="#CCD5DD", alpha=0.75)

        if j == 4:
            leg_h = [
                Line2D([0], [0], marker="o", color="w", markerfacecolor=col, ms=4.5, label=lbl)
                for _, lbl, col in SEASON_STYLE
            ]
            ax.legend(
                handles=leg_h, loc="lower right", frameon=True, framealpha=0.95,
                edgecolor="#D0D7DE", fontsize=5.8, handletextpad=0.15,
                borderpad=0.28, labelspacing=0.22,
            )

    # ---- Row 3: Panel d (Season x Depth Gain Heatmap) + Panel e (Per-Lake Gain Dumbbell) ----
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[2], width_ratios=[0.96, 1.26], wspace=0.36)

    # Panel d: Season x Depth heatmap
    ax_d = fig.add_subplot(gs_bot[0])
    seasons = ["MAM", "JJA", "SON"]
    bands = ["0-3 m", "3-10 m", "10-20 m", ">20 m"]
    band_labels = ["0–3 m", "3–10 m", "10–20 m", ">20 m"]
    mat = np.full((len(bands), len(seasons)), np.nan)
    mat_stat = np.full((len(bands), len(seasons)), np.nan)
    for _, r in sd.iterrows():
        bi = bands.index(r["depth_band"])
        si = seasons.index(r["season"])
        mat[bi, si] = r["delta_adap_vs_prior"]
        mat_stat[bi, si] = r["delta_adap_vs_static"]

    im = ax_d.imshow(mat, cmap=TGRS_DIV_CMAP, norm=TwoSlopeNorm(vmin=-0.88, vcenter=0.0, vmax=0.18), aspect="auto")
    ax_d.set_xticks(range(len(seasons)))
    ax_d.set_xticklabels(["Spring (MAM)", "Summer (JJA)", "Autumn (SON)"], fontsize=7.1)
    ax_d.set_yticks(range(len(bands)))
    ax_d.set_yticklabels(band_labels, fontsize=7.2)
    for bi in range(len(bands)):
        for si in range(len(seasons)):
            v = mat[bi, si]
            vs = mat_stat[bi, si]
            if np.isfinite(v):
                txt_c = "white" if v < -0.52 else C_INK
                ax_d.text(
                    si, bi, f"{v:+.2f} °C\n({vs:+.2f})",
                    ha="center", va="center", fontsize=6.4, fontweight="bold", color=txt_c,
                )
            else:
                ax_d.text(si, bi, "—", ha="center", va="center", fontsize=7.5, color="#8A949E")
    cbar = fig.colorbar(im, ax=ax_d, fraction=0.055, pad=0.03)
    cbar.set_label("ΔRMSE vs. Prior (°C)", fontsize=6.8)
    cbar.ax.tick_params(labelsize=6.4)
    ax_d.set_title("Season × Depth Gain (parentheses: vs. Static g)", loc="left", fontsize=7.9, pad=6)
    panel_tag(ax_d, "d", x=-0.18, y=1.06)

    # Panel e: Per-lake assimilation improvement dumbbell
    ax_e = fig.add_subplot(gs_bot[1])
    ass_lakes = [
        "bangong_co_east", "langa_co", "paiku_co", "nam_co",
        "bamu_co", "dagze_co", "longmu_co", "ngoring", "selin_co",
    ]
    d_old = (pl.loc[ass_lakes, "candidate_off"] - pl.loc[ass_lakes, "memory_decay"]).to_numpy()
    d_new = (pl.loc[ass_lakes, "candidate_off"] - pl.loc[ass_lakes, "hydroobs_mem"]).to_numpy()
    yl = np.arange(len(ass_lakes))[::-1]
    ax_e.axvline(0.0, color="#4A5560", lw=0.8, ls="--", zorder=1)
    for i in range(len(ass_lakes)):
        seg_col = C_TEAL if d_new[i] >= d_old[i] else C_SLATE
        ax_e.plot([d_old[i], d_new[i]], [yl[i], yl[i]], color=seg_col, lw=1.35, alpha=0.75, zorder=2)
    ax_e.scatter(d_old, yl, s=30, color="#95A5B4", marker="s", edgecolor=C_INK, lw=0.45, zorder=3, label="Static update")
    ax_e.scatter(d_new, yl, s=38, color=C_TEAL, marker="o", edgecolor=C_INK, lw=0.5, zorder=4, label="HydroObs adaptive")
    ax_e.set_yticks(yl)
    ax_e.set_yticklabels([LAKE_DISPLAY[lk] for lk in ass_lakes], fontsize=7.1)
    ax_e.set_xlim(-0.26, 0.68)
    ax_e.set_xlabel("RMSE Reduction vs. Prior (°C; Positive = Improved)")
    ax_e.set_title("Per-Lake Assimilation Recovery Across Regimes", loc="left", fontsize=7.9, pad=6)
    ax_e.grid(axis="x", linestyle=":", lw=0.5, color="#BFC9D2", alpha=0.75)
    ax_e.set_axisbelow(True)
    ax_e.legend(loc="lower right", fontsize=6.5, frameon=True, framealpha=0.95, edgecolor="#D0D7DE")
    panel_tag(ax_e, "e", x=-0.16, y=1.06)

    save_fig(fig, "fig3_assimilation_benchmark_seasons")


# ---------------------------------------------------------------------------
# Supplementary Figure S1: All 11 Held-Out TP Lakes Seasonal Test-Point Scatters
# ---------------------------------------------------------------------------
def make_figS1_all11_test_scatters() -> None:
    hp = pd.read_parquet(DATA / "regional_hydroobs_predictions.parquet")
    fig, axes = plt.subplots(3, 4, figsize=(8.8, 6.9), gridspec_kw={"wspace": 0.24, "hspace": 0.34})
    axes_flat = axes.ravel()

    ordered = [
        "selin_co", "bamu_co", "nam_co", "paiku_co",
        "langa_co", "bangong_co_east", "dagze_co", "longmu_co",
        "ngoring", "pangduo_reservoir", "mang_co_se",
    ]
    for i, lk in enumerate(ordered):
        ax = axes_flat[i]
        sub = hp[hp["lake_id"] == lk]
        pt_rmse = float(np.sqrt(np.mean((sub["hydroobs_uni"] - sub["observed_c"]) ** 2)))
        pt_mae = float(np.mean(np.abs(sub["hydroobs_uni"] - sub["observed_c"])))
        lo_v = min(-1.0, float(sub["observed_c"].min()) - 0.8)
        hi_v = max(18.5, float(sub["observed_c"].max()) + 0.8)

        ax.plot([lo_v, hi_v], [lo_v, hi_v], color="#566573", ls="--", lw=0.85, zorder=1)
        for s_code, s_lbl, s_col in SEASON_STYLE:
            sg = sub[sub["season"] == s_code]
            if len(sg):
                ax.scatter(
                    sg["observed_c"], sg["hydroobs_uni"],
                    s=5.0, color=s_col, alpha=0.42, edgecolors="none",
                    rasterized=True, zorder=3,
                )
        ax.text(
            0.05, 0.94, f"n = {len(sub):,}\nRMSE {pt_rmse:.2f} °C\nMAE {pt_mae:.2f} °C",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.2, color=C_INK, linespacing=1.22,
        )
        ax.set_title(f"{i+1:02d} {LAKE_DISPLAY[lk]}", loc="left", fontsize=7.8, fontweight="bold", pad=4)
        ax.set_xlim(lo_v, hi_v)
        ax.set_ylim(lo_v, hi_v)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, linestyle=":", lw=0.45, color="#CCD5DD", alpha=0.75)
        if i >= 8:
            ax.set_xlabel("Observed (°C)", fontsize=7.2)
        if i % 4 == 0:
            ax.set_ylabel("Predicted (°C)", fontsize=7.2)

    # 12th panel: Pooled all-11-lake summary + clean legend
    ax_p = axes_flat[11]
    all_rmse = float(np.sqrt(np.mean((hp["hydroobs_uni"] - hp["observed_c"]) ** 2)))
    all_mae = float(np.mean(np.abs(hp["hydroobs_uni"] - hp["observed_c"])))
    ax_p.plot([-6, 22], [-6, 22], color="#566573", ls="--", lw=0.9, zorder=1)
    ax_p.fill_between([-6, 22], [-7, 21], [-5, 23], color=C_NAVY, alpha=0.08, zorder=0)
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(hp), size=min(12000, len(hp)), replace=False)
    hp_sub = hp.iloc[sample_idx]
    for s_code, s_lbl, s_col in SEASON_STYLE:
        sg = hp_sub[hp_sub["season"] == s_code]
        ax_p.scatter(
            sg["observed_c"], sg["hydroobs_uni"],
            s=4.0, color=s_col, alpha=0.35, edgecolors="none", rasterized=True, label=s_lbl, zorder=3,
        )
    ax_p.text(
        0.05, 0.94, f"All 11 Lakes\nN = {len(hp):,}\nRMSE {all_rmse:.2f} °C\nMAE {all_mae:.2f} °C",
        transform=ax_p.transAxes, ha="left", va="top", fontsize=6.3, fontweight="bold", color=C_NAVY, linespacing=1.22,
    )
    ax_p.set_title("12 Pooled LOLO (All Lakes)", loc="left", fontsize=7.8, fontweight="bold", color=C_NAVY, pad=4)
    ax_p.set_xlim(-6, 21.5)
    ax_p.set_ylim(-6, 21.5)
    ax_p.set_aspect("equal", adjustable="box")
    ax_p.set_xlabel("Observed (°C)", fontsize=7.2)
    ax_p.grid(True, linestyle=":", lw=0.45, color="#CCD5DD", alpha=0.75)
    leg_h = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=col, ms=4.8, label=lbl)
        for _, lbl, col in SEASON_STYLE
    ]
    ax_p.legend(
        handles=leg_h, loc="lower right", frameon=True, framealpha=0.96,
        edgecolor="#D0D7DE", fontsize=6.0, handletextpad=0.2, borderpad=0.3,
    )

    fig.suptitle(
        "Complete Strict Leave-One-Lake-Out Held-Out Test-Point Evaluation Across All 11 Tibetan Plateau Lakes",
        fontsize=9.2, fontweight="bold", y=0.962, color=C_INK,
    )
    save_fig(fig, "figS1_all11_lakes_test_scatter")


# ---------------------------------------------------------------------------
# Figure 4: MODIS Diurnal Physics, L4 Smoothing Audit & 8-Lake Raincloud Skill
# ---------------------------------------------------------------------------
def make_fig4_modis_dwl_and_causality() -> None:
    dwl = pd.read_csv(RESULTS / "modis_dwl_physics_pairs.csv")
    lag = pd.read_csv(RESULTS / "causal_l3_vs_l4_lag1_audit.csv")
    mp = pd.read_parquet(DATA / "regional_modis_benchmark_points.parquet")

    dn = mp[mp["has_day"] & mp["has_night"]].copy()
    modis_arms = [
        "prior_uni", "cci_l4", "modis_day_raw", "modis_day_dwl",
        "modis_night_raw", "modis_night_corr", "modis_dn_fused", "modis_night_prio",
    ]
    qm = quadrature_profiles(dn, modis_arms)
    pl_m = np.sqrt(qm["mse"].groupby(level="lake_id").mean())

    fig = plt.figure(figsize=(9.2, 3.65))
    gs_ab = gridspec.GridSpec(1, 2, figure=fig, left=0.06, right=0.51, width_ratios=[1.12, 0.96], wspace=0.34)
    gs_c = gridspec.GridSpec(1, 1, figure=fig, left=0.66, right=0.95)
    axes = [fig.add_subplot(gs_ab[0]), fig.add_subplot(gs_ab[1]), fig.add_subplot(gs_c[0])]

    # Panel a: DWL wind suppression
    ax = axes[0]
    for plat, col, mk, lbl in [("aqua", C_TERRA, "o", "Aqua (13.4/01.8 LT)"), ("terra", C_STEEL, "s", "Terra (10.9/22.1 LT)")]:
        sub = dwl[dwl["platform"] == plat]
        ax.scatter(sub["wind_day_ms"], sub["dwl_amp_c"], s=14, color=col, marker=mk, alpha=0.36, edgecolors="none", label=lbl)
    bins = np.linspace(0.5, 9.5, 9)
    dwl["wbin"] = pd.cut(dwl["wind_day_ms"], bins)
    bm = dwl.groupby("wbin", observed=True).agg(
        w=("wind_day_ms", "median"),
        med=("dwl_amp_c", "median"),
        q25=("dwl_amp_c", lambda s: s.quantile(0.25)),
        q75=("dwl_amp_c", lambda s: s.quantile(0.75)),
    ).dropna()
    ax.plot(bm["w"], bm["med"], color=C_NAVY, lw=1.9, marker="D", ms=3.5, zorder=5, label="Binned median")
    ax.fill_between(bm["w"], bm["q25"], bm["q75"], color=C_NAVY, alpha=0.14, zorder=4)
    ax.axhline(0, color="#7F8C8D", lw=0.75, ls="--")
    ax.text(
        0.97, 0.95, "$r = -0.31$ ($p < 10^{-9}$)\nAqua: $+3.03$ °C\nTerra: $+2.78$ °C\n($n = 381$, 8 lakes)",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.2,
        bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="#D0D7DE", alpha=0.95),
    )
    ax.set_xlim(0.2, 10.0)
    ax.set_ylim(-2.5, 9.5)
    ax.set_xlabel("Daytime 10-m Wind $U_{10}$ (m s$^{-1}$)")
    ax.set_ylabel("Diurnal Skin Swing $T_{\\mathrm{Day}} - T_{\\mathrm{Night}}$ (°C)")
    ax.set_title("TP Diurnal Warm Layer Physics", loc="left", fontsize=8.2, pad=8)
    ax.grid(True, linestyle=":", lw=0.5, color="#BFC9D2", alpha=0.75)
    ax.legend(loc="lower left", fontsize=5.9, frameon=True, framealpha=0.95, edgecolor="#D0D7DE")
    panel_tag(ax, "a", x=-0.18, y=1.04)

    # Panel b: L4 Smoothing vs Causal L3
    ax = axes[1]
    order_b = [
        ("ESA CCI L4 (DINEOF)", "CCI L4\n(DINEOF)", C_NAVY),
        ("MODIS L3 Day Raw (Causal)", "Day\nRaw", C_BRICK),
        ("MODIS L3 Day DWL-Corr (Causal)", "Day\nDWL", C_OCHRE),
        ("MODIS L3 Night Raw (Causal)", "Night\nRaw", C_STEEL),
        ("MODIS L3 Night Corr (Causal)", "Night\nCorr", C_TEAL),
    ]
    lag_i = lag.set_index("product")
    xs = np.arange(len(order_b))
    vals = [lag_i.loc[k, "day_to_day_rmsd_c"] for k, _, _ in order_b]
    corrs = [lag_i.loc[k, "lag1_corr"] for k, _, _ in order_b]
    cols = [c for _, _, c in order_b]
    bars = ax.bar(xs, vals, width=0.56, color=cols, edgecolor="none", alpha=0.92, zorder=3)
    for b, v, r in zip(bars, vals, corrs):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.2f}\n(r={r:.2f})", ha="center", va="bottom", fontsize=5.8, color=C_INK)
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl, _ in order_b], fontsize=6.5)
    ax.set_ylim(0, 2.04)
    ax.set_ylabel("Lag-1 Day-to-Day RMSD (°C)")
    ax.set_title("L4 Smoothing vs. Causal L3", loc="left", fontsize=8.2, pad=8)
    ax.grid(axis="y", linestyle=":", lw=0.5, color="#BFC9D2", alpha=0.75)
    ax.set_axisbelow(True)
    panel_tag(ax, "b", x=-0.20, y=1.04)

    # Panel c: Raincloud 8-Lake MODIS Multi-Pass Benchmark
    ax = axes[2]
    rc_modis = [
        {"label": "MODIS Night Corr", "values": pl_m["modis_night_corr"].to_numpy(), "color": C_TEAL, "hero": True},
        {"label": "ESA CCI L4 (Ref.)", "values": pl_m["cci_l4"].to_numpy(), "color": C_NAVY, "hero": False},
        {"label": "MODIS Night-Prio", "values": pl_m["modis_night_prio"].to_numpy(), "color": "#2E8B78", "hero": False},
        {"label": "MODIS D+N Fused", "values": pl_m["modis_dn_fused"].to_numpy(), "color": C_STEEL, "hero": False},
        {"label": "MODIS Night Raw", "values": pl_m["modis_night_raw"].to_numpy(), "color": "#6E859B", "hero": False},
        {"label": "MODIS Day DWL", "values": pl_m["modis_day_dwl"].to_numpy(), "color": C_OCHRE, "hero": False},
        {"label": "Unified Prior (Off)", "values": pl_m["prior_uni"].to_numpy(), "color": C_SLATE, "hero": False},
        {"label": "MODIS Day Raw", "values": pl_m["modis_day_raw"].to_numpy(), "color": C_BRICK, "hero": False},
    ]
    draw_raincloud_panel(
        ax, rc_modis,
        xlim=(0.82, 3.95),
        right_col_x=4.30,
        xlabel="8-Lake Common D+N RMSE (°C; n=291)",
        title="Multi-Pass MODIS Skill Recovery",
        callout_text="Matches L4 (Δ = +0.002 °C)",
        seed=20261207,
    )
    panel_tag(ax, "c", x=-0.38, y=1.04)

    save_fig(fig, "fig4_modis_dwl_and_causality")


# ---------------------------------------------------------------------------
# Figure 5: Vertical Observability, Null-Space & Optical Clarity (Harmonized TGRS)
# ---------------------------------------------------------------------------
def make_fig5_vertical_observability_optics() -> None:
    obs_s = pd.read_csv(RESULTS / "observability_depth_summary.csv")
    null_s = pd.read_csv(RESULTS / "nullspace_regime_summary.csv")
    opt = pd.read_csv(RESULTS / "optical_clarity_observability_fv.csv")

    fig, axes = plt.subplots(
        1, 3, figsize=(8.6, 3.35),
        gridspec_kw={"width_ratios": [1.0, 1.05, 1.15], "wspace": 0.36},
    )

    # Panel a
    ax = axes[0]
    for st, col, mk, lbl in [
        ("Stratified (dT>=2C)", C_TERRA, "o", "Stratified (ΔT≥2 °C)"),
        ("Weak/Mixed (dT<2C)", C_NAVY, "s", "Weak/Mixed (ΔT<2 °C)"),
    ]:
        sub = obs_s[obs_s["strat_state"] == st].sort_values("lag_day")
        ax.plot(sub["lag_day"], sub["z_obs_efold_m"], color=col, marker=mk, lw=1.85, ms=4.5, label=lbl)
        zm = sub["z_mix_init_m"].iloc[0]
        ax.axhline(min(zm, 32), color=col, ls="--", lw=0.85, alpha=0.55)
    ax.text(12.5, 6.2, "Stratified $z_{\\mathrm{mix}}$ = 8.4 m", fontsize=6.2, color=C_TERRA, fontweight="bold")
    ax.text(7.5, 29.8, "Mixed $z_{\\mathrm{mix}}$ = 41.7 m (off-scale)", fontsize=6.0, color=C_NAVY)
    ax.set_xlabel("Elapsed Days After Surface Impulse")
    ax.set_ylabel("e-Folding Observability Depth $z_{\\mathrm{obs}}$ (m)")
    ax.set_ylim(0, 33.5)
    ax.set_title("Vertical Observability Horizon", loc="left", fontsize=8.2, pad=8)
    ax.grid(True, linestyle=":", lw=0.5, color="#BFC9D2", alpha=0.75)
    ax.legend(loc="center right", fontsize=6.3, frameon=True, framealpha=0.95, edgecolor="#D0D7DE")
    panel_tag(ax, "a", x=-0.18, y=1.04)

    # Panel b
    ax = axes[1]
    d30 = null_s[null_s["elapsed_day"] == 30]
    bands = ["0-3 m", "3-10 m", "10-20 m", ">20 m"]
    x = np.arange(len(bands))
    w = 0.36
    v_str = [float(d30[(d30["strat_state"] == "Stratified (dT>=2C)") & (d30["band"] == b)]["abs_gap_c"].iloc[0]) for b in bands]
    v_mix = [float(d30[(d30["strat_state"] == "Weak/Mixed (dT<2C)") & (d30["band"] == b)]["abs_gap_c"].iloc[0]) for b in bands]
    r_str = [float(d30[(d30["strat_state"] == "Stratified (dT>=2C)") & (d30["band"] == b)]["persistence_ratio"].iloc[0]) for b in bands]
    r_mix = [float(d30[(d30["strat_state"] == "Weak/Mixed (dT<2C)") & (d30["band"] == b)]["persistence_ratio"].iloc[0]) for b in bands]

    b1 = ax.bar(x - w / 2, v_str, width=w, color=C_TERRA, edgecolor="none", alpha=0.92, label="Stratified (ΔT≥2 °C)", zorder=3)
    b2 = ax.bar(x + w / 2, v_mix, width=w, color=C_NAVY, edgecolor="none", alpha=0.90, label="Weak/Mixed (ΔT<2 °C)", zorder=3)
    for bi, (bar1, bar2) in enumerate(zip(b1, b2)):
        ax.text(
            bar1.get_x() + bar1.get_width() / 2, bar1.get_height() + 0.006,
            f"{v_str[bi]:.2f}" + (f"\n({100*r_str[bi]:.0f}%)" if np.isfinite(r_str[bi]) and bi >= 2 else ""),
            ha="center", va="bottom", fontsize=5.7, color=C_TERRA, fontweight="bold",
        )
        ax.text(
            bar2.get_x() + bar2.get_width() / 2, bar2.get_height() + 0.006,
            f"{v_mix[bi]:.2f}" + (f"\n({100*r_mix[bi]:.0f}%)" if np.isfinite(r_mix[bi]) and bi >= 2 else ""),
            ha="center", va="bottom", fontsize=5.7, color=C_NAVY, fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(["0–3 m", "3–10 m", "10–20 m", ">20 m"], fontsize=7.0)
    ax.set_ylim(0, 0.35)
    ax.set_ylabel("Day-30 Twin Separation |ΔT| (°C)")
    ax.set_title("Interior Dipole Null-Space (Day 30)", loc="left", fontsize=8.2, pad=8)
    ax.grid(axis="y", linestyle=":", lw=0.5, color="#BFC9D2", alpha=0.75)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=6.3, frameon=True, framealpha=0.95, edgecolor="#D0D7DE")
    panel_tag(ax, "b", x=-0.18, y=1.04)

    # Panel c
    ax = axes[2]
    sweep = opt[opt["kd_scenario"] != "landsat_actual"].copy()
    act_kd = opt[opt["kd_scenario"] == "landsat_actual"].copy()
    lake_cols = {"bamu_co": C_TEAL, "langa_co": C_OCHRE, "ngoring": C_PLUM, "paiku_co": C_NAVY}
    for lk, g in sweep.groupby("lake_id"):
        g = g.sort_values("kd_m_inv")
        ax.plot(g["kd_m_inv"], g["z_obs_7d_m"], color=lake_cols[lk], lw=1.45, alpha=0.85, marker="o", ms=3.6, label=LAKE_DISPLAY[lk])
        a_lk = act_kd[act_kd["lake_id"] == lk].iloc[0]
        ax.scatter(a_lk["kd_m_inv"], a_lk["z_obs_7d_m"], marker="*", s=105, color=lake_cols[lk], edgecolor=C_INK, lw=0.55, zorder=6)
    mean_sw = sweep.groupby("kd_m_inv")[["jja_zmix_m", "z_obs_7d_m"]].mean().reset_index().sort_values("kd_m_inv")
    ax.plot(mean_sw["kd_m_inv"], mean_sw["jja_zmix_m"], color=C_INK, ls="--", lw=1.65, label="Mean JJA $z_{\\mathrm{mix}}$")
    ax.set_xscale("log")
    ax.set_xticks([0.18, 0.35, 0.70, 1.50])
    ax.set_xticklabels(["0.18\n(Clear)", "0.35", "0.70", "1.50\n(Turbid)"], fontsize=6.8)
    ax.set_xlabel("Optical Attenuation $K_d$ (m$^{-1}$, log scale)")
    ax.set_ylabel("Depth (m): $z_{\\mathrm{obs,7d}}$ (solid) / $z_{\\mathrm{mix}}$ (dashed)")
    ax.set_ylim(1, 26.5)
    ax.set_title("Optical Clarity Control (Stars: Landsat $K_d$)", loc="left", fontsize=7.9, pad=8)
    ax.grid(True, which="both", linestyle=":", lw=0.45, color="#BFC9D2", alpha=0.7)
    ax.legend(loc="upper right", fontsize=5.9, frameon=True, framealpha=0.95, edgecolor="#D0D7DE", ncol=2, handletextpad=0.3, columnspacing=0.6)
    panel_tag(ax, "c", x=-0.18, y=1.04)

    save_fig(fig, "fig5_vertical_observability_optics")


# ---------------------------------------------------------------------------
# Figure 6: Hydrological Controls, Ice-Edge Dynamics & Multi-Sensor Scaling
# ---------------------------------------------------------------------------
def make_fig6_hydrological_controls_scaling() -> None:
    attr = pd.read_csv(RESULTS / "hydrological_cross_lake_attribution.csv")
    ice_p = pd.read_csv(RESULTS / "ice_edge_proximity_audit.csv")
    scale = pd.read_csv(RESULTS / "sensor_resolution_scaling_tp202.csv")
    emp = pd.read_csv(RESULTS / "cci_empirical_core_pixels.csv")

    fig, axes = plt.subplots(
        1, 3, figsize=(8.8, 3.4),
        gridspec_kw={"width_ratios": [1.08, 0.96, 1.16], "wspace": 0.56},
    )

    # Panel a
    ax = axes[0]
    ass = attr[attr["active_rate"] > 0].copy()
    reg_cols = {
        "Freshwater dimictic": C_STEEL, "Brackish dimictic": C_TEAL,
        "Saline meromictic": C_OCHRE, "Hypersaline meromictic": C_TERRA,
    }
    for reg, grp in ass.groupby("regime"):
        sz = 28 + 13 * grp["sdd_2010_2018_m"].fillna(3.0)
        ax.scatter(
            grp["prior_shallow_rmse_c"], grp["gain_act_uni_c"], s=sz,
            color=reg_cols[reg], edgecolors=C_INK, lw=0.55, alpha=0.92, label=reg, zorder=4,
        )
    ax.axhline(0, color="#7F8C8D", ls="--", lw=0.75)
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
        ax.text(r["prior_shallow_rmse_c"] + dx, r["gain_act_uni_c"] + dy, r["display_name"], fontsize=6.2, fontweight="bold", color=C_INK)
    ax.set_xlim(0.68, 3.48)
    ax.set_ylim(-0.58, 1.24)
    ax.set_xlabel("Prior 0–10 m RMSE (°C)")
    ax.set_ylabel("Active-Day TIR Gain ΔRMSE (°C)")
    ax.set_title("Cross-Lake Hydrological Control", loc="left", fontsize=8.1, pad=8)
    ax.grid(True, linestyle=":", lw=0.5, color="#BFC9D2", alpha=0.75)
    leg_h = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=col, markeredgecolor=C_INK, ms=5.0, label=reg)
        for reg, col in reg_cols.items()
    ]
    ax.legend(handles=leg_h, loc="lower right", fontsize=5.8, frameon=True, framealpha=0.95, edgecolor="#D0D7DE", handletextpad=0.3)
    panel_tag(ax, "a", x=-0.18, y=1.04)

    # Panel b
    ax = axes[1]
    x = np.arange(len(ice_p))
    w = 0.36
    ax.bar(x - w / 2, ice_p["shallow_prior_rmse_c"], width=w, color="#C8D3DC", edgecolor="none", label="Unified Prior", zorder=3)
    ax.bar(x + w / 2, ice_p["shallow_adap_rmse_c"], width=w, color=C_NAVY, edgecolor="none", label="HydroObs-PINO", zorder=3)
    ax2 = ax.twinx()
    ax2.plot(x, ice_p["skin_minus_obs_bias_c"], color=C_TERRA, marker="D", ms=4.5, lw=1.6, label="Skin−Obs Bias", zorder=5)
    ax2.set_ylabel("Skin − In-Situ Bias (°C)", color=C_TERRA, fontsize=7.4)
    ax2.tick_params(axis="y", colors=C_TERRA, labelsize=7.0)
    ax2.set_ylim(-0.05, 0.50)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(C_TERRA)
    ax.set_xticks(x)
    ax.set_xticklabels(["0–14 d\n(Margin)", "15–30 d\n(Trans.)", "31–60 d\n(Mid)", ">60 d\n(Peak)"], fontsize=6.4)
    ax.set_ylim(0, 2.55)
    ax.set_ylabel("0–10 m RMSE (°C)")
    ax.set_title("Ice-Edge Proximity Effect", loc="left", fontsize=8.1, pad=8)
    ax.grid(axis="y", linestyle=":", lw=0.5, color="#BFC9D2", alpha=0.75)
    ax.set_axisbelow(True)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=5.8, frameon=True, framealpha=0.95, edgecolor="#D0D7DE")
    panel_tag(ax, "b", x=-0.20, y=1.04)

    # Panel c
    ax = axes[2]
    c_shore = float(scale["c_shore_calibrated"].iloc[0])
    a_grid = np.logspace(-2, 3.6, 300)
    for d_km, col, lbl in [(1.0, C_NAVY, "MODIS/CCI (1 km)"), (0.10, C_TEAL, "Landsat TIRS (100 m)"), (0.03, C_OCHRE, "SDGSAT-1 (30 m)")]:
        ncore = np.maximum(0.0, (np.sqrt(a_grid) - c_shore * d_km) / d_km) ** 2
        ax.plot(a_grid, np.maximum(ncore, 0.3), color=col, lw=1.75, label=lbl)
    ax.scatter(emp["cci_area_km2"], emp["cci_core_pix"], s=24, color=C_NAVY, edgecolor="white", lw=0.55, zorder=5, label="Empirical CCI masks")
    ax.axhline(10.0, color=C_TERRA, ls="--", lw=1.05, label="QC threshold (10 core px)")
    for name, area_v, mult_x, y_txt in [
        ("BLH-A", 0.015, 1.18, 1.3),
        ("Thulagi", 0.94, 1.18, 1.3),
        ("Mang (SE)", 19.39, 0.54, 1.3),
        ("Nam Co", 2019, 1.18, 1.3),
    ]:
        ax.axvline(area_v, color="#9AA6B2", ls=":", lw=0.8)
        ax.text(area_v * mult_x, y_txt, name, rotation=90, fontsize=5.8, va="bottom", color="#2C3A47")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.01, 4500)
    ax.set_ylim(0.5, 5e5)
    ax.set_xlabel("Lake Surface Area (km$^2$, log scale)")
    ax.set_ylabel("Eroded Pure-Water Core Pixels")
    ax.set_title("Multi-Sensor Resolution Thresholds", loc="left", fontsize=8.1, pad=8)
    ax.grid(True, which="both", linestyle=":", lw=0.45, color="#BFC9D2", alpha=0.65)
    ax.legend(loc="upper left", fontsize=5.7, frameon=True, framealpha=0.95, edgecolor="#D0D7DE")
    panel_tag(ax, "c", x=-0.18, y=1.04)

    save_fig(fig, "fig6_hydrological_controls_scaling")


# ---------------------------------------------------------------------------
# Figure 7: LOLO Calibrated Conformal UQ & Four-Tier Quality Flags (Harmonized TGRS)
# ---------------------------------------------------------------------------
def make_fig7_calibrated_uq_and_tiers() -> None:
    rel = pd.read_csv(RESULTS / "uq_conformal_calibration_summary.csv")
    sk = pd.read_csv(RESULTS / "uq_sharpness_and_crps_by_depth.csv")
    tiers = pd.read_csv(RESULTS / "operational_4tier_observability_flags.csv")

    fig, axes = plt.subplots(
        1, 3, figsize=(8.6, 3.3),
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.16], "wspace": 0.40},
    )

    # Panel a
    ax = axes[0]
    r_all = rel[rel["scope"] == "All depths"].sort_values("nominal_pct")
    ax.plot([40, 100], [40, 100], color="#7F8C8D", ls="--", lw=1.0, label="Ideal calibration")
    ax.plot(r_all["nominal_pct"], r_all["het_cov_pct"], color=C_TEAL, marker="o", ms=5.5, lw=1.95, label="Heteroscedastic conformal")
    ax.plot(r_all["nominal_pct"], r_all["hom_cov_pct"], color=C_SLATE, marker="s", ms=4.5, lw=1.35, ls=":", label="Homoscedastic baseline")
    r_1020 = rel[(rel["scope"] == "10-20 m") & (rel["nominal_pct"] == 90)].iloc[0]
    ax.annotate(
        f"10–20 m (90%):\nHet: {r_1020['het_cov_pct']:.1f}%\nHom: {r_1020['hom_cov_pct']:.1f}%",
        xy=(90, r_all[r_all["nominal_pct"] == 90]["het_cov_pct"].iloc[0]),
        xytext=(50, 82), fontsize=6.1, fontweight="bold", color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.28", fc=C_MINT, ec="#88CBB9", alpha=0.96),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.85),
    )
    ax.set_xlim(45, 98)
    ax.set_ylim(45, 98)
    ax.set_xlabel("Nominal Coverage Level (%)")
    ax.set_ylabel("Held-Out Empirical Coverage (%)")
    ax.set_title("LOLO Conformal Reliability", loc="left", fontsize=8.2, pad=8)
    ax.grid(True, linestyle=":", lw=0.5, color="#BFC9D2", alpha=0.75)
    ax.legend(loc="lower right", fontsize=6.0, frameon=True, framealpha=0.95, edgecolor="#D0D7DE")
    panel_tag(ax, "a", x=-0.18, y=1.04)

    # Panel b
    ax = axes[1]
    sk_d = sk[sk["scope"] != "All depths"].copy()
    x = np.arange(len(sk_d))
    w = 0.36
    ax.bar(x - w / 2, sk_d["mae_lowest_q_sigma"], width=w, color=C_TEAL, edgecolor="none", label="Lowest $\\hat{\\sigma}$ quartile", zorder=3)
    ax.bar(x + w / 2, sk_d["mae_highest_q_sigma"], width=w, color=C_OCHRE, edgecolor="none", label="Highest $\\hat{\\sigma}$ quartile", zorder=3)
    for i, r in enumerate(sk_d.itertuples()):
        ax.text(
            x[i], max(r.mae_lowest_q_sigma, r.mae_highest_q_sigma) + 0.05,
            f"r={r.spearman_sigma_err:+.2f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=C_INK,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(["0–3 m", "3–10 m", "10–20 m", ">20 m"], fontsize=7.0)
    ax.set_ylim(0, 2.08)
    ax.set_ylabel("Realized Field MAE (°C)")
    ax.set_title("Depth Error Discrimination", loc="left", fontsize=8.2, pad=8)
    ax.grid(axis="y", linestyle=":", lw=0.5, color="#BFC9D2", alpha=0.75)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=6.2, frameon=True, framealpha=0.95, edgecolor="#D0D7DE")
    panel_tag(ax, "b", x=-0.18, y=1.04)

    # Panel c
    ax = axes[2]
    xt = np.arange(len(tiers))
    tier_cols = [C_TEAL, C_STEEL, C_OCHRE, C_BRICK]
    ax.bar(xt, tiers["mae_c"], width=0.54, color=tier_cols, edgecolor="none", alpha=0.92, label="Realized MAE (°C)", zorder=3)
    ax2 = ax.twinx()
    ax2.plot(xt, tiers["pct_err_over_2c"], color=C_NAVY, marker="o", ms=4.5, lw=1.6, label="% Errors > 2 °C", zorder=5)
    ax2.set_ylabel("Share of |Error| > 2 °C (%)", color=C_NAVY, fontsize=7.4)
    ax2.tick_params(axis="y", colors=C_NAVY, labelsize=7.0)
    ax2.set_ylim(0, 38)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(C_NAVY)
    for i, r in enumerate(tiers.itertuples()):
        ax.text(i, r.mae_c + 0.04, f"{r.mae_c:.2f} °C\n({r.share_pct:.0f}%)", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_INK)
    ax.set_xticks(xt)
    ax.set_xticklabels(["Tier 1\nSame-Day\nTIR", "Tier 2\nThermal\nMemory", "Tier 3\nPrior\nConsensus", "Tier 4\nDeep High\nSpread"], fontsize=6.2)
    ax.set_ylim(0, 2.08)
    ax.set_ylabel("Realized MAE (°C)")
    ax.set_title("4-Tier Quality Flag Stratification", loc="left", fontsize=8.1, pad=8)
    ax.grid(axis="y", linestyle=":", lw=0.5, color="#BFC9D2", alpha=0.75)
    ax.set_axisbelow(True)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.0, frameon=True, framealpha=0.95, edgecolor="#D0D7DE")
    panel_tag(ax, "c", x=-0.18, y=1.04)

    save_fig(fig, "fig7_calibrated_uq_and_tiers")


# ---------------------------------------------------------------------------
# Figure 8 (HERO REDESIGN — Reference Panel d Style):
#   Independent External (Qinghai 2020) & Temporally Disjoint (Paiku Co 2018–2020)
#   a: Independent Out-of-Sample Scatter with ±1 °C shaded error band
#   b–d: Zero-Shot Qinghai Lake 2020 vertical profiles (open circles + navy curve + ribbon)
#   e–f: Disjoint Paiku Co South 40 m & North 70 m vertical profiles
# ---------------------------------------------------------------------------
def make_fig8_external_qinghai_profiles() -> None:
    qh = pd.read_parquet(RESULTS / "qinghai_2020_comparison.parquet")
    sc = pd.read_csv(RESULTS / "qinghai_2020_adaptive_scores.csv")
    pk = pd.read_parquet(RESULTS / "paiku_disjoint_comparison.parquet")
    pk_sc = pd.read_csv(RESULTS / "paiku_disjoint_adaptive_scores.csv")

    fig = plt.figure(figsize=(8.8, 5.55))
    gs = gridspec.GridSpec(2, 3, figure=fig, width_ratios=[1.16, 0.96, 0.96], wspace=0.30, hspace=0.40)

    # ---- Panel a: Independent Out-of-Sample Scatter (±1 °C error band) ----
    ax_a = fig.add_subplot(gs[0, 0])
    # Collect depth-averaged independent test checkpoints across Qinghai Jul/Aug/Sep + Disjoint Paiku South/North
    scatter_groups = []
    qh_styles = [
        (7, "Qinghai Jul 2020", C_NAVY, "D", 28),
        (8, "Qinghai Aug 2020", C_TEAL, "o", 30),
        (9, "Qinghai Sep 2020", C_OCHRE, "s", 26),
    ]
    all_obs, all_pred = [], []
    for m, lbl, col, mk, sz in qh_styles:
        g = qh[qh["month"] == m].groupby("depth_m")[["figure_C", "adaptive"]].mean().reset_index()
        s_m = sc[(sc["month"] == m) & (sc["method"] == "adaptive")].iloc[0]
        scatter_groups.append((f"{lbl} ({s_m['monthly_rmse_c']:.2f} °C)", g["figure_C"].to_numpy(), g["adaptive"].to_numpy(), col, mk, sz))
        all_obs.append(g["figure_C"].to_numpy())
        all_pred.append(g["adaptive"].to_numpy())

    for st, lbl, col, mk, sz in [
        ("south40m", "Paiku South 40 m", C_STEEL, "^", 30),
        ("north70m", "Paiku North 70 m", C_TERRA, "v", 30),
    ]:
        g = pk[pk["station"] == st].groupby("depth_m")[["observed_c", "adaptive"]].mean().reset_index()
        rmse_st = float(pk_sc[(pk_sc["station"] == st) & (pk_sc["metric"] == "mse")]["adaptive"].iloc[0])
        scatter_groups.append((f"{lbl} ({rmse_st:.2f} °C)", g["observed_c"].to_numpy(), g["adaptive"].to_numpy(), col, mk, sz))
        all_obs.append(g["observed_c"].to_numpy())
        all_pred.append(g["adaptive"].to_numpy())

    obs_cat = np.concatenate(all_obs)
    pred_cat = np.concatenate(all_pred)
    pooled_rmse = float(np.sqrt(np.mean((pred_cat - obs_cat) ** 2)))

    diag = np.linspace(4.0, 18.5, 100)
    ax_a.fill_between(diag, diag - 1.0, diag + 1.0, color=C_NAVY, alpha=0.10, label="±1 °C error band", zorder=1)
    ax_a.plot(diag, diag, color="#566573", ls="--", lw=0.95, zorder=2)

    for lbl, xv, yv, col, mk, sz in scatter_groups:
        ax_a.scatter(xv, yv, s=sz, color=col, marker=mk, edgecolor="white", linewidths=0.55, alpha=0.92, label=lbl, zorder=4)

    ax_a.text(
        0.96, 0.05, f"N = {len(obs_cat)} levels\nRMSE = {pooled_rmse:.2f} °C",
        transform=ax_a.transAxes, ha="right", va="bottom",
        fontsize=6.6, fontweight="bold", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.26", fc="#F2F6FA", ec="#B8CBE0", alpha=0.95),
    )
    ax_a.set_xlim(4.0, 18.2)
    ax_a.set_ylim(4.0, 18.2)
    ax_a.set_xlabel("Independent Observed T (°C)")
    ax_a.set_ylabel("HydroObs-PINO Reconstructed T (°C)")
    ax_a.set_title("Independent Out-of-Sample Check", loc="left", fontsize=8.1, pad=7)
    ax_a.grid(True, linestyle=":", lw=0.48, color="#BFC9D2", alpha=0.75)
    ax_a.legend(loc="upper left", fontsize=5.6, frameon=True, framealpha=0.95, edgecolor="#D0D7DE", handletextpad=0.25, labelspacing=0.25)
    panel_tag(ax_a, "a", x=-0.18, y=1.05)

    # Helper for crisp open-circle + deep-navy curve + steel-blue ribbon vertical profiles
    def plot_profile_panel(ax, z, obs, pred, q10, q90, prior, title, subtitle_rmse, ylim, xlim, tag_letter, show_legend=False):
        ax.fill_betweenx(z, q10, q90, color=C_NAVY, alpha=0.16, label="10–90% daily window", zorder=1)
        ax.plot(prior, z, color="#8A96A3", ls="--", lw=1.25, label="Background prior", zorder=2)
        ax.plot(pred, z, color=C_NAVY, ls="-", lw=2.0, label="HydroObs-PINO mean", zorder=3)
        ax.scatter(
            obs, z, s=26, facecolor="white", edgecolor=C_INK,
            linewidths=0.95, zorder=5, label="Independent obs",
        )
        ax.set_ylim(ylim)
        ax.set_xlim(xlim)
        ax.set_xlabel("Temperature (°C)")
        ax.set_ylabel("Depth (m)")
        ax.set_title(f"{title}\n{subtitle_rmse}", loc="left", fontsize=7.6, pad=5, linespacing=1.18)
        ax.grid(True, linestyle=":", lw=0.48, color="#BFC9D2", alpha=0.75)
        if show_legend:
            ax.legend(loc="lower right", fontsize=5.8, frameon=True, framealpha=0.96, edgecolor="#D0D7DE", handletextpad=0.35, labelspacing=0.25)
        panel_tag(ax, tag_letter, x=-0.20, y=1.06)

    # ---- Panels b, c (Top-Mid, Top-Right): Qinghai Aug & Sep 2020 ----
    for col_idx, (m, m_lbl, tag_l) in enumerate([(8, "Qinghai Lake (Aug 2020)", "b"), (9, "Qinghai Lake (Sep 2020)", "c")], start=1):
        ax = fig.add_subplot(gs[0, col_idx])
        g = qh[qh["month"] == m]
        prof = g.groupby("depth_m")[["background_c", "adaptive", "figure_C"]].mean().reset_index().sort_values("depth_m")
        q10 = g.groupby("depth_m")["adaptive"].quantile(0.10).reindex(prof["depth_m"]).to_numpy()
        q90 = g.groupby("depth_m")["adaptive"].quantile(0.90).reindex(prof["depth_m"]).to_numpy()
        s_m = sc[sc["month"] == m].set_index("method")
        sub_txt = f"RMSE = {s_m.loc['adaptive', 'monthly_rmse_c']:.2f} °C (Prior {s_m.loc['background_c', 'monthly_rmse_c']:.2f})"
        plot_profile_panel(
            ax, prof["depth_m"].to_numpy(), prof["figure_C"].to_numpy(), prof["adaptive"].to_numpy(),
            q10, q90, prof["background_c"].to_numpy(),
            m_lbl, sub_txt, ylim=(15.6, -0.4), xlim=(9.5, 18.6), tag_letter=tag_l, show_legend=False,
        )

    # ---- Panel d (Bottom-Left): Qinghai Jul 2020 ----
    ax_d = fig.add_subplot(gs[1, 0])
    g7 = qh[qh["month"] == 7]
    prof7 = g7.groupby("depth_m")[["background_c", "adaptive", "figure_C"]].mean().reset_index().sort_values("depth_m")
    q10_7 = g7.groupby("depth_m")["adaptive"].quantile(0.10).reindex(prof7["depth_m"]).to_numpy()
    q90_7 = g7.groupby("depth_m")["adaptive"].quantile(0.90).reindex(prof7["depth_m"]).to_numpy()
    s7 = sc[sc["month"] == 7].set_index("method")
    plot_profile_panel(
        ax_d, prof7["depth_m"].to_numpy(), prof7["figure_C"].to_numpy(), prof7["adaptive"].to_numpy(),
        q10_7, q90_7, prof7["background_c"].to_numpy(),
        "Qinghai Lake (Jul 2020 · Cold Prior)",
        f"RMSE = {s7.loc['adaptive', 'monthly_rmse_c']:.2f} °C (Prior {s7.loc['background_c', 'monthly_rmse_c']:.2f})",
        ylim=(15.6, -0.4), xlim=(8.5, 17.8), tag_letter="d", show_legend=False,
    )

    # ---- Panels e, f (Bottom-Mid, Bottom-Right): Disjoint Paiku Co South 40 m & North 70 m ----
    paiku_panels = [
        ("south40m", "Disjoint Paiku South (40 m)", "e", (42.0, -1.5), (4.0, 14.2), False),
        ("north70m", "Disjoint Paiku North (70 m)", "f", (73.0, -2.0), (3.0, 14.8), True),
    ]
    for col_idx, (st, st_lbl, tag_l, ylim, xlim, show_leg) in enumerate(paiku_panels, start=1):
        ax = fig.add_subplot(gs[1, col_idx])
        gp = pk[pk["station"] == st]
        prof = gp.groupby("depth_m")[["observed_c", "prior", "adaptive"]].mean().reset_index().sort_values("depth_m")
        q10 = gp.groupby("depth_m")["adaptive"].quantile(0.10).reindex(prof["depth_m"]).to_numpy()
        q90 = gp.groupby("depth_m")["adaptive"].quantile(0.90).reindex(prof["depth_m"]).to_numpy()
        r_ad = float(pk_sc[(pk_sc["station"] == st) & (pk_sc["metric"] == "mse")]["adaptive"].iloc[0])
        r_pr = float(pk_sc[(pk_sc["station"] == st) & (pk_sc["metric"] == "mse")]["prior"].iloc[0])
        plot_profile_panel(
            ax, prof["depth_m"].to_numpy(), prof["observed_c"].to_numpy(), prof["adaptive"].to_numpy(),
            q10, q90, prof["prior"].to_numpy(),
            st_lbl, f"RMSE = {r_ad:.2f} °C (Prior {r_pr:.2f})",
            ylim=ylim, xlim=xlim, tag_letter=tag_l, show_legend=show_leg,
        )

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
    make_figS1_all11_test_scatters()
    print("All publication figures regenerated successfully!")


if __name__ == "__main__":
    main()
