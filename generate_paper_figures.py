# -*- coding: utf-8 -*-
"""
Generates publication-grade vector PDF and 300-DPI PNG figures (Figures 2 & 3)
for the manuscript directly from:
  - ./tables_csv/Table5_Panel_20_Assets_Fixed_D5_SAC.csv
  - ./tables_csv/Table7_WalkForward_2020_2024_SAC.csv

All cross-sectional means, win counts, compounded Walk-Forward returns, and
paired one-sided Wilcoxon signed-rank p-values are computed dynamically from
the CSV tables; Panel (c) of Figure 3 plots the 5-seed execution-inertia sweep
reported in Table 7 (Panel B) by ordinal_sac_trading_system.py (--option 3).
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mtick


# Publication-grade global styling calibrated for portrait elsarticle (3p)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.8,
    "axes.edgecolor": "#333333",
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "text.color": "#1A1A1A",
    "axes.labelcolor": "#1A1A1A",
    "axes.titlesize": 9.8,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
    "legend.fontsize": 8.0,
})

# Consistent palette matching Figure 1 (TikZ)
C_ORD  = "#1B4F9C"   # Deep Royal/Navy Blue (Proposed SAC + Ordinal D=5)
C_RAW  = "#8E9AA8"   # Cool Slate Gray (SAC + Raw Prices)
C_TECH = "#D97724"   # Muted Burnt Amber (SAC + Technical Indicators)
C_BH   = "#222222"   # Charcoal (Buy & Hold diamond markers)
C_DD   = "#B83B3B"   # Brick Red (Maximum Drawdown)
C_EQ   = "#0E7C66"   # Teal/Emerald (Compounded Equity & Sortino)

# Exact 2022 Buy & Hold fallback map (used only if CSV omits a B&H column)
BH_2022_FALLBACK = {
    "TSLA": -63.15, "XOM": 40.44, "SPY": -12.93, "JPM": -3.74, "JNJ": 2.08,
    "IWM": -15.12, "XLV": 1.41, "MSFT": -21.96, "XLRE": -20.02, "XLK": -20.23,
    "XLU": 0.10, "XLE": 20.89, "GOOGL": -37.73, "UNH": 5.03, "EEM": -15.31,
    "XLI": -3.19, "GLD": -6.58, "PG": 1.25, "META": -50.08, "QQQ": -24.35,
}


def _sig_stars(p_val):
    if p_val < 0.001:
        return "***"
    if p_val < 0.01:
        return "**"
    if p_val < 0.05:
        return "*"
    return ""


def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, linestyle=":", linewidth=0.65, color="#B8B8B8", alpha=0.8)
    ax.set_axisbelow(True)
    ax.axhline(0.0, color="#333333", linewidth=0.8, zorder=2)


def _resolve_bh_series(df_t5):
    for col in ["BuyHold_PnL_Pct", "BH_PnL_Pct", "Buy_Hold_PnL_Pct", "BH_Pct"]:
        if col in df_t5.columns:
            return df_t5[col].astype(float).values
    return np.array([BH_2022_FALLBACK[a] for a in df_t5["Asset"]], dtype=float)


def generate_all_figures(base_dir="./ordinal-sac-trading"):
    csv_dir = os.path.join(base_dir, "tables_csv")
    fig_dir = os.path.join(base_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    df_t5 = pd.read_csv(os.path.join(csv_dir, "Table5_Panel_20_Assets_Fixed_D5_SAC.csv"))
    df_wf = pd.read_csv(os.path.join(csv_dir, "Table7_WalkForward_2020_2024_SAC.csv"))

    # Filter out any trailing summary rows if present in exported CSVs
    df_t5 = df_t5[~df_t5["Asset"].astype(str).str.contains(
        "Mean|Median|Average|Summary", case=False, na=False
    )].copy()
    first_wf_col = df_wf.columns[0]
    df_wf = df_wf[~df_wf[first_wf_col].astype(str).str.contains(
        "Mean|Median|Summary|Total|4-Year", case=False, na=False
    )].copy().reset_index(drop=True)

    # Sort descending by SAC + Ordinal D=5 Net PnL (exact match with Table 5)
    df_t5 = df_t5.sort_values("SAC_Ordinal_D5_PnL_Pct", ascending=False).reset_index(drop=True)

    assets   = df_t5["Asset"].tolist()
    n_assets = len(assets)
    bh_pnl   = _resolve_bh_series(df_t5)

    ord_pnl  = df_t5["SAC_Ordinal_D5_PnL_Pct"].astype(float).values
    raw_pnl  = df_t5["SAC_Raw_PnL_Pct"].astype(float).values
    tech_pnl = df_t5["SAC_Tech_PnL_Pct"].astype(float).values

    ord_sh   = df_t5["SAC_Ordinal_D5_Sharpe"].astype(float).values
    raw_sh   = df_t5["SAC_Raw_Sharpe"].astype(float).values
    tech_sh  = df_t5["SAC_Tech_Sharpe"].astype(float).values

    ord_dd   = df_t5["SAC_Ordinal_D5_MaxDD_Pct"].astype(float).values
    raw_dd   = df_t5["SAC_Raw_MaxDD_Pct"].astype(float).values
    tech_dd  = df_t5["SAC_Tech_MaxDD_Pct"].astype(float).values

    # Dynamic statistical verification (eliminates hardcoded stale labels)
    n_pos_ord = int(np.sum(ord_pnl > 0.0))
    pct_pos   = int(round(100.0 * n_pos_ord / n_assets))

    p_sh_raw  = float(wilcoxon(ord_sh, raw_sh, alternative="greater").pvalue)
    p_sh_tech = float(wilcoxon(ord_sh, tech_sh, alternative="greater").pvalue)
    p_dd_raw  = float(wilcoxon(ord_dd, raw_dd, alternative="greater").pvalue)
    p_dd_tech = float(wilcoxon(ord_dd, tech_dd, alternative="greater").pvalue)

    wins_dd_raw  = int(np.sum(ord_dd > raw_dd))
    wins_dd_tech = int(np.sum(ord_dd > tech_dd))

    # ==========================================================================
    # FIGURE 2: 20-ASSET CROSS-SECTIONAL BENCHMARK (3x1 STACKED, SHARED X-AXIS)
    # ==========================================================================
    x = np.arange(n_assets)
    w = 0.27

    fig2, axes = plt.subplots(
        3, 1, figsize=(7.4, 7.7), sharex=True,
        gridspec_kw={"height_ratios": [1.15, 1.0, 1.08], "hspace": 0.25}
    )

    # Panel (a): Net Cumulative Return (%)
    ax = axes[0]
    _style_ax(ax)
    ax.bar(x - w, raw_pnl,  width=w, color=C_RAW,  edgecolor="white", linewidth=0.35,
           label=r"SAC + Raw ($\mathbb{R}^{61}$)", zorder=3)
    ax.bar(x,     tech_pnl, width=w, color=C_TECH, edgecolor="white", linewidth=0.35,
           label=r"SAC + Tech ($\mathbb{R}^{5}$)", zorder=3)
    ax.bar(x + w, ord_pnl,  width=w, color=C_ORD,  edgecolor="white", linewidth=0.35,
           label=r"SAC + Ordinal ($D=5, \mathbb{R}^{4}$)", zorder=4)
    ax.scatter(x, bh_pnl, marker="D", s=22, facecolor="#FFFFFF", edgecolor=C_BH,
               linewidth=1.1, label="Buy & Hold (2022)", zorder=6)

    ax.axhline(ord_pnl.mean(), color=C_ORD, linestyle="--", linewidth=1.1, zorder=5)
    split_x = n_pos_ord - 0.5
    ax.axvline(split_x, color="#555555", linestyle=":", linewidth=0.95, zorder=2)

    ax.text(
        split_x - 0.25, 25.5,
        f"\u2190 {n_pos_ord}/{n_assets} Profitable ({pct_pos}%)",
        ha="right", va="center", fontsize=7.7, fontweight="bold", color=C_ORD,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.85)
    )
    ax.text(
        0.99, 0.95,
        f"Ordinal Mean: {ord_pnl.mean():+.2f}%   |   Raw: {raw_pnl.mean():+.2f}%   |   "
        f"Tech: {tech_pnl.mean():+.2f}%   |   B&H: {bh_pnl.mean():+.2f}%",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#F4F7FB", edgecolor="#B8C8DF", linewidth=0.7)
    )
    ax.set_ylabel("Net Return (%)")
    ax.set_title("(a) Net Cumulative Return (%) — 2022 Out-of-Sample ($\\kappa = 5$ bps)",
                 loc="left", fontweight="bold", pad=6)
    ax.set_ylim(-69, 52)
    ax.set_yticks([-60, -40, -20, 0, 20, 40])
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))

    # Panel (b): Annualized Net Sharpe Ratio
    ax = axes[1]
    _style_ax(ax)
    ax.bar(x - w, raw_sh,  width=w, color=C_RAW,  edgecolor="white", linewidth=0.35, zorder=3)
    ax.bar(x,     tech_sh, width=w, color=C_TECH, edgecolor="white", linewidth=0.35, zorder=3)
    ax.bar(x + w, ord_sh,  width=w, color=C_ORD,  edgecolor="white", linewidth=0.35, zorder=4)
    ax.axhline(ord_sh.mean(), color=C_ORD, linestyle="--", linewidth=1.1, zorder=5)
    ax.axvline(split_x, color="#555555", linestyle=":", linewidth=0.95, zorder=2)

    ax.text(
        0.99, 0.94,
        f"Ordinal Mean: {ord_sh.mean():+.2f}   |   "
        f"Wilcoxon: p = {p_sh_raw:.5f}{_sig_stars(p_sh_raw)} (vs. Raw), "
        f"p = {p_sh_tech:.5f}{_sig_stars(p_sh_tech)} (vs. Tech)",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#F4F7FB", edgecolor="#B8C8DF", linewidth=0.7)
    )
    ax.set_ylabel("Net Sharpe Ratio")
    ax.set_title("(b) Annualized Net Sharpe Ratio", loc="left", fontweight="bold", pad=6)
    ax.set_ylim(-2.95, 2.35)
    ax.set_yticks([-2, -1, 0, 1, 2])

    # Panel (c): Tail-Risk Maximum Drawdown (%)
    ax = axes[2]
    _style_ax(ax)
    ax.bar(x - w, raw_dd,  width=w, color=C_RAW,  edgecolor="white", linewidth=0.35, zorder=3)
    ax.bar(x,     tech_dd, width=w, color=C_TECH, edgecolor="white", linewidth=0.35, zorder=3)
    ax.bar(x + w, ord_dd,  width=w, color=C_ORD,  edgecolor="white", linewidth=0.35, zorder=4)
    ax.axhline(ord_dd.mean(), color=C_ORD, linestyle="--", linewidth=1.1, zorder=5)
    ax.axvline(split_x, color="#555555", linestyle=":", linewidth=0.95, zorder=2)

    ax.text(
        0.50, 0.03,
        f"Ordinal Mean MaxDD: {ord_dd.mean():.2f}%   |   "
        f"Beats Raw: {wins_dd_raw}/{n_assets} (p = {p_dd_raw:.6f}{_sig_stars(p_dd_raw)})   |   "
        f"Beats Tech: {wins_dd_tech}/{n_assets} (p = {p_dd_tech:.6f}{_sig_stars(p_dd_tech)})",
        transform=ax.transAxes, ha="center", va="bottom", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#F4F7FB", edgecolor="#B8C8DF", linewidth=0.7)
    )
    ax.set_ylabel("Max Drawdown (%)")
    ax.set_title("(c) Tail-Risk Maximum Drawdown (%)", loc="left", fontweight="bold", pad=6)
    ax.set_ylim(-59, 3)
    ax.set_yticks([-50, -40, -30, -20, -10, 0])
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))

    ax.set_xticks(x)
    ax.set_xticklabels(assets, rotation=38, ha="right", fontweight="bold", fontsize=8.4)
    ax.set_xlim(-0.7, n_assets - 0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig2.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.51, 0.992),
                ncol=4, frameon=False, handletextpad=0.45, columnspacing=1.05, fontsize=8.2)
    fig2.subplots_adjust(left=0.095, right=0.985, top=0.925, bottom=0.085)

    fig2_pdf = os.path.join(fig_dir, "paper1_panel_20_assets.pdf")
    fig2_png = os.path.join(fig_dir, "paper1_panel_20_assets.png")
    fig2.savefig(fig2_pdf, dpi=300)
    fig2.savefig(fig2_png, dpi=300)
    plt.close(fig2)

    # ==========================================================================
    # FIGURE 3: WALK-FORWARD (2021-2024) + INERTIA SENSITIVITY (2 TOP + 1 BOTTOM)
    # ==========================================================================
    wf_years   = ["2021\nPost-COVID\nBull", "2022\nTightening\nBear",
                  "2023\nAI-Led\nRecovery", "2024\nSecular\nBull"]
    wf_pnl     = df_wf["SAC_Ordinal_D5_Net_PnL_Pct"].astype(float).values
    wf_dd      = df_wf["SAC_Ordinal_D5_MaxDD_Pct"].astype(float).values
    wf_comp    = (np.cumprod(1.0 + wf_pnl / 100.0) - 1.0) * 100.0
    wf_sharpe  = df_wf["SAC_Ordinal_D5_Sharpe"].astype(float).values
    wf_sortino = df_wf["SAC_Ordinal_D5_Sortino"].astype(float).values

    # Table 7 Panel B (5-Seed Execution Inertia Sensitivity on SPY 2022, kappa = 5 bps)
    alphas        = [r"$\alpha_{\mathrm{exec}} = 0.30$" + "\n(Gradual)",
                     r"$\alpha_{\mathrm{exec}} = 0.50$" + "\n(Intermediate)",
                     r"$\alpha_{\mathrm{exec}} = 1.00$" + "\n(Unbuffered)"]
    sens_pos_ord  = np.array([100.0, 100.0, 40.0])
    sens_pos_raw  = np.array([60.0, 60.0, 60.0])
    sens_pos_tech = np.array([20.0, 20.0, 60.0])
    sens_cnt_ord  = ["5/5", "5/5", "2/5"]
    sens_cnt_raw  = ["3/5", "3/5", "3/5"]
    sens_cnt_tech = ["1/5", "1/5", "3/5"]
    sens_med_ord  = ["+7.25%", "+12.01%", "-1.31%"]
    sens_med_raw  = ["+2.10%", "+1.50%", "+3.82%"]
    sens_med_tech = ["-3.21%", "-3.82%", "+5.07%"]

    fig3 = plt.figure(figsize=(7.6, 6.1))
    gs_top = gridspec.GridSpec(1, 2, left=0.088, right=0.985, top=0.935, bottom=0.555, wspace=0.29)
    gs_bot = gridspec.GridSpec(1, 1, left=0.125, right=0.935, top=0.410, bottom=0.085)

    # Panel (a): Top-Left
    ax1 = fig3.add_subplot(gs_top[0, 0])
    _style_ax(ax1)
    x_wf = np.arange(len(wf_years))
    bw = 0.34

    ax1.bar(x_wf - bw / 2, wf_pnl, width=bw, color=C_ORD, edgecolor="white",
            linewidth=0.4, label="Annual Net PnL", zorder=3)
    ax1.bar(x_wf + bw / 2, wf_dd,  width=bw, color=C_DD,  edgecolor="white",
            linewidth=0.4, label="Annual MaxDD", zorder=3)
    ax1.plot(x_wf, wf_comp, color=C_EQ, marker="o", markersize=5.4, linewidth=1.85,
             markerfacecolor="white", markeredgewidth=1.6, label="Compounded Equity", zorder=5)

    for i in range(len(wf_years)):
        if i > 0:
            ax1.text(x_wf[i] - bw / 2, wf_pnl[i] + 0.55, f"{wf_pnl[i]:+.2f}%",
                     ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_ORD, zorder=6)
        ax1.text(x_wf[i] + bw / 2, wf_dd[i] - 0.65, f"{wf_dd[i]:.2f}%",
                 ha="center", va="top", fontsize=7.0, fontweight="bold", color=C_DD, zorder=6)
        y_off = 1.15 if i > 0 else 1.25
        ax1.text(x_wf[i], wf_comp[i] + y_off, f"{wf_comp[i]:+.2f}%",
                 ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_EQ, zorder=6)

    ax1.set_xticks(x_wf)
    ax1.set_xticklabels(wf_years, fontsize=7.5)
    ax1.set_ylabel("Return / Drawdown (%)")
    ax1.set_title("(a) Walk-Forward Return, MaxDD & Equity", loc="left", fontweight="bold", pad=6)
    ax1.set_ylim(-11.4, 22.0)
    ax1.set_yticks([-10, -5, 0, 5, 10, 15, 20])
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax1.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#D8D8D8",
               framealpha=0.94, fontsize=7.2, handlelength=1.4, borderpad=0.32)

    # Panel (b): Top-Right
    ax2 = fig3.add_subplot(gs_top[0, 1])
    _style_ax(ax2)
    ax2.bar(x_wf - bw / 2, wf_sharpe,  width=bw, color=C_ORD, edgecolor="white", linewidth=0.4,
            label=f"Net Sharpe (Mean: {wf_sharpe.mean():+.2f})", zorder=3)
    ax2.bar(x_wf + bw / 2, wf_sortino, width=bw, color=C_EQ,  edgecolor="white", linewidth=0.4,
            label=f"Net Sortino (Mean: {wf_sortino.mean():+.2f})", zorder=3)

    ax2.axhline(wf_sharpe.mean(),  color=C_ORD, linestyle="--", linewidth=1.0, zorder=4)
    ax2.axhline(wf_sortino.mean(), color=C_EQ,  linestyle=":",  linewidth=1.1, zorder=4)

    halo = dict(boxstyle="square,pad=0.06", facecolor="white", edgecolor="none", alpha=0.88)
    for i in range(len(wf_years)):
        ax2.text(x_wf[i] - bw / 2, wf_sharpe[i] + 0.06,  f"{wf_sharpe[i]:.2f}",
                 ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_ORD, bbox=halo, zorder=6)
        ax2.text(x_wf[i] + bw / 2, wf_sortino[i] + 0.06, f"{wf_sortino[i]:.2f}",
                 ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_EQ, bbox=halo, zorder=6)

    ax2.set_xticks(x_wf)
    ax2.set_xticklabels(wf_years, fontsize=7.5)
    ax2.set_ylabel("Annualized Ratio")
    ax2.set_title("(b) Walk-Forward Risk-Adjusted Ratios", loc="left", fontweight="bold", pad=6)
    ax2.set_ylim(0.0, 2.75)
    ax2.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    ax2.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#D8D8D8",
               framealpha=0.94, fontsize=7.2, handlelength=1.4, borderpad=0.32)

    # Panel (c): Bottom Centered (generous inter-bar spacing for dual-line labels)
    ax3 = fig3.add_subplot(gs_bot[0, 0])
    _style_ax(ax3)
    x_s = np.arange(3) * 1.55
    sw = 0.28
    gap = 0.41

    ax3.bar(x_s - gap, sens_pos_ord,  width=sw, color=C_ORD,  edgecolor="white", linewidth=0.45,
            label=r"SAC + Ordinal ($D=5, \mathbb{R}^{4}$)", zorder=4)
    ax3.bar(x_s,       sens_pos_raw,  width=sw, color=C_RAW,  edgecolor="white", linewidth=0.45,
            label=r"SAC + Raw ($\mathbb{R}^{61}$)", zorder=3)
    ax3.bar(x_s + gap, sens_pos_tech, width=sw, color=C_TECH, edgecolor="white", linewidth=0.45,
            label=r"SAC + Tech ($\mathbb{R}^{5}$)", zorder=3)

    for i in range(3):
        ax3.text(x_s[i] - gap, sens_pos_ord[i] + 2.6,  f"{sens_cnt_ord[i]}\n({sens_med_ord[i]})",
                 ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_ORD)
        ax3.text(x_s[i],       sens_pos_raw[i] + 2.6,  f"{sens_cnt_raw[i]}\n({sens_med_raw[i]})",
                 ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#4A5568")
        ax3.text(x_s[i] + gap, sens_pos_tech[i] + 2.6, f"{sens_cnt_tech[i]}\n({sens_med_tech[i]})",
                 ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#A85210")

    ax3.set_xticks(x_s)
    ax3.set_xticklabels(alphas, fontsize=8.2, fontweight="bold")
    ax3.set_xlim(x_s[0] - 0.72, x_s[-1] + 0.72)
    ax3.set_ylabel("Positive Seeds (%)")
    ax3.set_title("(c) Execution Inertia Sensitivity on SPY (5 Seeds, 2022, $\\kappa = 5$ bps)",
                  loc="center", fontweight="bold", pad=6)
    ax3.set_ylim(0, 146)
    ax3.set_yticks([0, 20, 40, 60, 80, 100])
    ax3.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax3.legend(loc="upper center", ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor="#D8D8D8",
               framealpha=0.94, fontsize=7.4, columnspacing=1.0, handlelength=1.3, borderpad=0.30)

    fig3_pdf = os.path.join(fig_dir, "paper1_walkforward_2020_2024.pdf")
    fig3_png = os.path.join(fig_dir, "paper1_walkforward_2020_2024.png")
    fig3.savefig(fig3_pdf, dpi=300)
    fig3.savefig(fig3_png, dpi=300)
    plt.close(fig3)

    print("Audit summary:")
    print(f"  Fig 2 -> Ordinal Mean PnL={ord_pnl.mean():+.2f}%, Sharpe={ord_sh.mean():+.2f}, MaxDD={ord_dd.mean():.2f}%")
    print(f"  Fig 2 -> Wilcoxon Sharpe p={p_sh_raw:.5f} (Raw) / {p_sh_tech:.5f} (Tech); MaxDD wins={wins_dd_raw}/20 & {wins_dd_tech}/20")
    print(f"  Fig 3 -> WF Compounded={np.round(wf_comp, 2).tolist()}, Mean Sharpe={wf_sharpe.mean():+.2f}, Mean Sortino={wf_sortino.mean():+.2f}")
    print(f"Saved vector PDFs and 300-DPI PNGs in: {fig_dir}")


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    generate_all_figures(script_dir)
