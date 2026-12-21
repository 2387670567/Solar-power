from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from scipy.stats import binned_statistic, gaussian_kde, spearmanr


SOURCE = Path(r"C:\Users\Administrator\Documents\光伏发电\site_aggregated.csv")
OUT_DIR = Path(__file__).resolve().parent

REGION_LABELS = {
    "东北": "Northeast",
    "华北": "North",
    "西北": "Northwest",
    "华中": "Central",
    "华东": "East",
    "华南": "South",
    "西南": "Southwest",
}

YELLOW_RED = LinearSegmentedColormap.from_list(
    "yellow_red_reference",
    [
        "#FFFFCC",
        "#FFEDA0",
        "#FED976",
        "#FEB24C",
        "#FD8D3C",
        "#FC4E2A",
        "#E31A1C",
        "#B10026",
    ],
)

YELLOW_ORANGE_RED = LinearSegmentedColormap.from_list(
    "yellow_orange_red_reference",
    [
        "#FFF7A8",
        "#FDE07A",
        "#F7B733",
        "#EE8A35",
        "#D95F3B",
        "#B8323A",
    ],
)

INK = "#202A33"
BLUE_DARK = "#2F648F"
BLUE_LIGHT = "#B9D2E6"
RED_STRONG = "#A13A31"
NEUTRAL_DARK = "#4A4A4A"
NEUTRAL_LIGHT = "#E9ECEF"


def load_data() -> pd.DataFrame:
    before_count = len(pd.read_csv(SOURCE, usecols=["lon"]))
    frame = pd.read_csv(SOURCE)
    frame = frame[
        (frame["lon"] > 73)
        & (frame["lon"] < 136)
        & (frame["lat"] > 17)
        & (frame["lat"] < 55)
    ].copy()
    after_spatial = len(frame)
    required = [
        "mean_temp",
        "max_temp_abs",
        "mean_power_loss",
        "days_gt35",
        "region",
    ]
    frame = frame.dropna(subset=required).copy()
    after_count = len(frame)
    print(
        "QA counts: "
        f"before_count={before_count}, "
        f"after_spatial_filter={after_spatial}, "
        f"after_count={after_count}"
    )
    return frame


def median_trend(x, y, edges):
    medians, bin_edges, _ = binned_statistic(
        x,
        y,
        statistic="median",
        bins=edges,
    )
    q1, _, _ = binned_statistic(
        x,
        y,
        statistic=lambda values: np.quantile(values, 0.25),
        bins=edges,
    )
    q3, _, _ = binned_statistic(
        x,
        y,
        statistic=lambda values: np.quantile(values, 0.75),
        bins=edges,
    )
    counts, _, _ = binned_statistic(x, y, statistic="count", bins=edges)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    valid = (
        (counts >= 20)
        & np.isfinite(medians)
        & np.isfinite(q1)
        & np.isfinite(q3)
    )
    return centers[valid], medians[valid], q1[valid], q3[valid]


def add_panel_label(ax, label: str) -> None:
    ax.text(
        -0.105,
        1.035,
        label,
        transform=ax.transAxes,
        fontsize=9.8,
        fontweight="bold",
        ha="left",
        va="bottom",
        clip_on=False,
    )


def add_soft_grid(ax, axis: str = "y") -> None:
    ax.grid(
        axis=axis,
        color="#E6E9EC",
        linewidth=0.55,
        alpha=0.85,
        zorder=0,
    )
    ax.set_axisbelow(True)


def draw_relationship_panel(
    ax,
    x,
    y,
    color_values,
    x_label,
    title,
    rho,
    trend_edges,
    panel_label,
    cmap=YELLOW_RED,
):
    scatter = ax.scatter(
        x,
        y,
        c=color_values,
        cmap=cmap,
        s=2.1,
        alpha=0.35,
        edgecolors="none",
        rasterized=True,
        zorder=2,
    )
    trend_x, trend_y, trend_q1, trend_q3 = median_trend(x, y, trend_edges)
    ax.fill_between(
        trend_x,
        trend_q1,
        trend_q3,
        color="#F2D2B5",
        alpha=0.78,
        zorder=4,
    )
    ax.plot(
        trend_x,
        trend_y,
        color=INK,
        linewidth=1.75,
        marker="o",
        markersize=3.1,
        markeredgecolor="white",
        markeredgewidth=0.45,
        zorder=5,
    )
    ax.text(
        0.035,
        0.965,
        f"Spearman rho = {rho:.2f}\nn = {len(x):,}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.0,
        color="#3D4A56",
        bbox={
            "boxstyle": "round,pad=0.28,rounding_size=0.10",
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.86,
        },
        zorder=7,
    )
    ax.set_xlabel(x_label, fontsize=8.4, labelpad=3.0)
    ax.set_ylabel("Mean daily power loss (%)", fontsize=8.4, labelpad=3.0)
    ax.set_title(title, fontsize=9.2, fontweight="bold", pad=6)
    add_panel_label(ax, panel_label)
    return scatter


def add_colorbar(fig, scatter, ax, label: str):
    colorbar = fig.colorbar(scatter, ax=ax, fraction=0.045, pad=0.018)
    colorbar.ax.tick_params(labelsize=6.6, pad=1.8)
    colorbar.set_label(label, fontsize=7.0, labelpad=3.5)
    return colorbar


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 8.2,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "legend.frameon": False,
        }
    )

    frame = load_data()
    temperature = frame["max_temp_mean"].to_numpy()
    maximum_temperature = frame["max_temp_abs"].to_numpy()
    power_loss = frame["mean_power_loss"].to_numpy()
    heat_days = frame["days_gt35"].to_numpy()

    rho_temp = spearmanr(temperature, power_loss).statistic
    rho_max_temp = spearmanr(maximum_temperature, power_loss).statistic
    q1, median, q3 = np.quantile(power_loss, [0.25, 0.5, 0.75])
    temp_limits = np.quantile(temperature, [0.01, 0.99])
    max_temp_limits = np.quantile(maximum_temperature, [0.01, 0.99])

    fig = plt.figure(figsize=(7.2, 5.5))
    grid = fig.add_gridspec(
        2,
        2,
        left=0.085,
        right=0.975,
        top=0.950,
        bottom=0.125,
        wspace=0.36,
        hspace=0.47,
    )

    # a: daily maximum-temperature response with robust median trend and IQR
    ax_a = fig.add_subplot(grid[0, 0])
    scatter_a = draw_relationship_panel(
        ax_a,
        temperature,
        power_loss,
        temperature,
        "Mean daily maximum air temperature (degrees C)",
        "Maximum-temperature response",
        rho_temp,
        np.linspace(-2, 29, 18),
        "a",
    )
    scatter_a.set_clim(*temp_limits)
    add_colorbar(
        fig,
        scatter_a,
        ax_a,
        "Mean daily maximum air temperature (degrees C)",
    )

    # b: loss distribution, shown with histogram, KDE, median, and IQR
    ax_b = fig.add_subplot(grid[0, 1])
    add_soft_grid(ax_b)
    bins = np.linspace(0, 2.25, 55)
    ax_b.hist(
        power_loss,
        bins=bins,
        color=BLUE_LIGHT,
        edgecolor="white",
        linewidth=0.35,
        zorder=2,
    )
    kde = gaussian_kde(power_loss)
    x_grid = np.linspace(0, 2.2, 400)
    bin_width = bins[1] - bins[0]
    ax_b.plot(
        x_grid,
        kde(x_grid) * len(power_loss) * bin_width,
        color=BLUE_DARK,
        linewidth=1.9,
        zorder=4,
    )
    ax_b.axvspan(q1, q3, color="#DCEAF5", alpha=0.55, zorder=0)
    ax_b.axvline(
        median,
        color=RED_STRONG,
        linewidth=1.4,
        linestyle=(0, (4, 2)),
        zorder=5,
    )
    ax_b.text(
        0.97,
        0.95,
        f"Median {median:.2f}%\nIQR {q1:.2f}-{q3:.2f}%",
        transform=ax_b.transAxes,
        ha="right",
        va="top",
        fontsize=7.0,
        color="#3D4A56",
    )
    ax_b.set_xlim(0, 2.25)
    ax_b.set_xlabel("Mean daily power loss (%)", fontsize=8.4, labelpad=3.0)
    ax_b.set_ylabel("Number of sites", fontsize=8.4, labelpad=3.0)
    ax_b.set_title("Loss distribution", fontsize=9.2, fontweight="bold", pad=6)
    add_panel_label(ax_b, "b")

    # c: regional distributions with every observation visible
    ax_c = fig.add_subplot(grid[1, 0])
    add_soft_grid(ax_c)
    regional_stats = (
        frame.groupby("region")["mean_power_loss"]
        .agg(["count", "median"])
        .sort_values("median")
    )
    ordered_regions = regional_stats.index.tolist()
    values = [
        frame.loc[frame["region"] == region, "mean_power_loss"].values
        for region in ordered_regions
    ]
    positions = np.arange(len(ordered_regions))
    point_colors = [
        "#E6A39A",
        "#C8C6C4",
        "#B8D2B8",
        "#A9C7DD",
        "#E5C2A5",
        "#D5B8C9",
        "#B9C4CF",
    ]
    ax_c.axhspan(
        q1,
        q3,
        color=NEUTRAL_LIGHT,
        alpha=0.75,
        zorder=0,
    )
    for position, sample, color in zip(positions, values, point_colors):
        jitter = 0.15 * np.sin(np.arange(len(sample)) * 1.61803398875)
        ax_c.scatter(
            position + jitter,
            sample,
            s=1.25,
            color=color,
            alpha=0.32,
            linewidths=0,
            rasterized=True,
            zorder=1,
        )
    boxplot = ax_c.boxplot(
        values,
        positions=positions,
        orientation="vertical",
        widths=0.52,
        patch_artist=True,
        showfliers=False,
        boxprops={
            "facecolor": "#F1C0B6",
            "edgecolor": NEUTRAL_DARK,
            "linewidth": 0.9,
        },
        whiskerprops={"color": NEUTRAL_DARK, "linewidth": 0.85},
        capprops={"color": NEUTRAL_DARK, "linewidth": 0.85},
        medianprops={"color": RED_STRONG, "linewidth": 1.7},
    )
    for patch, color in zip(boxplot["boxes"], point_colors):
        patch.set_facecolor(to_rgba(color, 0.78))
        patch.set_edgecolor(NEUTRAL_DARK)
        patch.set_alpha(1.0)
    labels = [REGION_LABELS[region] for region in ordered_regions]
    ax_c.set_xticks(positions)
    ax_c.set_xticklabels(
        labels,
        rotation=45,
        ha="right",
        va="top",
        fontsize=7.0,
        rotation_mode="anchor",
    )
    ax_c.set_ylim(-0.1, 2.4)
    ax_c.set_yticks(np.arange(-0.1, 2.4 + 1e-9, 0.5))
    ax_c.set_ylabel("Mean daily power loss (%)", fontsize=8.4, labelpad=3.0)
    ax_c.set_title(
        "Regional differences",
        fontsize=9.2,
        fontweight="bold",
        pad=6,
    )
    for position, region in zip(positions, ordered_regions):
        value = regional_stats.loc[region, "median"]
        ax_c.text(
            position,
            min(value + 0.07, 2.18),
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=6.8,
            color="#3A4A57",
        )
    add_panel_label(ax_c, "c")

    # d: maximum-temperature-colored extreme-heat response
    ax_d = fig.add_subplot(grid[1, 1])
    scatter_d = draw_relationship_panel(
        ax_d,
        heat_days,
        power_loss,
        maximum_temperature,
        "Days with Tmax >35 degrees C (days/year)",
        "Extreme-heat response",
        rho_max_temp,
        np.array([0, 1, 5, 10, 15, 20, 30, 40, 60, 100, 231]),
        "d",
        YELLOW_ORANGE_RED,
    )
    scatter_d.set_clim(*max_temp_limits)
    ax_d.set_xlim(-2, 112)
    add_colorbar(
        fig,
        scatter_d,
        ax_d,
        "Maximum air temperature (degrees C)",
    )

    base = OUT_DIR / "Figure3_Power_Loss_Analysis_MaxTemp_NatureStyle_v1"
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.12)
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.12)
    fig.savefig(
        base.with_suffix(".png"),
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.12,
    )
    fig.savefig(
        base.with_suffix(".tiff"),
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.12,
    )
    plt.close(fig)

    for suffix in (".svg", ".pdf", ".png", ".tiff"):
        print(base.with_suffix(suffix))


if __name__ == "__main__":
    main()
