from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch


SOURCE = Path(r"C:\Users\Administrator\Documents\光伏发电\region_agg.csv")
OUT_DIR = Path(__file__).resolve().parent

REGION_ORDER = ["华北", "东北", "华东", "华南", "西南", "西北", "华中"]

REGION_SHORT = {
    "华北": "N",
    "东北": "NE",
    "华东": "E",
    "华南": "S",
    "西南": "SW",
    "西北": "NW",
    "华中": "C",
}

REGION_FULL = {
    "华北": "North China",
    "东北": "Northeast",
    "华东": "East China",
    "华南": "South China",
    "西南": "Southwest",
    "西北": "Northwest",
    "华中": "Central China",
}

REGION_COLORS = {
    "华北": "#3B6FB6",
    "东北": "#E39A57",
    "华东": "#63A66B",
    "华南": "#C75B5B",
    "西南": "#8A7BC8",
    "西北": "#A8845B",
    "华中": "#D98FBF",
}

METRICS = [
    ("n_sites", "Number of sites"),
    ("sand_days", "Sand days"),
    ("heavy_rain_days", "Heavy-rain days"),
    ("heatwave_days", "Heatwave days"),
]

INK = "#28313A"
MUTED = "#66717C"
GRID = "#DDE2E6"


def load_region_data() -> pd.DataFrame:
    before_count = len(pd.read_csv(SOURCE, usecols=["region"]))
    frame = pd.read_csv(SOURCE)
    required = ["region"] + [column for column, _ in METRICS]
    frame = frame.dropna(subset=required).copy()
    after_count = len(frame)
    frame = frame.set_index("region").reindex(REGION_ORDER)
    if frame.isna().any().any():
        missing = frame.index[frame.isna().any(axis=1)].tolist()
        raise ValueError(f"Missing regional data for: {missing}")
    print(
        f"QA counts: before_count={before_count}, "
        f"after_count={after_count}, plotted_regions={len(frame)}"
    )
    return frame


def nice_scale(max_value: float, target_intervals: int = 4):
    eps = 1e-9
    raw = max(max_value / target_intervals, eps)
    magnitude = 10 ** np.floor(np.log10(raw))
    step = magnitude
    for multiplier in (1, 2, 2.5, 5, 10):
        step = multiplier * magnitude
        if max_value / step <= target_intervals + 1:
            break
    top = np.ceil(max_value / step) * step
    if top < max_value * 1.25:
        top += step
    ticks = np.arange(0, top + step, step)
    return float(top), ticks


def format_tick(value: float) -> str:
    if value == 0:
        return "0"
    if abs(value) >= 1000:
        return f"{value / 1000:g}k"
    return f"{value:g}"


def label_alignment(angle: float):
    degrees = np.degrees(angle) % 360
    if degrees < 20 or degrees > 340:
        return "center", "bottom"
    if degrees < 160:
        return "left", "center"
    if degrees < 200:
        return "center", "top"
    return "right", "center"


def draw_rose_panel(ax, values, title: str, panel_label: str) -> None:
    values = np.asarray(values, dtype=float)
    angles = np.linspace(0, 2 * np.pi, len(REGION_ORDER), endpoint=False)
    width = 2 * np.pi / len(REGION_ORDER)
    axis_max, ticks = nice_scale(values.max())

    label_radius = axis_max * 0.80

    for angle, region, value in zip(angles, REGION_ORDER, values):
        color = REGION_COLORS[region]
        ax.bar(
            angle,
            axis_max,
            width=width * 0.88,
            color=color,
            alpha=0.10,
            edgecolor="none",
            zorder=0,
        )
        if value > 0:
            ax.plot(
                [angle, angle],
                [0, value],
                color=color,
                linewidth=1.7,
                solid_capstyle="round",
                zorder=2,
            )
            ax.scatter(
                [angle],
                [value],
                s=24,
                color=color,
                edgecolor="white",
                linewidth=0.6,
                zorder=3,
            )
            label_color = INK
            label_size = 6.8
        else:
            label_color = MUTED
            label_size = 6.6

        horizontal, vertical = label_alignment(angle)
        ax.annotate(
            f"{value:,.0f}",
            xy=(angle, value),
            xytext=(angle, label_radius),
            textcoords="data",
            ha=horizontal,
            va=vertical,
            fontsize=label_size,
            color=label_color,
            arrowprops={
                "arrowstyle": "-",
                "color": color,
                "linewidth": 0.55,
                "alpha": 0.55,
                "shrinkA": 0,
                "shrinkB": 2,
            },
            bbox={
                "boxstyle": "round,pad=0.10",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.78,
            },
            zorder=5,
            annotation_clip=False,
        )

    ax.scatter(
        [0],
        [0],
        s=34,
        color="white",
        edgecolor="#B8BEC4",
        linewidth=0.6,
        zorder=4,
    )
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_xticks(angles)
    ax.set_xticklabels(
        [REGION_SHORT[region] for region in REGION_ORDER],
        fontsize=7.5,
    )
    ax.tick_params(axis="x", pad=5)
    ax.set_ylim(0, axis_max)
    ax.set_yticks(ticks)
    ax.set_yticklabels([])
    ax.grid(color=GRID, linewidth=0.6, alpha=0.95)
    ax.set_axisbelow(True)
    ax.spines["polar"].set_color("#C7CCD1")
    ax.spines["polar"].set_linewidth(0.65)
    ax.set_title(
        f"{title}  (0-{format_tick(axis_max)})",
        fontsize=10.0,
        fontweight="bold",
        pad=13,
    )
    ax.text(
        -0.07,
        1.02,
        panel_label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=12.0,
        fontweight="bold",
        color=INK,
        clip_on=False,
    )


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 9.0,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.7,
            "legend.frameon": False,
        }
    )

    frame = load_region_data()
    fig = plt.figure(figsize=(7.2, 7.4))
    grid = fig.add_gridspec(
        2,
        2,
        left=0.055,
        right=0.985,
        top=0.880,
        bottom=0.160,
        wspace=0.20,
        hspace=0.50,
    )

    for index, (column, title) in enumerate(METRICS):
        ax = fig.add_subplot(grid[index // 2, index % 2], projection="polar")
        draw_rose_panel(
            ax,
            frame[column].to_numpy(),
            title,
            chr(ord("a") + index),
        )

    fig.suptitle(
        "Regional climate hazard exposure",
        fontsize=11.8,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.075,
        "Radial scales differ by panel; values are regional totals.",
        ha="center",
        va="bottom",
        fontsize=7.0,
        color=MUTED,
    )

    legend_handles = [
        Patch(
            facecolor=REGION_COLORS[region],
            edgecolor="white",
            label=REGION_FULL[region],
        )
        for region in REGION_ORDER
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.010),
        fontsize=7.0,
        handlelength=1.2,
        columnspacing=1.2,
    )

    base = OUT_DIR / "CNS_Gradient_Rose_Chart_NatureStyle_v3"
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
