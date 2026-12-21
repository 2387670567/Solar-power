from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MultipleLocator


SOURCE = Path(r"E:\光伏-储能-电力\PV\标准.xlsx")
OUT_DIR = Path(__file__).resolve().parent

LABELS = ("Solar PV", "Wind", "Hydro", "Battery Storage", "Bioenergy/Others")
COLORS = {
    "Solar PV": "#E1B341",
    "Wind": "#2F6DAE",
    "Hydro": "#4C9A9A",
    "Battery Storage": "#8B79B0",
    "Bioenergy/Others": "#C86B5A",
}
SCENARIOS = ("CPS", "STEPS", "NZE")
REGIONS = ("Global", "China")
PANEL_LABELS = {
    "Global": ("a", "b", "c"),
    "China": ("d", "e", "f"),
}


def cagr(start: float, end: float, years: int) -> float:
    if start <= 0 or end <= 0:
        return 0.0
    return ((end / start) ** (1.0 / years) - 1.0) * 100.0


def read_frame(region: str, scenario: str) -> pd.DataFrame:
    frame = pd.read_excel(SOURCE, sheet_name=f"{region} {scenario}")
    frame["Bioenergy/Others"] = frame["Bioenergy"] if region == "Global" else 0.0
    return frame


def period_cagr(frame: pd.DataFrame, column: str) -> tuple[float, float]:
    values = frame.set_index("Year")[column]
    early = cagr(float(values.loc[2020]), float(values.loc[2030]), 10)
    late = cagr(float(values.loc[2030]), float(values.loc[2050]), 20)
    return early, late


def add_cagr_note(ax, frame: pd.DataFrame) -> None:
    solar_early, solar_late = period_cagr(frame, "Solar PV")
    wind_early, wind_late = period_cagr(frame, "Wind")
    hydro_early, hydro_late = period_cagr(frame, "Hydro")
    storage_early, storage_late = period_cagr(frame, "Battery Storage")
    bio_early, bio_late = period_cagr(frame, "Bioenergy/Others")

    common = {
        "transform": ax.transAxes,
        "va": "top",
        "ha": "left",
        "fontsize": 6.6,
        "fontfamily": "DejaVu Sans",
        "zorder": 30,
    }
    ax.text(
        0.035,
        0.975,
        "CAGR, %/yr: 2020-30 | 2030-50",
        color="#4D4D4D",
        fontweight="bold",
        **common,
    )

    ax.text(0.035, 0.910, "Solar", color=COLORS["Solar PV"], fontweight="bold", **common)
    ax.text(0.270, 0.910, f"{solar_early:.1f}  |  {solar_late:.1f}", color="#272727", **common)

    ax.text(0.035, 0.850, "Wind", color=COLORS["Wind"], fontweight="bold", **common)
    ax.text(0.270, 0.850, f"{wind_early:.1f}  |  {wind_late:.1f}", color="#272727", **common)

    ax.text(
        0.035,
        0.790,
        "Hydro",
        color=COLORS["Hydro"],
        fontweight="bold",
        **common,
    )
    ax.text(
        0.270,
        0.790,
        f"{hydro_early:.1f}  |  {hydro_late:.1f}",
        color="#272727",
        **common,
    )

    ax.text(
        0.035,
        0.730,
        "Storage",
        color=COLORS["Battery Storage"],
        fontweight="bold",
        **common,
    )
    ax.text(
        0.270,
        0.730,
        f"{storage_early:.1f}  |  {storage_late:.1f}",
        color="#272727",
        **common,
    )

    ax.text(
        0.035,
        0.670,
        "Bio/Others",
        color=COLORS["Bioenergy/Others"],
        fontweight="bold",
        **common,
    )
    ax.text(
        0.350,
        0.670,
        f"{bio_early:.1f}  |  {bio_late:.1f}",
        color="#272727",
        **common,
    )


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7.4,
            "axes.linewidth": 0.8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 7.4,
            "legend.frameon": False,
        }
    )

    data = {
        (region, scenario): read_frame(region, scenario)
        for region in REGIONS
        for scenario in SCENARIOS
    }

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(7.2, 5.2),
        sharex="col",
        sharey="row",
    )
    fig.subplots_adjust(
        left=0.075,
        right=0.985,
        top=0.90,
        bottom=0.085,
        wspace=0.12,
        hspace=0.50,
    )

    for row, region in enumerate(REGIONS):
        regional_frames = [data[(region, scenario)] for scenario in SCENARIOS]
        stack_max = max(
            float(frame[list(LABELS)].sum(axis=1).max())
            for frame in regional_frames
        )
        row_ylim = (0.0, stack_max * 1.05)

        for col, (scenario, frame) in enumerate(zip(SCENARIOS, regional_frames)):
            ax = axes[row, col]
            years = frame["Year"].to_numpy()
            values = np.vstack([frame[label].to_numpy() for label in LABELS])
            colors = [COLORS[label] for label in LABELS]

            ax.stackplot(
                years,
                values,
                labels=LABELS,
                colors=colors,
                edgecolor="white",
                linewidth=0.35,
            )
            ax.axvline(
                2030,
                color="#7D7D7D",
                linewidth=0.65,
                linestyle=(0, (3, 2)),
                alpha=0.55,
                zorder=10,
            )
            ax.set_xlim(float(years[0]), float(years[-1]))
            ax.set_ylim(*row_ylim)
            ax.set_xticks(years)
            ax.tick_params(axis="both", direction="out", pad=2.5)
            ax.tick_params(axis="y", labelleft=col == 0)
            ax.spines["left"].set_color("#4D4D4D")
            ax.spines["bottom"].set_color("#4D4D4D")

            if row == 0:
                ax.tick_params(axis="x", labelbottom=False)
                ax.yaxis.set_major_locator(MultipleLocator(10000))
            else:
                ax.set_xlabel("Year", labelpad=2.5)
                ax.yaxis.set_major_locator(MultipleLocator(4000))

            ax.yaxis.set_major_formatter(
                FuncFormatter(
                    lambda value, _position: (
                        "0" if value == 0 else f"{value:,.0f}"
                    )
                )
            )
            ax.tick_params(axis="y", labelleft=col == 0)

            if col == 0:
                ax.set_ylabel("Capacity (GW)", labelpad=3)

            ax.set_title(
                f"{region} | {scenario}",
                fontsize=8.2,
                fontweight="bold",
                pad=6,
            )
            ax.text(
                -0.075,
                1.055,
                PANEL_LABELS[region][col],
                transform=ax.transAxes,
                fontsize=8.6,
                fontweight="bold",
                ha="left",
                va="bottom",
                color="#272727",
            )
            add_cagr_note(ax, frame)

    handles = [
        Patch(
            facecolor=COLORS[label],
            edgecolor="white",
            linewidth=0.35,
            label=label,
        )
        for label in LABELS
    ]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.5, 0.505),
        ncol=5,
        frameon=False,
        handlelength=1.8,
        columnspacing=1.6,
    )

    base = OUT_DIR / "figure_1_stacked_scenarios_nature_cagr_all"
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(base.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    plt.close(fig)

    for suffix in (".svg", ".pdf", ".png", ".tiff"):
        print(base.with_suffix(suffix))


if __name__ == "__main__":
    main()
