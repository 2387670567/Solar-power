"""Fig. 5 - spatial mapping of individual meteorological hazards and the
normalized integrated hazard index across China's PV fleet.

Panels
  a  Extreme heat days (Tmax > 35 C, days)
  b  Sandstorm days (days)
  c  Compound extreme events (concurrent occurrences)
  d  Normalized integrated hazard index (0-1)

Base map is colourless: white land, grey province and national outlines,
light dashed graticule.  Every panel carries a vector north arrow and a
1,000 km scale bar.  Marker colour encodes the continuous station value, so
each station keeps its own colour rather than a single flat colour per panel.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import cartopy.crs as ccrs
import cartopy.io.shapereader as shpreader
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Polygon as MplPolygon, Rectangle
from shapely.geometry import box as shapely_box
from shapely.geometry import shape

AGG_CSV = Path(r"C:\Users\Administrator\Documents\光伏发电\site_aggregated.csv")
OUT_DIR = Path(__file__).resolve().parent

PROVINCES_SHP = Path(
    r"C:\Users\Administrator\Documents\ChatGPT\光伏发电\cartopy_data\shapefiles"
    r"\natural_earth\cultural\ne_10m_admin_1_states_provinces.shp"
)
COUNTRIES_SHP = Path(
    r"C:\Users\Administrator\Documents\ChatGPT\光伏发电\cartopy_data\shapefiles"
    r"\natural_earth\cultural\ne_50m_admin_0_countries.shp"
)
COASTLINE_SHP = Path(
    r"C:\Users\Administrator\.local\share\cartopy\shapefiles"
    r"\natural_earth\physical\ne_50m_coastline.shp"
)
CHINA_GEOJSON = Path(__file__).resolve().parent / "china_boundary_full.json"

EXTENT = (72.0, 136.0, 2.0, 55.0)
Y_SCALE = 1.216  # equirectangular y:x scaling, true at ~35 N
SCS_EXTENT = (105.0, 124.0, 2.0, 25.0)

INK = "#2B3138"
LAND = "#FFFFFF"
PROVINCE_EDGE = "#9CA3A8"
COAST_EDGE = "#5C666D"
GRID = "#E2E6E9"

# letter, column, 3-stop ramp, vmax, gamma, colour-bar extend, ticks, unit, title
PANELS = [
    ("a", "days_gt35", ["#FA8095", "#DD0022", "#780018"], 80.0, 1.0, "max",
     [0, 20, 40, 60, 80], "Days", "Extreme heat days (Tmax > 35 \u00b0C)"),
    ("b", "sand_days", ["#BE9A62", "#7F5643", "#532F1A"], 5.0, 1.0, "max",
     [0, 1, 2, 3, 4, 5], "Days", "Sandstorm days"),
    ("c", "composite_events", ["#56B76A", "#276E3D", "#25362B"], 3.0, 1.0, "max",
     [0, 1, 2, 3], "Occurrences", "Compound extreme events"),
    # hazard index of Figure5_China_PV_Energy_Loss, plotted on a linear 0-0.48 scale
    ("d", "hazard_index", ["#FADADD", "#E1829D", "#DD0022"], 0.48, 1.0, "max",
     [0.0, 0.12, 0.24, 0.36, 0.48], "Normalized (0\u20131)", "Integrated hazard index"),
]


def minmax(series: pd.Series) -> pd.Series:
    return (series - series.min()) / (series.max() - series.min() + 1.0)


def load_sites() -> pd.DataFrame:
    frame = pd.read_csv(
        AGG_CSV,
        usecols=["lon", "lat", "days_gt35", "sand_days", "composite_events"],
    )
    frame = frame[
        (frame["lon"] > EXTENT[0])
        & (frame["lon"] < EXTENT[1])
        & (frame["lat"] > EXTENT[2])
        & (frame["lat"] < EXTENT[3])
    ].copy()
    frame["hazard_index"] = (
        minmax(frame["days_gt35"])
        + 1.5 * minmax(frame["sand_days"])
        + 2.0 * minmax(frame["composite_events"])
    ) / 4.5
    return frame


def load_shapes():
    provinces = [
        record.geometry
        for record in shpreader.Reader(PROVINCES_SHP).records()
        if record.attributes.get("adm0_a3") in {"CHN", "TWN"}
    ]
    countries = [
        record.geometry
        for record in shpreader.Reader(COUNTRIES_SHP).records()
        if record.attributes.get("ADMIN") in {"China", "Taiwan"}
    ]
    return provinces, countries


def load_coastline():
    """50 m coastline; keeps the small South China Sea islets."""
    return list(shpreader.Reader(COASTLINE_SHP).geometries())


def load_china_geojson():
    """Province outlines, the ten-dash line and the South China Sea islets."""
    data = json.loads(CHINA_GEOJSON.read_text(encoding="utf-8"))
    window = shapely_box(SCS_EXTENT[0], SCS_EXTENT[2], SCS_EXTENT[1], SCS_EXTENT[3])

    provinces = []
    hainan = None
    dashes = []
    for feature in data["features"]:
        adcode = feature["properties"].get("adcode")
        geom = shape(feature["geometry"])
        if adcode == "100000_JD":
            dashes.extend(list(geom.geoms) if hasattr(geom, "geoms") else [geom])
            continue
        if geom.intersects(window):
            provinces.append(geom)
        if adcode == 460000:
            hainan = geom

    islets = []
    if hainan is not None:
        parts = list(hainan.geoms) if hasattr(hainan, "geoms") else [hainan]
        islets = [p for p in parts if p.area < 0.02 and window.contains(p.centroid)]
    return provinces, dashes, islets


def build_ramp(colours, name, gamma):
    """Three-stop ramp; the mid stop sits where half scale lands under `gamma`."""
    positions = [0.0, 0.5 ** gamma, 1.0]
    return LinearSegmentedColormap.from_list(name, list(zip(positions, colours)))


def add_base_map(ax, provinces, countries, dashes, islets):
    ax.set_extent(EXTENT, crs=ccrs.PlateCarree())
    ax.set_facecolor("white")
    ax.set_aspect(Y_SCALE)

    ax.add_geometries(
        provinces,
        ccrs.PlateCarree(),
        facecolor=LAND,
        edgecolor=PROVINCE_EDGE,
        linewidth=0.30,
        zorder=2,
    )
    ax.add_geometries(
        countries,
        ccrs.PlateCarree(),
        facecolor="none",
        edgecolor=COAST_EDGE,
        linewidth=0.62,
        zorder=3,
    )

    # South China Sea: ten-dash line + Hainan's islets, drawn directly below
    # Hainan on the main map (no inset panel).
    if dashes:
        ax.add_geometries(
            dashes,
            ccrs.PlateCarree(),
            facecolor=INK,
            edgecolor=INK,
            linewidth=0.22,
            zorder=3.5,
        )
    if islets:
        ax.scatter(
            [p.centroid.x for p in islets],
            [p.centroid.y for p in islets],
            s=0.55,
            marker="o",
            linewidths=0.0,
            color=INK,
            transform=ccrs.PlateCarree(),
            zorder=4,
        )

    ax.spines["geo"].set_visible(False)


def add_north_arrow(ax) -> None:
    """Filled needle with a concave base and "N" above (Figure 5 style)."""
    cx, cy = 0.095, 0.855
    height, width = 0.085, 0.024
    tip = (cx, cy + height)
    needle = [
        tip,
        (cx - width, cy - 0.38 * height),
        (cx, cy - 0.16 * height),
        (cx + width, cy - 0.38 * height),
    ]
    ax.add_patch(
        MplPolygon(
            needle,
            closed=True,
            facecolor=INK,
            edgecolor=INK,
            linewidth=0.4,
            transform=ax.transAxes,
            zorder=12,
            clip_on=False,
        )
    )
    ax.text(
        cx,
        tip[1] + 0.012,
        "N",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=6.2,
        color=INK,
        zorder=12,
        path_effects=[pe.withStroke(linewidth=1.4, foreground="white")],
    )


def add_scale_bar(ax, length_km: float = 1000.0, latitude: float = 6.0, longitude: float = 74.5) -> None:
    """Two-tone bar on a white plate with 0 / 500 / 1,000 km labels (Figure 5 style)."""
    km_per_degree = 111.32 * np.cos(np.radians(latitude))
    span = length_km / km_per_degree
    half = span / 2.0
    bar_h = 0.021 * (EXTENT[3] - EXTENT[2])
    pad_x, pad_y = 0.42, 0.95 * bar_h
    x0, x1 = longitude, longitude + span
    mid = (x0 + x1) / 2.0
    place = ccrs.PlateCarree()

    ax.add_patch(
        Rectangle(
            (x0 - pad_x, latitude - bar_h - pad_y),
            (x1 - x0) + 2.0 * pad_x,
            bar_h + 2.0 * pad_y,
            facecolor="white",
            edgecolor="none",
            transform=place,
            zorder=11,
        )
    )
    ax.add_patch(
        Rectangle(
            (x0, latitude),
            mid - x0,
            bar_h,
            facecolor=INK,
            edgecolor="none",
            transform=place,
            zorder=12,
        )
    )
    ax.add_patch(
        Rectangle(
            (mid, latitude),
            x1 - mid,
            bar_h,
            facecolor="white",
            edgecolor="none",
            transform=place,
            zorder=12,
        )
    )
    ax.add_patch(
        Rectangle(
            (x0, latitude),
            x1 - x0,
            bar_h,
            facecolor="none",
            edgecolor=INK,
            linewidth=0.65,
            transform=place,
            zorder=13,
        )
    )
    for xpos, label in ((x0, "0"), (mid, "500"), (x1, "1,000 km")):
        ax.text(
            xpos,
            latitude - 0.42 * bar_h,
            label,
            ha="center",
            va="top",
            fontsize=5.2,
            color=INK,
            transform=place,
            zorder=13,
        )


def add_scs_inset(ax, provinces, dashes, islets) -> None:
    """Small South China Sea inset with the ten-dash line, in the SE corner."""
    inset = ax.inset_axes([0.795, 0.020, 0.175, 0.320], projection=ccrs.PlateCarree())
    inset.set_zorder(20)
    inset.set_extent(SCS_EXTENT, crs=ccrs.PlateCarree())
    inset.set_aspect(Y_SCALE)
    inset.set_facecolor("white")

    inset.add_geometries(
        provinces,
        ccrs.PlateCarree(),
        facecolor="none",
        edgecolor="#6F7A81",
        linewidth=0.28,
        zorder=2,
    )
    inset.add_geometries(
        dashes,
        ccrs.PlateCarree(),
        facecolor="#2B3138",
        edgecolor="#2B3138",
        linewidth=0.25,
        zorder=4,
    )
    if islets:
        inset.scatter(
            [p.centroid.x for p in islets],
            [p.centroid.y for p in islets],
            s=0.45,
            marker="o",
            linewidths=0.0,
            color="#2B3138",
            transform=ccrs.PlateCarree(),
            zorder=5,
        )

    inset.spines["geo"].set_edgecolor("#3A3A3A")
    inset.spines["geo"].set_linewidth(0.5)
    inset.set_xticks([])
    inset.set_yticks([])


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7.0,
            "axes.linewidth": 0.6,
            "figure.facecolor": "white",
        }
    )

    frame = load_sites()
    provinces, countries = load_shapes()
    scs_provinces, scs_dashes, scs_islets = load_china_geojson()
    print(f"nine-dash segments: {len(scs_dashes)}, SCS islets: {len(scs_islets)}")
    print(f"sites plotted: {len(frame)}")

    figure = plt.figure(figsize=(7.2, 7.2))
    map_w, map_h = 0.400, 0.4028
    cbar_h = 0.0105
    columns = (0.052, 0.548)
    rows = (0.545, 0.080)

    projection = ccrs.PlateCarree()
    for index, (letter, column, colours, vmax, gamma, extend, ticks, unit, title) in enumerate(PANELS):
        row, col = divmod(index, 2)
        x0 = columns[col]
        y0 = rows[row]
        ax = figure.add_axes([x0, y0, map_w, map_h], projection=projection)
        add_base_map(ax, provinces, countries, scs_dashes, scs_islets)

        values = frame[column].to_numpy()
        order = np.argsort(values)
        cmap = build_ramp(colours, f"ramp_{letter}", gamma)
        norm = PowerNorm(gamma=gamma, vmin=0.0, vmax=vmax, clip=True)
        # Bake the per-station colours before drawing: the PDF backend can
        # otherwise collapse a large PathCollection to a single fill colour.
        rgba = cmap(norm(values[order]))
        scatter = ax.scatter(
            frame["lon"].to_numpy()[order],
            frame["lat"].to_numpy()[order],
            c=rgba,
            s=5.0,
            edgecolors="none",
            marker="o",
            linewidths=0.0,
            transform=ccrs.PlateCarree(),
            rasterized=False,
            zorder=6,
        )

        add_north_arrow(ax)
        add_scale_bar(ax)

        ax.text(
            -0.012,
            1.055,
            letter,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
            color=INK,
        )
        ax.text(
            0.055,
            1.058,
            title,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=7.6,
            color=INK,
        )

        cax = figure.add_axes([x0 + map_w * 0.02, y0 - 0.030, map_w * 0.76, cbar_h])
        mappable = ScalarMappable(norm=norm, cmap=cmap)
        mappable.set_array([])
        colorbar = figure.colorbar(
            mappable,
            cax=cax,
            orientation="horizontal",
            extend=extend,
            extendfrac=0.035,
        )
        colorbar.set_ticks(ticks)
        colorbar.outline.set_linewidth(0.4)
        colorbar.outline.set_edgecolor("#7B848B")
        colorbar.ax.tick_params(labelsize=5.4, length=1.8, width=0.4, pad=1.2, color="#7B848B")
        colorbar.set_label(unit, fontsize=5.8, labelpad=2.2, color=INK)

    stem = OUT_DIR / "Figure1_Hazard_Atlas_Redraw_v10"
    figure.savefig(stem.with_suffix(".png"), dpi=600, facecolor="white")
    figure.savefig(
        stem.with_suffix(".jpg"),
        dpi=400,
        facecolor="white",
        pil_kwargs={"quality": 95},
    )
    figure.savefig(stem.with_suffix(".pdf"), facecolor="white")
    figure.savefig(stem.with_suffix(".svg"), facecolor="white")
    plt.close(figure)

    for suffix in (".png", ".jpg", ".pdf", ".svg"):
        print(stem.with_suffix(suffix))


if __name__ == "__main__":
    main()
