"""Figure 5 (v4): China-only PV hazard map with bars and a size legend.

Layout of this version
----------------------
* China-only base map (province fills + outlines), no neighbouring countries,
  no axes frame.
* Hexagonal bins aggregate all sites; hexagon colour = summed annual energy
  loss in GWh/yr, so heavily overlapping point clouds no longer hide the
  spatial pattern.  A wide horizontal colour bar sits below the map.
* The seven regional energy losses are drawn as a horizontal bar chart inside
  the map (over the data-free Pacific corner), replacing the radial petals.

Energy loss
-----------
    E_loss [MWh/yr] = 0.0432 * capacity_MW * total_power_loss
which is `capacity * 24 h * 0.18 capacity factor * sum_days(0.4*(Tmax-25)) / 100`.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import cartopy
import cartopy.crs as ccrs
import cartopy.io.shapereader as shpreader
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon as MplPolygon, Rectangle
from matplotlib.transforms import Bbox
from shapely.geometry import box as shapely_box
from shapely.geometry import shape

DATA = Path(r"C:\Users\Administrator\Documents\光伏发电\site_aggregated.csv")
TRACKER = Path(
    r"E:\光伏-储能-电力\PV\Global-Solar-Power-Tracker-February-2026中国.xlsx"
)
OUT_DIR = Path(__file__).resolve().parent
cartopy.config["data_dir"] = str(OUT_DIR / "cartopy_data")

EXTENT = (73.0, 136.0, 2.0, 54.0)
MAP_ASPECT = 1.216
FIG_SIZE = (7.8, 7.9)
MAP_BOX = (0.270, 0.285, 0.685, 0.682)
SCS_GEOJSON = OUT_DIR / "china_boundary_full.json"

LAND_FILL = "#FDFAF2"
LAND_EDGE = "#8C8C88"
NATIONAL_EDGE = "#2B2B2B"
INK = "#232323"

HAZARD_CMAP = LinearSegmentedColormap.from_list(
    "hazard_green_yellow_red", ["#2E9E8F", "#F2C744", "#B5342A"]
)
LOSS_CMAP = LinearSegmentedColormap.from_list(
    "loss_ramp", ["#FEF0D9", "#FDCC8A", "#FC8D59", "#D7301F", "#7F0000"]
)
HAZARD_GAMMA = 0.40
HAZARD_VMAX = 0.4798
CAPACITY_FACTOR = 0.18

REGION_EN = {
    "西北": "Northwest",
    "华北": "North",
    "东北": "Northeast",
    "华东": "East",
    "华中": "Central",
    "西南": "Southwest",
    "华南": "South",
}
REGION_COLOURS = {
    "西北": "#4E79A7",
    "华北": "#F28E2B",
    "东北": "#E15759",
    "华东": "#76B7B2",
    "华中": "#59A14F",
    "西南": "#EDC948",
    "华南": "#B07AA1",
}


def load_sites() -> pd.DataFrame:
    frame = pd.read_csv(DATA)
    frame["key"] = frame["lat"].round(4).astype(str) + "_" + frame["lon"].round(4).astype(str)
    tracker = pd.read_excel(TRACKER)
    tracker["key"] = (
        tracker["lat"].round(4).astype(str) + "_" + tracker["lon"].round(4).astype(str)
    )
    tracker = tracker.drop_duplicates("key")
    frame = frame.merge(tracker[["key", "Capacity (MW)"]], on="key", how="left")
    print("sites without capacity:", int(frame["Capacity (MW)"].isna().sum()))
    frame["Capacity (MW)"] = frame["Capacity (MW)"].fillna(frame["Capacity (MW)"].median())
    frame = frame[
        frame["lon"].between(EXTENT[0], EXTENT[1])
        & frame["lat"].between(EXTENT[2], EXTENT[3])
    ].copy()

    for name, col in (
        ("hazard_heat", "days_gt35"),
        ("hazard_sand", "sand_days"),
        ("hazard_compound", "composite_events"),
    ):
        span = frame[col].max() - frame[col].min()
        frame[name] = (frame[col] - frame[col].min()) / (span + 1.0)
    frame["hazard"] = (
        frame["hazard_heat"] + 1.5 * frame["hazard_sand"] + 2.0 * frame["hazard_compound"]
    ) / 4.5
    frame["loss_mwh"] = (
        frame["Capacity (MW)"] * frame["total_power_loss"] * CAPACITY_FACTOR * 24.0 / 100.0
    )
    print(f"fleet annual energy loss: {frame['loss_mwh'].sum() / 1e6:.2f} TWh")
    return frame


def region_table(frame: pd.DataFrame) -> pd.DataFrame:
    table = (
        frame.groupby("region")
        .agg(
            sites=("site_name", "count"),
            capacity_mw=("Capacity (MW)", "sum"),
            loss_mwh=("loss_mwh", "sum"),
        )
        .reset_index()
    )
    table["loss_gwh"] = table["loss_mwh"] / 1e3
    table["share_pct"] = 100 * table["loss_mwh"] / table["loss_mwh"].sum()
    table["name"] = table["region"].map(REGION_EN)
    table = table.sort_values("loss_gwh").reset_index(drop=True)
    print(table[["name", "sites", "capacity_mw", "loss_gwh", "share_pct"]].round(1).to_string(index=False))
    return table


def load_scs():
    """Ten-dash line polygons and Hainan's South China Sea islets."""
    data = json.loads(SCS_GEOJSON.read_text(encoding="utf-8"))
    window = shapely_box(EXTENT[0], EXTENT[2], EXTENT[1], EXTENT[3])
    dashes, hainan = [], None
    for feature in data["features"]:
        adcode = feature["properties"].get("adcode")
        if adcode == "100000_JD":
            geom = shape(feature["geometry"])
            dashes.extend(list(geom.geoms) if hasattr(geom, "geoms") else [geom])
        elif adcode == 460000:
            hainan = shape(feature["geometry"])
    islets = []
    if hainan is not None:
        parts = list(hainan.geoms) if hasattr(hainan, "geoms") else [hainan]
        islets = [p for p in parts if p.area < 0.02 and window.contains(p.centroid)]
    return dashes, islets


def draw_china(ax) -> None:
    countries = list(
        shpreader.Reader(
            shpreader.natural_earth("50m", "cultural", "admin_0_countries")
        ).records()
    )
    china = [
        rec.geometry
        for rec in countries
        if rec.attributes.get("ADMIN") in {"China", "Taiwan"}
    ]
    provinces = [
        rec.geometry
        for rec in shpreader.Reader(
            shpreader.natural_earth("10m", "cultural", "admin_1_states_provinces")
        ).records()
        if rec.attributes.get("admin") == "China"
        or rec.attributes.get("adm0_a3") == "CHN"
        or rec.attributes.get("iso_a2") == "CN"
    ]
    provinces += [rec.geometry for rec in countries if rec.attributes.get("ADMIN") == "Taiwan"]
    print("province polygons:", len(provinces))

    ax.set_facecolor("white")
    ax.add_geometries(
        provinces, ccrs.PlateCarree(),
        facecolor=LAND_FILL, edgecolor=LAND_EDGE, linewidth=0.25, zorder=1,
    )
    ax.add_geometries(
        china, ccrs.PlateCarree(),
        facecolor="none", edgecolor=NATIONAL_EDGE, linewidth=0.65, zorder=2,
    )

    dashes, islets = load_scs()
    ax.add_geometries(
        dashes, ccrs.PlateCarree(),
        facecolor=NATIONAL_EDGE, edgecolor=NATIONAL_EDGE, linewidth=0.22, zorder=3,
    )
    if islets:
        ax.scatter(
            [p.centroid.x for p in islets],
            [p.centroid.y for p in islets],
            s=0.55, marker="o", linewidths=0.0, color=NATIONAL_EDGE,
            transform=ccrs.PlateCarree(), zorder=3,
        )
    ax.spines["geo"].set_visible(False)


def empty_box(frame, lon_range, lat_range, step=0.4):
    lons = np.arange(lon_range[0], lon_range[1], step)
    lats = np.arange(lat_range[0], lat_range[1], step)
    grid = np.zeros((len(lats), len(lons)), dtype=int)
    for lon, lat in zip(frame["lon"], frame["lat"]):
        i = np.searchsorted(lons, lon) - 1
        j = np.searchsorted(lats, lat) - 1
        if 0 <= i < len(lons) and 0 <= j < len(lats):
            grid[j, i] += 1
    integral = np.pad(grid.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    best = None
    for j0 in range(len(lats)):
        for j1 in range(j0 + 3, len(lats) + 1):
            for i0 in range(len(lons)):
                for i1 in range(i0 + 3, len(lons) + 1):
                    total = (
                        integral[j1, i1] - integral[j0, i1] - integral[j1, i0] + integral[j0, i0]
                    )
                    if total:
                        continue
                    area = (j1 - j0) * (i1 - i0)
                    if best is None or area > best[0]:
                        best = (
                            area,
                            lons[i0],
                            lats[j0],
                            lons[min(i1, len(lons) - 1)],
                            lats[min(j1, len(lats) - 1)],
                        )
    return best


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 6.6,
            "legend.frameon": False,
        }
    )
    frame = load_sites()
    table = region_table(frame)

    fig = plt.figure(figsize=FIG_SIZE)
    ax = fig.add_axes(MAP_BOX, projection=ccrs.PlateCarree())
    ax.set_extent(EXTENT, crs=ccrs.PlateCarree())
    ax.set_aspect(MAP_ASPECT)
    draw_china(ax)

    # ------------------------------------- hexagonal aggregation of the loss
    # Point sizes/colours overplot in eastern China, which makes site density
    # look like high generation loss.  Aggregate every site into a hexagon and
    # colour the hexagon by the summed annual loss (GWh/yr) instead.
    loss_gwh = frame["loss_mwh"].to_numpy() / 1000.0
    hb = ax.hexbin(
        frame["lon"].to_numpy(),
        frame["lat"].to_numpy(),
        C=loss_gwh,
        reduce_C_function=np.sum,
        gridsize=64,
        mincnt=1,
        linewidths=0.25,
        edgecolors="white",
        transform=ccrs.PlateCarree(),
        zorder=4,
    )
    hex_values = np.asarray(hb.get_array(), dtype=float)
    hex_values = hex_values[np.isfinite(hex_values)]
    hex_vmax = float(np.percentile(hex_values, 99))
    loss_norm = PowerNorm(gamma=0.5, vmin=0.0, vmax=hex_vmax, clip=True)
    hb.set_cmap(LOSS_CMAP)
    hb.set_norm(loss_norm)
    print(
        "hexagons: %d; GWh/hex p50 %.2f p90 %.2f p99 %.2f max %.2f"
        % (
            len(hex_values),
            *np.percentile(hex_values, [50, 90, 99]),
            float(hex_values.max()),
        )
    )

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = ax.transData.inverted()

    def sites_in(bbox):
        (x0, y0), (x1, y1) = inv.transform([[bbox.x0, bbox.y0], [bbox.x1, bbox.y1]])
        return int(
            (
                frame["lon"].between(min(x0, x1), max(x0, x1))
                & frame["lat"].between(min(y0, y1), max(y0, y1))
            ).sum()
        )

    # ------------------------------------ left-hand explanatory block (no size key)
    fleet_twh = frame["loss_mwh"].sum() / 1e6
    fig.text(0.030, 0.800, "Annual energy loss", fontsize=8.4, fontweight="bold",
             va="top", color=INK)
    fig.text(0.030, 0.762,
             "Hexagonal bins (~80 km)\nsum all sites in the bin,\nso overlapping points\nno longer hide the pattern",
             fontsize=7.0, va="top", color="#3A3A3A", linespacing=1.45)
    fig.text(0.030, 0.640, "Fleet total", fontsize=8.4, fontweight="bold",
             va="top", color=INK)
    fig.text(0.030, 0.602, f"{fleet_twh:.2f} TWh yr$^{{-1}}$", fontsize=7.6,
             va="top", color="#3A3A3A")

    # ------------------------------------------------------------ colour scale
    cax = fig.add_axes([0.335, 0.088, 0.430, 0.030])
    n_bands = 220
    for band in range(n_bands):
        x0 = band / n_bands
        cax.add_patch(
            Rectangle((x0, 0.0), 1.0 / n_bands + 1e-6, 1.0,
                      facecolor=LOSS_CMAP(x0 + 0.5 / n_bands), edgecolor="none")
        )
    cax.set_xlim(0, 1)
    cax.set_ylim(0, 1)
    cax.set_yticks([])
    tick_values = [t for t in (0, 10, 25, 50, 100, 200, 500) if t < hex_vmax]
    if len(tick_values) > 5:
        tick_values = tick_values[::2]
    tick_values.append(int(round(hex_vmax)))
    cax.set_xticks([float(loss_norm(v)) for v in tick_values])
    cax.set_xticklabels([f"{v:g}" for v in tick_values])
    cax.xaxis.set_ticks_position("bottom")
    cax.tick_params(axis="x", labelsize=6.0, length=2.2, pad=2.0, width=0.5, direction="out")
    for spine in cax.spines.values():
        spine.set_visible(False)
    cax.add_patch(
        MplPolygon(
            [[1.0, 0.0], [1.0, 1.0], [1.035, 0.5]],
            closed=True, transform=cax.transAxes, facecolor=LOSS_CMAP(1.0),
            edgecolor="#7B848B", linewidth=0.4, clip_on=False,
        )
    )
    cax.set_title("Summed annual energy loss (GWh yr$^{-1}$ per hexagon)",
                  fontsize=7.0, pad=3.0, loc="left")

    # ------------------------------------------------- seven-region bar chart
    free = empty_box(frame, (114.0, 136.0), (16.0, 30.0))
    _, flon0, flat0, flon1, flat1 = free
    print("data-free SE window:", tuple(round(v, 1) for v in free[1:]))
    bar_lon0, bar_lon1 = flon0 + 1.2, flon1 - 0.8
    bar_lat0, bar_lat1 = flat0 + 1.0, flat1 - 1.0
    bar_axes = fig.add_axes(
        [
            MAP_BOX[0] + (bar_lon0 - EXTENT[0]) / (EXTENT[1] - EXTENT[0]) * MAP_BOX[2],
            MAP_BOX[1] + (bar_lat0 - EXTENT[2]) / (EXTENT[3] - EXTENT[2]) * MAP_BOX[3],
            (bar_lon1 - bar_lon0) / (EXTENT[1] - EXTENT[0]) * MAP_BOX[2],
            (bar_lat1 - bar_lat0) / (EXTENT[3] - EXTENT[2]) * MAP_BOX[3],
        ],
        facecolor="white",
    )
    bar_axes.barh(
        np.arange(len(table)), table["loss_gwh"],
        color=[REGION_COLOURS[r] for r in table["region"]],
        height=0.68, edgecolor="white", linewidth=0.4, zorder=3,
    )
    bar_axes.set_yticks(np.arange(len(table)))
    bar_axes.set_yticklabels(table["name"], fontsize=7.4)
    bar_axes.set_xlim(0, float(table["loss_gwh"].max()) * 1.32)
    top = float(table["loss_gwh"].max())
    for row, (value, name) in enumerate(zip(table["loss_gwh"], table["name"])):
        bar_axes.text(value + top * 0.03, row, f"{value:,.0f}", va="center",
                      ha="left", fontsize=7.2, color=INK, zorder=4)
    for spine in bar_axes.spines.values():
        spine.set_visible(False)
    bar_axes.tick_params(axis="both", length=0, pad=1.5)
    bar_axes.set_xticks([])
    bar_axes.set_title("Regional annual energy loss (GWh/yr)", fontsize=7.6,
                       loc="left", pad=3.0)
    fig.canvas.draw()
    print("bar chart covers sites:", sites_in(bar_axes.get_window_extent(renderer)))

    # ------------------------------- north arrow (same shape as ColorlessBase)
    arrow_cx, arrow_cy = 0.078, 0.880
    arrow_h, arrow_w = 0.072, 0.019
    tip = (arrow_cx, arrow_cy + arrow_h)
    needle = [
        tip,
        (arrow_cx - arrow_w, arrow_cy - 0.38 * arrow_h),
        (arrow_cx, arrow_cy - 0.16 * arrow_h),
        (arrow_cx + arrow_w, arrow_cy - 0.38 * arrow_h),
    ]
    ax.add_patch(
        MplPolygon(
            needle, closed=True, facecolor=INK, edgecolor=INK, linewidth=0.4,
            transform=ax.transAxes, zorder=9, clip_on=False,
        )
    )
    ax.text(arrow_cx, tip[1] + 0.012, "N", transform=ax.transAxes, ha="center",
            va="bottom", fontsize=7.5, color=INK, zorder=9,
            path_effects=[pe.withStroke(linewidth=1.6, foreground="white")])

    # ----------------------------- scale bar (same shape as ColorlessBase)
    sw = empty_box(frame, (73.0, 92.0), (16.0, 23.0))
    _, slon0, slat0, slon1, _ = sw
    km_per_deg = 111.32 * np.cos(np.radians(20.0))
    bar_deg = 1000.0 / km_per_deg
    bx0 = slon0 + 0.6
    bx1 = min(bx0 + bar_deg, slon1 - 0.4)
    by = slat0 + 2.1
    bar_height = 0.70
    bmid = (bx0 + bx1) / 2.0
    place = ccrs.PlateCarree()
    ax.add_patch(
        Rectangle((bx0 - 0.35, by - 0.80), (bx1 - bx0) + 0.70, bar_height + 1.60,
                  facecolor="white", edgecolor="none", transform=place, zorder=8)
    )
    ax.add_patch(
        Rectangle((bx0, by), bmid - bx0, bar_height, facecolor=INK,
                  edgecolor="none", transform=place, zorder=9)
    )
    ax.add_patch(
        Rectangle((bmid, by), bx1 - bmid, bar_height, facecolor="white",
                  edgecolor="none", transform=place, zorder=9)
    )
    ax.add_patch(
        Rectangle((bx0, by), bx1 - bx0, bar_height, facecolor="none",
                  edgecolor=INK, linewidth=0.7, transform=place, zorder=10)
    )
    for xpos, text in ((bx0, "0"), (bmid, "500"), (bx1, "1,000 km")):
        ax.text(xpos, by - 0.25, text, transform=place, ha="center",
                va="top", fontsize=6.5, color=INK, zorder=10)

    fig.canvas.draw()
    bar_box = Bbox.from_extents(
        *ax.transData.transform([(bx0 - 0.35, by - 0.80), (bx1 + 0.35, by + bar_height + 0.80)]).ravel()
    )
    print("scale bar covers sites:", sites_in(bar_box))
    arrow_box = Bbox.from_extents(
        *ax.transAxes.transform(
            [(arrow_cx - arrow_w, arrow_cy - 0.38 * arrow_h),
             (arrow_cx + arrow_w, arrow_cy + arrow_h + 0.05)]
        ).ravel()
    )
    print("north arrow covers sites:", sites_in(arrow_box))

    fig.text(
        0.5, 0.020,
        "Hexagonal bins (~80 km) aggregate all sites in the bin; colour = summed annual "
        "energy loss (GWh/yr). Bars: regional annual energy loss.",
        ha="center", va="bottom", fontsize=5.2, color="#5F5F5A",
    )

    stem = OUT_DIR / "Figure5_China_PV_Energy_Loss_v7"
    dpi = {".svg": None, ".pdf": None, ".png": 600, ".tiff": 600}
    for suffix in (".svg", ".pdf", ".png"):
        target = stem.with_suffix(suffix)
        try:
            fig.savefig(target, facecolor="white", dpi=dpi[suffix])
            print(target)
        except PermissionError:
            fallback = stem.with_name(stem.name + "_alt" + suffix)
            fig.savefig(fallback, facecolor="white", dpi=dpi[suffix])
            print(f"{target} locked -> wrote {fallback}")
    plt.close(fig)

    summary = OUT_DIR / "Figure5_region_summary.csv"
    table.to_csv(summary, index=False, encoding="utf-8-sig")
    print(summary)


if __name__ == "__main__":
    main()
