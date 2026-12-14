"""Make the figures and tables for the report and slides.

Runs the same pipeline as main.py on four 500 m x 500 m regions and saves
everything into a figures/ folder. The pipeline code (load_crop,
render_height_map, sample_candidate_centers, filter_landing_zone_centers,
measure_lidar_support) is imported as-is, nothing in those files is changed.

Run it from this folder with:
    python make_figures.py

The first run takes a few minutes per region (loading the .laz file and
rendering the height map). The crop and height map for each region are saved
in figures/cache/, so later runs only redo the plots and tables. Delete that
folder if you change the crop size or Gaussian radius.
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save files only, don't open windows
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from global_params import (
    GAUSS_DISK_RADIUS,
    LIDAR_CROP_SIZE,
    LZ_RADIUS_METRES,
    MAX_ELEVATION_METRES,
    MAX_RESIDUAL_METRES,
    MAX_ROUGHNESS_METRES,
    MAX_SLOPE_DEGREES,
    MIN_ELEVATION_METRES,
)
from laz_to_2dgs_heightmap import load_crop, render_height_map
from landing_zone_search import (
    filter_by_elevation,
    filter_by_max_residual,
    filter_by_roughness,
    filter_by_slope,
    filter_landing_zone_centers,
    measure_lidar_support,
    sample_candidate_centers,
)

LAZ_PATH = Path(__file__).with_name("Hawaii_points.laz")
OUT_DIR = Path(__file__).with_name("figures")
CACHE_DIR = OUT_DIR / "cache"

# The four regions. Each seed picks a random crop center the same way main.py
# does with seed=42. They were picked to show different kinds of terrain:
#   42  - flat, open ground (the crop used in the earlier experiments)
#   151 - gentle slope
#   49  - hilly
#   117 - only partly covered by LiDAR, to show the missing-data check
REGION_SEEDS = [42, 151, 49, 117]

CANDIDATE_SPACING = 10  # metres between candidate centers (sampler default)

# Colors for the four regions in the comparison charts.
REGION_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]

HALF = LIDAR_CROP_SIZE / 2
EXTENT = (-HALF, HALF, -HALF, HALF)  # plot axes in metres from the ROI center


# ---------------------------------------------------------------------------
# Running the pipeline
# ---------------------------------------------------------------------------

def load_region(seed):
    """Load the crop and render its height map, or reuse the cached copy."""
    cache_file = CACHE_DIR / f"region_seed{seed}.npz"
    if cache_file.exists():
        data = np.load(cache_file)
        return data["points"], data["center"], data["height_map"]

    print(f"  Loading crop for seed {seed} (this scans the whole .laz file)...")
    points, center = load_crop(LAZ_PATH, seed=seed)
    print(f"  {len(points):,} points. Rendering height map...")
    height_map = render_height_map(points)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cache_file, points=points, center=center, height_map=height_map)
    return points, center, height_map


def measure_all_candidates(height_map, centers, radius):
    """Mean elevation, slope, RMS roughness and max residual for EVERY candidate circle.

    This is the same plane fit as filter_landing_zone_centers, but that
    function only returns the circles that pass. For the slope and roughness
    maps we also need the numbers for the circles that fail, so this loop
    measures every circle and doesn't skip any checks.

    Circles with missing data (NaN pixels) get NaN for all four values.
    """
    rows, cols = np.indices(height_map.shape)
    n = len(centers)
    slopes = np.full(n, np.nan)
    roughness = np.full(n, np.nan)
    max_residuals = np.full(n, np.nan)
    elevations = np.full(n, np.nan)

    for i, (row, col) in enumerate(centers):
        inside = (cols - col)**2 + (rows - row)**2 <= radius**2
        z = height_map[inside]
        if not np.isfinite(z).all():
            continue

        # Reuse the pipeline's own functions so the numbers match exactly.
        # The pass/fail part is ignored here (limits set to infinity).
        _, elevations[i] = filter_by_elevation(z, -np.inf, np.inf)

        # Least squares plane z = a*x + b*y + c through the circle
        data_points = np.column_stack((cols[inside], rows[inside], np.ones(len(z))))
        coefficients, sse, _, _ = np.linalg.lstsq(data_points, z, rcond=None)

        _, slopes[i] = filter_by_slope(coefficients, np.inf)
        _, roughness[i] = filter_by_roughness(sse, len(z), np.inf)
        point_residuals = z - data_points @ coefficients
        _, max_residuals[i] = filter_by_max_residual(point_residuals, np.inf)

    return slopes, roughness, max_residuals, elevations


def run_region(seed):
    """Run the whole pipeline for one region and return the results in a dict."""
    points, center, height_map = load_region(seed)
    centers = sample_candidate_centers(height_map, radius=LZ_RADIUS_METRES, spacing=CANDIDATE_SPACING)

    slopes, roughness, max_residuals, elevations = measure_all_candidates(height_map, centers, LZ_RADIUS_METRES)

    # Which checks each circle passes. These run in the same order as the
    # pipeline: missing data, elevation, slope, roughness, then obstacle.
    has_data = np.isfinite(slopes)
    pass_elevation = has_data & (elevations >= MIN_ELEVATION_METRES) & (elevations <= MAX_ELEVATION_METRES)
    pass_slope = pass_elevation & (slopes <= MAX_SLOPE_DEGREES)
    pass_rough = pass_slope & (roughness <= MAX_ROUGHNESS_METRES)
    pass_all = pass_rough & (max_residuals <= MAX_RESIDUAL_METRES)

    # Sanity check: the pipeline's own filter must keep exactly the same circles.
    kept, _, _, _, _ = filter_landing_zone_centers(
        height_map, centers, max_roughness=MAX_ROUGHNESS_METRES,
        max_residual=MAX_RESIDUAL_METRES, radius=LZ_RADIUS_METRES, max_slope=MAX_SLOPE_DEGREES,
        min_elevation=MIN_ELEVATION_METRES, max_elevation=MAX_ELEVATION_METRES,
    )
    if not np.array_equal(kept, centers[pass_all]):
        raise RuntimeError("make_figures.py and filter_landing_zone_centers disagree on which circles pass.")

    counts, densities = measure_lidar_support(
        points, centers[pass_all], crop_size=LIDAR_CROP_SIZE, radius=LZ_RADIUS_METRES,
    )

    return {
        "seed": seed,
        "points": points,
        "center": center,
        "height_map": height_map,
        "centers": centers,
        "slopes": slopes,
        "roughness": roughness,
        "max_residuals": max_residuals,
        "elevations": elevations,
        "has_data": has_data,
        "pass_elevation": pass_elevation,
        "pass_slope": pass_slope,
        "pass_rough": pass_rough,
        "pass_all": pass_all,
        "lidar_counts": counts,
        "lidar_densities": densities,
    }


def pixel_to_metres(row, col):
    """Height map (row, col) -> (x, y) in metres from the ROI center.

    Same conversion as measure_lidar_support: +0.5 for the pixel center, and
    rows count down from the north edge so y is flipped.
    """
    x = col + 0.5 - HALF
    y = HALF - row - 0.5
    return x, y


# ---------------------------------------------------------------------------
# Plots for one region
# ---------------------------------------------------------------------------

def elevation_limits(r):
    """Color limits for all elevation plots of a region.

    Some LiDAR returns are far above the ground (birds, low cloud or noise,
    up to a few hundred metres). They stretch the color scale so the terrain
    all looks one color. Clipping the colors to the 1st-99th percentile of
    the raw point elevations fixes that. It only changes the colors, not the
    data. The raw points are used instead of the height map because in some
    regions the outliers cover more than 1% of the height map pixels.
    """
    return np.percentile(r["points"][:, 2], [1, 99])


def plot_point_cloud(r, path):
    """Top-down view of the raw LiDAR points, colored by elevation."""
    points = r["points"]
    # Plotting 1.5 million dots is slow and looks the same, so plot a random 200k.
    rng = np.random.default_rng(0)
    pick = rng.choice(len(points), size=min(200_000, len(points)), replace=False)
    sample = points[pick]
    vmin, vmax = elevation_limits(r)

    fig, ax = plt.subplots(figsize=(8, 7))
    sc = ax.scatter(sample[:, 0], sample[:, 1], c=sample[:, 2], s=0.2, cmap="terrain",
                    vmin=vmin, vmax=vmax, rasterized=True)
    fig.colorbar(sc, ax=ax, label="Elevation (m)")
    ax.set_title(f"Input LiDAR point cloud ({len(points):,} points, 200k shown)")
    ax.set_xlabel("Easting relative to ROI center (m)")
    ax.set_ylabel("Northing relative to ROI center (m)")
    ax.set_xlim(-HALF, HALF)
    ax.set_ylim(-HALF, HALF)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def show_height_map(ax, r):
    """Draw the height map on an axis. Missing pixels show as light gray."""
    cmap = plt.get_cmap("terrain").copy()
    cmap.set_bad("lightgray")
    vmin, vmax = elevation_limits(r)
    return ax.imshow(r["height_map"], cmap=cmap, vmin=vmin, vmax=vmax, extent=EXTENT)


def plot_height_map(r, path):
    fig, ax = plt.subplots(figsize=(8, 7))
    im = show_height_map(ax, r)
    fig.colorbar(im, ax=ax, label="Elevation (m)")
    coverage = np.isfinite(r["height_map"]).mean() * 100
    ax.set_title(f"2DGS height map (1 m pixels, {coverage:.1f}% covered, gray = no data)")
    ax.set_xlabel("Easting relative to ROI center (m)")
    ax.set_ylabel("Northing relative to ROI center (m)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def metric_grid(r, values):
    """Put one value per candidate center into a 2D grid for plotting."""
    centers = r["centers"]
    grid_rows = np.unique(centers[:, 0])
    grid_cols = np.unique(centers[:, 1])
    grid = np.full((len(grid_rows), len(grid_cols)), np.nan)
    grid[np.searchsorted(grid_rows, centers[:, 0]), np.searchsorted(grid_cols, centers[:, 1])] = values

    # Each grid cell is drawn as a 10 m square around its candidate center.
    x0, _ = pixel_to_metres(0, grid_cols[0])
    x1, _ = pixel_to_metres(0, grid_cols[-1])
    _, y0 = pixel_to_metres(grid_rows[0], 0)
    _, y1 = pixel_to_metres(grid_rows[-1], 0)
    s = CANDIDATE_SPACING / 2
    extent = (x0 - s, x1 + s, y1 - s, y0 + s)
    return grid, extent


def plot_metric_map(r, values, limit, title, label, path):
    """Heat map of one measurement for every candidate circle.

    Each square is the value for the 60 m circle centered there. The black
    line is the pass/fail limit, gray squares had missing data.
    """
    grid, extent = metric_grid(r, values)
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("lightgray")
    # Cap the color scale at 3x the limit so values near the limit are easy to
    # see. Anything higher just shows as the darkest blue.
    vmax = min(np.nanmax(grid), 3 * limit) if np.isfinite(grid).any() else 3 * limit

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(grid, cmap=cmap, vmin=0, vmax=vmax, extent=extent)
    fig.colorbar(im, ax=ax, label=label, extend="max")
    if np.nanmin(grid) <= limit <= np.nanmax(grid):
        ax.contour(grid, levels=[limit], colors="black", linewidths=1.2,
                   extent=extent, origin="upper")
    ax.set_title(f"{title}\n(black line = limit of {limit:g}, gray = missing data)")
    ax.set_xlim(-HALF, HALF)
    ax.set_ylim(-HALF, HALF)
    ax.set_xlabel("Easting relative to ROI center (m)")
    ax.set_ylabel("Northing relative to ROI center (m)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_local_slope_map(r, path):
    """Slope of the terrain at every 1 m pixel (not the plane fit).

    np.gradient gives the rise over 1 m in each direction. This shows the
    shape of the terrain in more detail than the per-circle map, but it is
    also much noisier: 10 cm of noise between neighbouring pixels is already
    a 5.7 degree slope. The landing zone checks use the plane fit instead.
    """
    dz_drow, dz_dcol = np.gradient(r["height_map"])  # metres per 1 m pixel
    slope = np.degrees(np.arctan(np.hypot(dz_drow, dz_dcol)))
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("lightgray")

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(slope, cmap=cmap, vmin=0, vmax=np.nanpercentile(slope, 99), extent=EXTENT)
    fig.colorbar(im, ax=ax, label="Local slope (degrees)", extend="max")
    ax.set_title("Pixel-by-pixel slope of the height map (1 m resolution)")
    ax.set_xlabel("Easting relative to ROI center (m)")
    ax.set_ylabel("Northing relative to ROI center (m)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_landing_zones(r, path):
    """Height map with every landing zone that passed drawn as a circle."""
    fig, ax = plt.subplots(figsize=(8, 7))
    im = show_height_map(ax, r)
    fig.colorbar(im, ax=ax, label="Elevation (m)")

    kept = r["centers"][r["pass_all"]]
    for row, col in kept:
        x, y = pixel_to_metres(row, col)
        ax.add_patch(Circle((x, y), LZ_RADIUS_METRES, fill=False, edgecolor="red", linewidth=0.8, alpha=0.7))
        ax.plot(x, y, "o", color="red", markersize=2)

    ax.set_title(f"Landing zones that passed all checks: {len(kept)} of {len(r['centers'])}\n"
                 f"(red circles = {LZ_RADIUS_METRES} m radius, overlapping because centers are {CANDIDATE_SPACING} m apart)")
    ax.set_xlim(-HALF, HALF)
    ax.set_ylim(-HALF, HALF)
    ax.set_xlabel("Easting relative to ROI center (m)")
    ax.set_ylabel("Northing relative to ROI center (m)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def funnel_counts(r):
    return [
        ("All candidates", len(r["centers"])),
        ("No missing data", int(r["has_data"].sum())),
        (f"Elevation {MIN_ELEVATION_METRES:g}-{MAX_ELEVATION_METRES:g} m", int(r["pass_elevation"].sum())),
        (f"Slope <= {MAX_SLOPE_DEGREES:g} deg", int(r["pass_slope"].sum())),
        (f"RMS <= {MAX_ROUGHNESS_METRES:g} m", int(r["pass_rough"].sum())),
        (f"Max residual <= {MAX_RESIDUAL_METRES:g} m", int(r["pass_all"].sum())),
    ]


def plot_funnel(r, path):
    """Bar chart of how many circles are left after each check."""
    steps = funnel_counts(r)
    labels = [s[0] for s in steps]
    counts = [s[1] for s in steps]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(labels[::-1], counts[::-1], color="#257de0")
    ax.bar_label(bars, padding=3)
    ax.set_xlabel("Candidate circles remaining")
    ax.set_title("How many candidate landing zones survive each check")
    ax.set_xlim(0, counts[0] * 1.12)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def write_landing_zone_table(r, path):
    """CSV with one row per landing zone that passed, sorted by roughness."""
    kept = r["centers"][r["pass_all"]]
    rows = []
    for (row, col), elevation, slope, rms, resid, count, density in zip(
        kept, r["elevations"][r["pass_all"]], r["slopes"][r["pass_all"]], r["roughness"][r["pass_all"]],
        r["max_residuals"][r["pass_all"]], r["lidar_counts"], r["lidar_densities"],
    ):
        x, y = pixel_to_metres(row, col)
        rows.append({
            "row": row,
            "col": col,
            "x_from_roi_center_m": x,
            "y_from_roi_center_m": y,
            "utm_easting_m": round(r["center"][0] + x, 1),
            "utm_northing_m": round(r["center"][1] + y, 1),
            "mean_elevation_m": round(elevation, 2),
            "plane_slope_deg": round(slope, 3),
            "rms_roughness_m": round(rms, 4),
            "max_abs_residual_m": round(resid, 4),
            "missing_data_pixels": 0,  # circles with any missing pixel were already rejected
            "lidar_points": count,
            "lidar_density_pts_per_m2": round(density, 2),
        })
    # Smoothest first. This is just a sort for reading the table, not a safety score.
    rows.sort(key=lambda d: d["rms_roughness_m"])
    for rank, d in enumerate(rows, start=1):
        d["rank_by_roughness"] = rank

    columns = ["rank_by_roughness"] + [c for c in (rows[0] if rows else {}) if c != "rank_by_roughness"]
    with open(path, "w", newline="") as f:
        if not rows:
            f.write("No landing zones passed all checks in this region.\n")
            return
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def write_candidate_table(r, path):
    """CSV with every candidate circle and why it failed (if it did)."""
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["row", "col", "mean_elevation_m", "plane_slope_deg", "rms_roughness_m", "max_abs_residual_m", "result"])
        for i, (row, col) in enumerate(r["centers"]):
            if not r["has_data"][i]:
                result = "rejected: missing data"
            elif not r["pass_elevation"][i]:
                result = "rejected: elevation"
            elif not r["pass_slope"][i]:
                result = "rejected: slope"
            elif not r["pass_rough"][i]:
                result = "rejected: roughness"
            elif not r["pass_all"][i]:
                result = "rejected: max residual (obstacle)"
            else:
                result = "passed"
            writer.writerow([row, col, round(r["elevations"][i], 2), round(r["slopes"][i], 3), round(r["roughness"][i], 4),
                             round(r["max_residuals"][i], 4), result])


# ---------------------------------------------------------------------------
# Plots and tables comparing all four regions
# ---------------------------------------------------------------------------

def plot_threshold_sensitivity(results, path):
    """How the number of landing zones changes with the roughness, obstacle and elevation limits.

    Left: vary the RMS limit, keep the other limits at their settings.
    Middle: vary the max residual limit, keep the other limits at their settings.
    Right: vary the max elevation limit, ignoring roughness and obstacles so
    the effect of elevation alone is visible.
    """
    rms_limits = np.linspace(0.0, 0.30, 61)
    resid_limits = np.linspace(0.0, 1.0, 101)
    elevation_limits_m = np.linspace(1050, 1300, 101)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17, 4.5), sharey=False)
    for i, r in enumerate(results):
        ok_slope = r["pass_slope"]
        ok_resid = r["max_residuals"] <= MAX_RESIDUAL_METRES
        ok_rms = r["roughness"] <= MAX_ROUGHNESS_METRES
        label = f"Region {i + 1} (seed {r['seed']})"
        rms_counts = [np.sum(ok_slope & ok_resid & (r["roughness"] <= t)) for t in rms_limits]
        if max(rms_counts) == 0:
            label += ", 0 at every limit shown"
        ax1.plot(rms_limits, rms_counts, color=REGION_COLORS[i], linewidth=2, label=label)
        ax2.plot(resid_limits, [np.sum(ok_slope & ok_rms & (r["max_residuals"] <= t)) for t in resid_limits],
                 color=REGION_COLORS[i], linewidth=2, label=label)
        ok_flat = r["has_data"] & (r["slopes"] <= MAX_SLOPE_DEGREES)
        ax3.plot(elevation_limits_m, [np.sum(ok_flat & (r["elevations"] >= MIN_ELEVATION_METRES) & (r["elevations"] <= t))
                                      for t in elevation_limits_m],
                 color=REGION_COLORS[i], linewidth=2, label=label)

    ax1.axvline(MAX_ROUGHNESS_METRES, color="gray", linestyle="--", linewidth=1)
    ax1.set_xlabel("RMS roughness limit (m)")
    ax1.set_ylabel("Landing zones kept")
    ax1.set_title(f"Changing the roughness limit\n(slope <= {MAX_SLOPE_DEGREES:g} deg, max residual <= {MAX_RESIDUAL_METRES:g} m)")
    ax2.axvline(MAX_RESIDUAL_METRES, color="gray", linestyle="--", linewidth=1)
    ax2.set_xlabel("Max residual (obstacle) limit (m)")
    ax2.set_ylabel("Landing zones kept")
    ax2.set_title(f"Changing the obstacle limit\n(slope <= {MAX_SLOPE_DEGREES:g} deg, RMS <= {MAX_ROUGHNESS_METRES:g} m)")
    ax3.set_xlabel("Max elevation limit (m)")
    ax3.set_ylabel("Circles kept (elevation and slope only)")
    ax3.set_title(f"Changing the max elevation limit\n(slope <= {MAX_SLOPE_DEGREES:g} deg; current limit {MAX_ELEVATION_METRES:g} m is off the chart)")
    for ax in (ax1, ax2, ax3):
        ax.grid(color="#e7e7e7")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    ax1.legend(frameon=False)
    fig.text(0.5, 0.01, "Dashed line = current setting", ha="center", color="gray")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_metric_distributions(results, path):
    """Histograms of slope, roughness and max residual for all circles in all regions."""
    metrics = [
        ("slopes", "Plane slope (degrees)", MAX_SLOPE_DEGREES, 10),
        ("roughness", "RMS roughness (m)", MAX_ROUGHNESS_METRES, 1.0),
        ("max_residuals", "Max absolute residual (m)", MAX_RESIDUAL_METRES, 3.0),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (key, label, limit, upper) in zip(axes, metrics):
        bins = np.linspace(0, upper, 41)
        for i, r in enumerate(results):
            values = np.clip(r[key][np.isfinite(r[key])], 0, upper)
            ax.hist(values, bins=bins, histtype="step", linewidth=2, color=REGION_COLORS[i],
                    label=f"Region {i + 1}")
        ax.axvline(limit, color="black", linestyle="--", linewidth=1)
        ax.set_xlabel(label)
        ax.set_ylabel("Candidate circles")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(frameon=False)
    fig.suptitle("Distribution of each measurement over all candidate circles (dashed = limit, last bin includes everything above)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def write_summary(results, path):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "region", "seed", "roi_center_utm_easting_m", "roi_center_utm_northing_m", "lidar_points",
            "height_map_coverage_pct", "point_elevation_p1_m", "point_elevation_p99_m", "candidates",
            "rejected_missing_data", "rejected_elevation", "rejected_slope", "rejected_roughness", "rejected_max_residual", "kept",
        ])
        for i, r in enumerate(results):
            counts = [c for _, c in funnel_counts(r)]
            low, high = elevation_limits(r)
            writer.writerow([
                i + 1, r["seed"], round(r["center"][0], 1), round(r["center"][1], 1), len(r["points"]),
                round(np.isfinite(r["height_map"]).mean() * 100, 2), round(low, 1), round(high, 1),
                counts[0], counts[0] - counts[1], counts[1] - counts[2], counts[2] - counts[3],
                counts[3] - counts[4], counts[4] - counts[5], counts[5],
            ])


def write_parameters(path):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["parameter", "value", "units"])
        writer.writerow(["ROI size", f"{LIDAR_CROP_SIZE:g} x {LIDAR_CROP_SIZE:g}", "m"])
        writer.writerow(["Height map pixel size", 1, "m"])
        writer.writerow(["Gaussian standard deviation", GAUSS_DISK_RADIUS, "m"])
        writer.writerow(["Gaussian cutoff", 3 * GAUSS_DISK_RADIUS, "m (3 standard deviations)"])
        writer.writerow(["Peak Gaussian opacity", 0.95, "-"])
        writer.writerow(["Minimum pixel coverage", 0.1, "-"])
        writer.writerow(["Landing zone radius", LZ_RADIUS_METRES, "m"])
        writer.writerow(["Candidate spacing", CANDIDATE_SPACING, "m"])
        writer.writerow(["Max plane slope", MAX_SLOPE_DEGREES, "degrees"])
        writer.writerow(["Max RMS roughness", MAX_ROUGHNESS_METRES, "m"])
        writer.writerow(["Max absolute residual", MAX_RESIDUAL_METRES, "m"])
        writer.writerow(["Min mean elevation", MIN_ELEVATION_METRES, "m"])
        writer.writerow(["Max mean elevation", MAX_ELEVATION_METRES, "m"])
        writer.writerow(["Region seeds", " ".join(str(s) for s in REGION_SEEDS), "-"])


# ---------------------------------------------------------------------------

def main():
    OUT_DIR.mkdir(exist_ok=True)
    results = []

    for i, seed in enumerate(REGION_SEEDS, start=1):
        print(f"Region {i} (seed {seed})")
        r = run_region(seed)
        results.append(r)

        folder = OUT_DIR / f"region{i}_seed{seed}"
        folder.mkdir(exist_ok=True)
        plot_point_cloud(r, folder / "1_point_cloud.png")
        plot_height_map(r, folder / "2_height_map.png")
        plot_metric_map(r, r["slopes"], MAX_SLOPE_DEGREES, "Slope map: plane slope of each 30 m radius circle",
                        "Plane slope (degrees)", folder / "3_slope_map.png")
        plot_metric_map(r, r["roughness"], MAX_ROUGHNESS_METRES, "Roughness map: RMS roughness of each circle",
                        "RMS roughness (m)", folder / "4_roughness_map.png")
        plot_metric_map(r, r["max_residuals"], MAX_RESIDUAL_METRES, "Obstacle map: max absolute residual of each circle",
                        "Max absolute residual (m)", folder / "5_obstacle_map.png")
        plot_local_slope_map(r, folder / "6_local_slope_map.png")
        plot_landing_zones(r, folder / "7_landing_zones.png")
        plot_funnel(r, folder / "8_funnel.png")
        write_landing_zone_table(r, folder / "landing_zones.csv")
        write_candidate_table(r, folder / "all_candidates.csv")

        steps = funnel_counts(r)
        print("  " + " -> ".join(f"{name}: {count}" for name, count in steps))

    plot_threshold_sensitivity(results, OUT_DIR / "threshold_sensitivity.png")
    plot_metric_distributions(results, OUT_DIR / "metric_distributions.png")
    write_summary(results, OUT_DIR / "summary.csv")
    write_parameters(OUT_DIR / "parameters.csv")
    print(f"Done. Everything is in {OUT_DIR}")


if __name__ == "__main__":
    main()
