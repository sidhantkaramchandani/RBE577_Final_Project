from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from global_params import (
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
    filter_landing_zone_centers,
    measure_lidar_support,
    sample_candidate_centers,
)

LAZ_PATH = Path(__file__).with_name("Hawaii_points.laz")


def plot_height_map(height_map):
    plt.figure(figsize=(8, 8))
    plt.imshow(
        height_map, cmap="terrain",
        extent=(-LIDAR_CROP_SIZE / 2, LIDAR_CROP_SIZE / 2, -LIDAR_CROP_SIZE / 2, LIDAR_CROP_SIZE / 2),
    )
    plt.colorbar(label="Elevation (m)")
    plt.title("2DGS Orthographic Height Map")
    plt.xlabel("Easting relative to ROI center (m)")
    plt.ylabel("Northing relative to ROI center (m)")
    plt.tight_layout()
    output = LAZ_PATH.with_name("height_map.png")
    plt.savefig(output, dpi=200)
    plt.close()
    print(f"Saved {output.name}")


def main():
    print(f"Loading a random {LIDAR_CROP_SIZE:g} m square ROI from {LAZ_PATH.name}...")
    cropped_lidar_points, cropped_center = load_crop(LAZ_PATH, seed=42)
    print(f"ROI center: {cropped_center}; points after crop: {len(cropped_lidar_points):,}")

    print("Rendering height map...")
    height_map = render_height_map(cropped_lidar_points)
    if not np.isfinite(height_map).any():
        raise RuntimeError("Rendering produced no sufficiently covered pixels.")
    plot_height_map(height_map)

    print("Sampling circular candidate landing zone centers...")
    centers = sample_candidate_centers(height_map, radius=LZ_RADIUS_METRES)

    print("Filtering landing zone centers based on elevation, slope, roughness, and maximum residual...")
    landing_zones, slopes_degrees, roughness_metres, max_residuals_metres, elevations_metres = filter_landing_zone_centers(
        height_map, centers, max_roughness=MAX_ROUGHNESS_METRES,
        max_residual=MAX_RESIDUAL_METRES,
        radius=LZ_RADIUS_METRES, max_slope=MAX_SLOPE_DEGREES,
        min_elevation=MIN_ELEVATION_METRES, max_elevation=MAX_ELEVATION_METRES,
    )

    print(
        f"Kept {len(landing_zones)} of {len(centers)} candidate centers; "
        f"rejected {len(centers) - len(landing_zones)} "
        "for missing data, elevation, slope, roughness, or maximum residual."
    )

    lidar_counts, lidar_densities = measure_lidar_support(
        cropped_lidar_points, landing_zones, crop_size=LIDAR_CROP_SIZE, radius=LZ_RADIUS_METRES,
    )
    for (row, col), count, density in zip(landing_zones, lidar_counts, lidar_densities):
        print(
            f"LZ center (row={row}, column={col}): {count:,} LiDAR points; "
            f"density {density:.2f} points/m^2."
        )


if __name__ == "__main__":
    main()
