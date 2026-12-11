import numpy as np


def sample_candidate_centers(height_map, radius=30, spacing=10):
    """Return an (N, 2) integer array of sampled (row, column) centers.

    Assumes 1 m pixels, as produced by render_height_map. Radius and grid
    spacing must be positive whole numbers of metres.
    Circles may touch the map boundary but cannot extend beyond it.
    Returns an empty (0, 2) array if no pixel center can fit the circle.
    Only bounds are checked, not NaNs, slope, roughness, or obstacles.
    """
    if height_map.ndim != 2 or height_map.size == 0:
        raise ValueError("Height map must be a nonempty 2D array.")
    if not isinstance(radius, (int, np.integer)) or radius <= 0:
        raise ValueError("Circle radius must be a positive integer in metres.")
    if not np.isfinite(spacing) or spacing <= 0 or spacing != int(spacing):
        raise ValueError("Sampling spacing must be a positive whole number of metres.")

    height, width = height_map.shape
    rows = np.arange(radius, height - radius, int(spacing))
    cols = np.arange(radius, width - radius, int(spacing))
    row_grid, col_grid = np.meshgrid(rows, cols, indexing="ij")
    return np.column_stack((row_grid.flatten(), col_grid.flatten()))


def filter_by_slope(coefficients, max_slope):
    """Return (passes, slope_degrees) for a fitted plane."""
    a, b, _ = coefficients
    slope = np.degrees(np.arctan(np.hypot(a, b)))
    return slope <= max_slope, slope


def filter_by_roughness(residuals, num_points, max_roughness):
    """Return (passes, RMS_metres) from lstsq's sum of squared residuals."""
    if residuals.size != 1 or num_points <= 0:
        raise ValueError("RMS roughness requires a full-rank, overdetermined plane fit.")
    roughness = np.sqrt(residuals[0] / num_points)
    return roughness <= max_roughness, roughness


def filter_by_max_residual(point_residuals, max_residual):
    """Return (passes, maximum_absolute_metres) from signed vertical residuals."""
    maximum_residual = np.max(np.abs(point_residuals))
    return maximum_residual <= max_residual, maximum_residual


def filter_landing_zone_centers(
    height_map, centers, max_roughness, max_residual, radius, max_slope
):
    """Return aligned arrays of centers, slopes, RMS, and maximum absolute residuals.

    Slopes are in degrees; RMS and maximum absolute residuals are in metres.
    Keeps only centers passing slope, RMS, and maximum residual limits.
    Uses 1 m pixels and least squares to fit z = a*x + b*y + c within
    each circle. Slope is degrees(arctan(hypot(a, b))), a nonnegative
    magnitude that includes tilt in any direction, not terrain smoothness.
    Maximum absolute residual bounds both protrusions and depressions.
    Rejects circles containing any nonfinite elevation.
    Centers must be integer-valued and their circles must fit the map.
    Radius must be a positive integer in metres.
    All parameters must be passed explicitly.
    """
    if height_map.ndim != 2 or height_map.size == 0:
        raise ValueError("Height map must be a nonempty 2D array.")
    if not isinstance(radius, (int, np.integer)) or radius <= 0:
        raise ValueError("Circle radius must be a positive integer in metres.")
    if not np.isfinite(max_slope) or not 0 <= max_slope < 90:
        raise ValueError("Maximum slope must be finite and between 0 and 90 degrees (exclusive of 90).")
    if not np.isfinite(max_roughness) or max_roughness < 0:
        raise ValueError("Maximum RMS roughness must be finite and nonnegative.")
    if not np.isfinite(max_residual) or max_residual < 0:
        raise ValueError("Maximum absolute residual must be finite and nonnegative.")
    if centers.ndim != 2 or centers.shape[1] != 2:
        raise ValueError("Centers must be an (N, 2) array of (row, column) indices.")

    centers = centers.astype(int)

    rows, cols = np.indices(height_map.shape)
    valid_centers = []
    valid_slopes = []
    valid_roughness = []
    valid_max_residuals = []

    for row, col in centers:
        # To check if a point is inside a circle, compare the squared distance
        # between the point and the circle's center to the squared radius.
        inside = (cols - col)**2 + (rows - row)**2 <= radius**2
        height_map_for_center = height_map[inside]
        if not np.isfinite(height_map_for_center).all():
            continue

        # Fit a plane (z = a*x + b*y + c) to the points inside the circle using least squares.
        x = cols[inside]
        y = rows[inside]
        z = height_map_for_center
        data_points = np.column_stack((x, y, np.ones(len(z))))
        coefficients, residuals, _, _ = np.linalg.lstsq(data_points, z, rcond=None)

        # Check if the fitted plane for the current circle center meets the slope and roughness criteria.
        slope_passes, slope = filter_by_slope(coefficients, max_slope)
        if not slope_passes:
            continue
        roughness_passes, roughness = filter_by_roughness(
            residuals, len(z), max_roughness
        )
        if not roughness_passes:
            continue

        # Check if the fitted plane for the current circle center meets the maximum residual (obstacle) criterion.
        point_residuals = z - data_points @ coefficients
        residual_passes, maximum_residual = filter_by_max_residual(
            point_residuals, max_residual
        )
        if not residual_passes:
            continue

        valid_centers.append((row, col))
        valid_slopes.append(slope)
        valid_roughness.append(roughness)
        valid_max_residuals.append(maximum_residual)

    return (
        np.array(valid_centers, dtype=int).reshape(-1, 2),
        np.array(valid_slopes, dtype=float),
        np.array(valid_roughness, dtype=float),
        np.array(valid_max_residuals, dtype=float),
    )


def measure_lidar_support(points, centers, crop_size, radius):
    """Return aligned point counts and densities (points/m^2) for circle centers.

    Points are the crop's original (N, 3) LiDAR samples with ROI-relative XY.
    Centers are integer (row, column) indices in the square, 1 m height map.
    Counts include all returns inside or on the circle's XY boundary, not
    Gaussian contributions from outside the circle. Density is count / (pi*r^2).
    Empty point arrays give zero support; empty centers give empty metric arrays.
    """
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("LiDAR points must be an (N, 3) array.")
    if not np.isfinite(points).all():
        raise ValueError("LiDAR point coordinates must be finite.")
    if not np.isfinite(crop_size) or crop_size <= 0 or crop_size != int(crop_size):
        raise ValueError("Crop size must be a positive whole number of metres.")
    if not isinstance(radius, (int, np.integer)) or radius <= 0:
        raise ValueError("Circle radius must be a positive integer in metres.")
    if centers.ndim != 2 or centers.shape[1] != 2:
        raise ValueError("Centers must be an (N, 2) array of (row, column) indices.")
    if not np.isfinite(centers).all() or np.any(centers != np.floor(centers)):
        raise ValueError("Centers must contain finite integer-valued indices.")
    if np.any(centers < radius) or np.any(centers >= crop_size - radius):
        raise ValueError("Circles must fit within the height map.")

    counts = np.empty(len(centers), dtype=int)
    for index, (row, col) in enumerate(centers):
        # Match the renderer's pixel centers and north-to-south row direction.
        x = col + 0.5 - crop_size / 2
        y = crop_size / 2 - row - 0.5
        inside = (points[:, 0] - x)**2 + (points[:, 1] - y)**2 <= radius**2
        counts[index] = np.count_nonzero(inside)

    return counts, counts / (np.pi * radius**2)
