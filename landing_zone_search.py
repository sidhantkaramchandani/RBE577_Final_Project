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


def filter_centers_by_slope(height_map, centers, radius=30, max_slope=2.0):
    """Return only (row, column) centers with plane slope <= max_slope degrees.

    Uses 1 m pixels and least squares to fit z = a*x + b*y + c within
    each circle. Slope is degrees(arctan(hypot(a, b))), a nonnegative
    magnitude that includes tilt in any direction, not terrain smoothness.
    Rejects circles containing any nonfinite elevation and prints rejection
    counts. Centers must be integer-valued and their circles must fit the map.
    Radius must be a positive integer in metres.
    """
    if height_map.ndim != 2 or height_map.size == 0:
        raise ValueError("Height map must be a nonempty 2D array.")
    if not isinstance(radius, (int, np.integer)) or radius <= 0:
        raise ValueError("Circle radius must be a positive integer in metres.")
    if not np.isfinite(max_slope) or not 0 <= max_slope < 90:
        raise ValueError("Maximum slope must be finite and between 0 and 90 degrees (exclusive of 90).")
    if centers.ndim != 2 or centers.shape[1] != 2:
        raise ValueError("Centers must be an (N, 2) array of (row, column) indices.")

    height, width = height_map.shape
    if (
        np.any(centers < radius)
        or np.any(centers[:, 0] >= height - radius)
        or np.any(centers[:, 1] >= width - radius)
    ):
        raise ValueError("Every candidate circle must fit inside the map boundaries.")
    centers = centers.astype(int)

    offsets = np.arange(-radius, radius + 1)
    row_offsets, col_offsets = np.meshgrid(offsets, offsets, indexing="ij")
    inside = row_offsets**2 + col_offsets**2 <= radius**2
    row_offsets = row_offsets[inside]
    col_offsets = col_offsets[inside]
    # X increases east; image rows increase south, opposite to Y.
    design = np.column_stack((col_offsets, -row_offsets, np.ones(len(row_offsets))))
    if np.linalg.matrix_rank(design) < 3:
        raise ValueError("Circle must contain at least three non-collinear pixel centers.")

    keep = np.zeros(len(centers), dtype=bool)
    missing_count = 0
    for index, (row, col) in enumerate(centers):
        elevations = np.asarray(
            height_map[row + row_offsets, col + col_offsets], dtype=float
        )
        if not np.isfinite(elevations).all():
            missing_count += 1
            continue
        a, b, _ = np.linalg.lstsq(
            design, elevations - elevations.mean(), rcond=None
        )[0]
        slope = np.degrees(np.arctan(np.hypot(a, b)))
        # Allow roundoff at the inclusive angular threshold.
        keep[index] = slope <= max_slope or np.isclose(
            slope, max_slope, rtol=0, atol=1e-12
        )

    steep_count = len(centers) - missing_count - np.count_nonzero(keep)
    print(
        f"Slope screening: {len(centers)} candidates; "
        f"rejected {missing_count} for missing/nonfinite elevations, "
        f"{steep_count} for slope above {max_slope:g} degrees; "
        f"kept {np.count_nonzero(keep)}."
    )
    return centers[keep]
