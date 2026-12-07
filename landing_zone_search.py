import numpy as np


def sample_candidate_centers(height_map, radius=30.0, spacing=10):
    """Return an (N, 2) integer array of sampled (row, column) centers.

    Assumes 1 m pixels, as produced by render_height_map. Radius and grid
    spacing are in metres; spacing must be a whole number of pixels.
    Circles may touch the map boundary but cannot extend beyond it.
    Returns an empty (0, 2) array if no pixel center can fit the circle.
    Only bounds are checked, not NaNs, slope, roughness, or obstacles.
    """
    if height_map.ndim != 2 or height_map.size == 0:
        raise ValueError("Height map must be a nonempty 2D array.")
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Circle radius must be positive and finite.")
    if not np.isfinite(spacing) or spacing <= 0 or spacing != int(spacing):
        raise ValueError("Sampling spacing must be a positive whole number of metres.")

    # Pixel centers are 0.5 m from cell edges, including the map boundary.
    height, width = height_map.shape
    rows = np.arange(radius, height - radius + 1, int(spacing))
    cols = np.arange(radius, width - radius + 1, int(spacing))
    row_grid, col_grid = np.meshgrid(rows, cols, indexing="ij")
    return np.column_stack((row_grid.flatten(), col_grid.flatten()))
