from pathlib import Path

import laspy
import matplotlib.pyplot as plt
import numpy as np
import torch

LAZ_PATH = Path(__file__).with_name("Hawaii_points.laz")
CROP_SIZE = 500.0
IMG_RES = 512
DISK_RADIUS = 0.5  # Gaussian standard deviation in metres.


def load_crop(path, crop_size=CROP_SIZE, chunk_size=1_000_000):
    if crop_size <= 0 or chunk_size <= 0:
        raise ValueError("Crop size and chunk size must be positive.")
    crops = []
    with laspy.open(path) as reader:
        center = (reader.header.mins[:2] + reader.header.maxs[:2]) / 2
        for chunk in reader.chunk_iterator(chunk_size):
            x = np.asarray(chunk.x) - center[0]
            y = np.asarray(chunk.y) - center[1]
            mask = (np.abs(x) <= crop_size / 2) & (np.abs(y) <= crop_size / 2)
            if mask.any():
                crops.append(np.column_stack((x[mask], y[mask], chunk.z[mask])))
    if not crops:
        raise ValueError("The selected ROI contains no points.")
    return np.concatenate(crops).astype(np.float32), center


@torch.no_grad()
def render_height_map(
    points, crop_size=CROP_SIZE, resolution=IMG_RES, radius=DISK_RADIUS,
    device="cpu", tile_size=16, batch_size=1024,
):
    """Rasterize horizontal surfels with the authors' 2DGS compositing math."""
    if crop_size <= 0 or resolution <= 0 or radius <= 0:
        raise ValueError("Crop size, resolution, and Gaussian radius must be positive.")
    if tile_size <= 0 or batch_size <= 0:
        raise ValueError("Tile size and batch size must be positive.")
    points = torch.as_tensor(points, dtype=torch.float32, device=device)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ValueError("Points must be a nonempty (N, 3) array.")
    if not torch.isfinite(points).all().item():
        raise ValueError("Point coordinates must be finite.")

    points = points[torch.argsort(points[:, 2], descending=True)]
    pixel_size = crop_size / resolution
    # Eq. 11's low-pass filter reduces to a minimum footprint for these disks.
    sigma = max(radius, pixel_size / np.sqrt(2))
    support = 3 * sigma
    coordinates = (torch.arange(resolution, device=device) + 0.5) * pixel_size
    xs = coordinates - crop_size / 2
    ys = crop_size / 2 - coordinates
    height = torch.full((resolution, resolution), float("nan"), device=device)
    coverage = torch.zeros_like(height)

    for row in range(0, resolution, tile_size):
        for col in range(0, resolution, tile_size):
            tile_x = xs[col:col + tile_size]
            tile_y = ys[row:row + tile_size]
            candidates = points[
                (points[:, 0] >= tile_x[0] - support)
                & (points[:, 0] <= tile_x[-1] + support)
                & (points[:, 1] >= tile_y[-1] - support)
                & (points[:, 1] <= tile_y[0] + support)
            ]
            if len(candidates) == 0:
                continue
            yy, xx = torch.meshgrid(tile_y, tile_x, indexing="ij")
            pixels = torch.stack((xx.flatten(), yy.flatten()), dim=-1)
            transparency = torch.ones(len(pixels), device=device)
            elevation_sum = torch.zeros_like(transparency)
            alpha_sum = torch.zeros_like(transparency)
            reference_z = candidates[0, 2]

            for batch in candidates.split(batch_size):
                # Orthographic rays meet horizontal disks at each pixel's XY.
                local = (pixels[None] - batch[:, None, :2]) / sigma
                distance_squared = local.square().sum(dim=-1)
                alpha = 0.95 * torch.exp(-0.5 * distance_squared)
                alpha *= distance_squared < 9
                remaining = (1 - alpha).cumprod(dim=0)
                before = torch.cat((torch.ones_like(remaining[:1]), remaining[:-1]))
                weights = transparency[None] * before * alpha
                elevation_sum += ((batch[:, 2] - reference_z)[:, None] * weights).sum(0)
                alpha_sum += weights.sum(0)
                transparency *= remaining[-1]

            shape = (len(tile_y), len(tile_x))
            tile_height = reference_z + elevation_sum / alpha_sum.clamp_min(1e-8)
            tile_height[alpha_sum < 0.1] = float("nan")
            height[row:row + len(tile_y), col:col + len(tile_x)] = tile_height.reshape(shape)
            coverage[row:row + len(tile_y), col:col + len(tile_x)] = alpha_sum.reshape(shape)
    return height.cpu().numpy(), coverage.cpu().numpy()


def main():
    device = "mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Selected device: {device}")
    print(f"Loading a {CROP_SIZE:g} m square ROI from {LAZ_PATH.name}...")
    points, center = load_crop(LAZ_PATH)
    print(f"ROI center: {center}; points after crop: {len(points):,}")
    height_map, coverage = render_height_map(points, device=device)
    valid = np.isfinite(height_map)
    if not valid.any():
        raise RuntimeError("Rendering produced no sufficiently covered pixels.")
    print(f"Covered pixels: {valid.mean():.1%}; maximum coverage: {coverage.max():.3f}")

    plt.figure(figsize=(8, 8))
    plt.imshow(
        height_map, cmap="terrain",
        extent=(-CROP_SIZE / 2, CROP_SIZE / 2, -CROP_SIZE / 2, CROP_SIZE / 2),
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


if __name__ == "__main__":
    main()
