import laspy
import numpy as np
import torch
import matplotlib.pyplot as plt

# ==========================================
# 1. CONFIGURATION
# ==========================================
LAZ_PATH = "Hawaii_points.laz"
CROP_SIZE = 100.0        # Width/height of the square crop in meters (centered on cloud)
IMG_RES = 512            # Output height map resolution (512x512 pixels)
DISK_RADIUS = 0.5        # Radius of each 2D Gaussian disk in meters (adjust to point spacing)
CAMERA_HEIGHT = 10000.0  # High altitude + narrow FOV approximates an orthographic camera

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print(f"Selected device: {device}")

# gsplat's 2DGS rasterizer uses CUDA kernels, not PyTorch MPS operations.
if device.type != "cuda":
    raise RuntimeError(
        f"Selected device '{device}' cannot run gsplat.rasterization_2dgs. "
        "This renderer requires an NVIDIA GPU with CUDA; Apple Metal/MPS "
        "and CPU rendering require a different rasterizer."
    )

from gsplat import rasterization_2dgs

# ==========================================
# 2. LOAD & CROP .LAZ POINT CLOUD
# ==========================================
print(f"Loading {LAZ_PATH}...")
las = laspy.read(LAZ_PATH)
pts = np.vstack((las.x, las.y, las.z)).T

# Center X and Y around (0, 0) for numerical stability
xy_center = pts[:, :2].mean(axis=0)
pts[:, 0] -= xy_center[0]
pts[:, 1] -= xy_center[1]

# Crop to a square bounding box around the center
half_box = CROP_SIZE / 2.0
mask = (
    (pts[:, 0] >= -half_box) & (pts[:, 0] <= half_box) &
    (pts[:, 1] >= -half_box) & (pts[:, 1] <= half_box)
)
pts = pts[mask]
print(f"Points after crop: {len(pts):,}")

# ==========================================
# 3. INITIALIZE 2D GAUSSIANS (SURFELS)
# ==========================================
N = len(pts)
means = torch.tensor(pts, dtype=torch.float32, device=device)

# Flat horizontal disks facing straight up (+Z) using identity quaternions (w, x, y, z)
quats = torch.zeros((N, 4), dtype=torch.float32, device=device)
quats[:, 0] = 1.0  

# 2DGS uses 3 scale components where the 3rd (Z) is flat/ignored
scales = torch.full((N, 3), DISK_RADIUS, dtype=torch.float32, device=device)
scales[:, 2] = 0.001

# Solid opacity so disks form a continuous surface
opacities = torch.full((N,), 0.95, dtype=torch.float32, device=device)

# Store normalized height (0 to 1) in the Red channel so we can render height directly
z_min, z_max = means[:, 2].min(), means[:, 2].max()
norm_z = (means[:, 2] - z_min) / (z_max - z_min + 1e-6)
colors = torch.stack([norm_z, norm_z, norm_z], dim=-1).unsqueeze(0)  # Shape: [1, N, 3]

# ==========================================
# 4. SETUP TOP-DOWN CAMERA (NEAR-ORTHOGRAPHIC)
# ==========================================
# Camera sits at (0, 0, CAMERA_HEIGHT) looking straight down (-Z)
# OpenCV camera convention: +X right, +Y down, +Z forward (into the ground)
viewmat = torch.tensor([
    [1.0,  0.0,  0.0, 0.0],
    [0.0, -1.0,  0.0, 0.0],
    [0.0,  0.0, -1.0, CAMERA_HEIGHT],
    [0.0,  0.0,  0.0, 1.0]
], dtype=torch.float32, device=device).unsqueeze(0)  # Shape: [1, 4, 4]

# Focal length calculated so CROP_SIZE maps cleanly to IMG_RES at CAMERA_HEIGHT
focal = (IMG_RES * CAMERA_HEIGHT) / CROP_SIZE
K = torch.tensor([
    [focal, 0.0,   IMG_RES / 2.0],
    [0.0,   focal, IMG_RES / 2.0],
    [0.0,   0.0,   1.0]
], dtype=torch.float32, device=device).unsqueeze(0)  # Shape: [1, 3, 3]

# ==========================================
# 5. RENDER 2DGS HEIGHT MAP
# ==========================================
with torch.no_grad():
    render_colors, render_alphas, _, _, _, median_depth, _ = rasterization_2dgs(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors,
        viewmats=viewmat,
        Ks=K,
        width=IMG_RES,
        height=IMG_RES,
        near_plane=CAMERA_HEIGHT - 1000.0,
        far_plane=CAMERA_HEIGHT + 1000.0,
        render_mode="RGB+ED",  # Renders RGB + Expected Depth
    )

# Convert depth back into real-world Z elevation (meters)
# render_colors[..., 3] contains Expected Depth when render_mode="RGB+ED"
expected_depth = render_colors[0, :, :, 3].cpu().numpy()
alpha_mask = render_alphas[0, :, :, 0].cpu().numpy()

height_map = CAMERA_HEIGHT - expected_depth
height_map[alpha_mask < 0.1] = np.nan  # Mask out empty background pixels

# Save and display result
plt.figure(figsize=(8, 8))
plt.imshow(height_map, cmap="terrain")
plt.colorbar(label="Elevation (m)")
plt.title("2DGS Orthographic Height Map")
plt.axis("off")
plt.tight_layout()
plt.savefig("height_map.png", dpi=200)
print("Saved height_map.png!")
