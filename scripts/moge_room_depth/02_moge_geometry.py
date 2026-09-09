import sys
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
MOGE_ROOT = ROOT / "third_party" / "MoGe"
if str(MOGE_ROOT) not in sys.path:
    sys.path.insert(0, str(MOGE_ROOT))

import cv2
import numpy as np
import torch

from config import ROOM_IMAGE as DEFAULT_ROOM_IMAGE
# ============================================================
# PATHS
# ============================================================

OUTPUT_DIR = (
    ROOT
    / "output"
    / "02_moge"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


REQUEST_ROOM_IMAGE = os.environ.get(
    "ROOM_IMAGE",
    "",
).strip()

ROOM_IMAGE = (
    Path(REQUEST_ROOM_IMAGE)
    .expanduser()
    .resolve()
    if REQUEST_ROOM_IMAGE
    else DEFAULT_ROOM_IMAGE
)

# ============================================================
# CUDA
# ============================================================

print()
print("=" * 70)
print("PHASE 2 - MOGE-2 ROOM GEOMETRY")
print("=" * 70)

if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA is not available. "
        "Do not continue until CUDA works."
    )

device = torch.device("cuda")

print("GPU:", torch.cuda.get_device_name(0))

print(
    "VRAM:",
    round(
        torch.cuda.get_device_properties(0).total_memory
        / (1024 ** 3),
        2,
    ),
    "GB",
)


# ============================================================
# LOAD IMAGE
# ============================================================

if not ROOM_IMAGE.exists():
    raise FileNotFoundError(
        f"Room image not found:\n{ROOM_IMAGE}"
    )

image_bgr = cv2.imread(
    str(ROOM_IMAGE),
    cv2.IMREAD_COLOR,
)

if image_bgr is None:
    raise RuntimeError(
        f"OpenCV could not read:\n{ROOM_IMAGE}"
    )


image_rgb = cv2.cvtColor(
    image_bgr,
    cv2.COLOR_BGR2RGB,
)

height, width = image_rgb.shape[:2]

print()
print("Room image:")
print(ROOM_IMAGE)
print("Resolution:", width, "x", height)


# ============================================================
# IMAGE -> TORCH TENSOR
# ============================================================

input_tensor = torch.from_numpy(
    image_rgb
).to(
    device=device,
    dtype=torch.float32,
)

input_tensor = (
    input_tensor
    .permute(2, 0, 1)
    / 255.0
)

print("Tensor:", tuple(input_tensor.shape))


# ============================================================
# USE SERVER-OWNED MOGE
# ============================================================

print()
if "model" not in globals():
    raise RuntimeError(
        "MoGe model was not provided by the persistent API worker. "
        "Start api.py instead of running this geometry script directly."
    )
print("Using the MoGe-2 model already loaded by the API server.")


# ============================================================
# INFERENCE
# ============================================================

print()
print("Running geometry estimation...")


with torch.inference_mode():

    output = model.infer(
        input_tensor
    )


print("Inference complete.")


# ============================================================
# EXTRACT OUTPUTS
# ============================================================

required_keys = [
    "points",
    "depth",
    "mask",
    "intrinsics",
]

for key in required_keys:

    if key not in output:

        raise RuntimeError(
            f"MoGe output does not contain '{key}'. "
            f"Available keys: {list(output.keys())}"
        )


points = (
    output["points"]
    .detach()
    .float()
    .cpu()
    .numpy()
)

depth = (
    output["depth"]
    .detach()
    .float()
    .cpu()
    .numpy()
)

valid_mask = (
    output["mask"]
    .detach()
    .cpu()
    .numpy()
    .astype(bool)
)

intrinsics = (
    output["intrinsics"]
    .detach()
    .float()
    .cpu()
    .numpy()
)


normals = None

if "normal" in output:

    normals = (
        output["normal"]
        .detach()
        .float()
        .cpu()
        .numpy()
    )


# ============================================================
# VERIFY SHAPES
# ============================================================

print()
print("OUTPUT SHAPES")
print("-" * 70)

print("points:     ", points.shape)
print("depth:      ", depth.shape)
print("valid mask: ", valid_mask.shape)
print("intrinsics: ", intrinsics.shape)

if normals is not None:
    print("normals:    ", normals.shape)
else:
    print("normals:     NOT RETURNED")


if points.shape[:2] != (height, width):

    raise RuntimeError(
        "Point-map resolution does not match input image."
    )


if depth.shape[:2] != (height, width):

    raise RuntimeError(
        "Depth resolution does not match input image."
    )


# ============================================================
# CAMERA INFORMATION
# ============================================================

print()
print("CAMERA INTRINSICS")
print("-" * 70)
print(intrinsics)


# ============================================================
# VALID GEOMETRY STATISTICS
# ============================================================

finite_depth = np.isfinite(depth)

geometry_valid = (
    valid_mask
    & finite_depth
    & (depth > 0)
)


valid_count = int(
    geometry_valid.sum()
)

total_count = (
    height * width
)

valid_percentage = (
    valid_count
    / total_count
    * 100.0
)


print()
print("GEOMETRY")
print("-" * 70)

print(
    "Valid pixels:",
    valid_count,
    "/",
    total_count,
)

print(
    "Valid percentage:",
    f"{valid_percentage:.2f}%",
)


if valid_count == 0:

    raise RuntimeError(
        "MoGe returned no valid depth pixels."
    )


valid_depth_values = depth[
    geometry_valid
]


print(
    "Depth minimum:",
    float(
        np.percentile(
            valid_depth_values,
            1,
        )
    ),
)

print(
    "Depth median:",
    float(
        np.median(
            valid_depth_values
        )
    ),
)

print(
    "Depth maximum:",
    float(
        np.percentile(
            valid_depth_values,
            99,
        )
    ),
)


# ============================================================
# SAVE RAW GEOMETRY
# ============================================================

geometry_file = (
    OUTPUT_DIR
    / "geometry.npz"
)


save_data = {
    "points": points.astype(
        np.float32
    ),
    "depth": depth.astype(
        np.float32
    ),
    "valid_mask": valid_mask,
    "intrinsics": intrinsics.astype(
        np.float32
    ),
}


if normals is not None:

    save_data["normals"] = (
        normals.astype(
            np.float32
        )
    )


np.savez_compressed(
    geometry_file,
    **save_data,
)


print()
print("Saved raw geometry:")
print(geometry_file)


# ============================================================
# SAVE VALID MASK
# ============================================================

valid_preview = (
    geometry_valid.astype(
        np.uint8
    )
    * 255
)


cv2.imwrite(
    str(
        OUTPUT_DIR
        / "valid_mask.png"
    ),
    valid_preview,
)


# ============================================================
# DEPTH VISUALIZATION
# ============================================================

depth_low = np.percentile(
    valid_depth_values,
    2,
)

depth_high = np.percentile(
    valid_depth_values,
    98,
)


depth_normalized = (
    depth - depth_low
) / (
    depth_high
    - depth_low
    + 1e-8
)


depth_normalized = np.clip(
    depth_normalized,
    0.0,
    1.0,
)


# Nearby = brighter for easier visual inspection.
depth_normalized = (
    1.0
    - depth_normalized
)


depth_preview = (
    depth_normalized
    * 255.0
).astype(
    np.uint8
)


depth_preview[
    ~geometry_valid
] = 0


depth_colored = cv2.applyColorMap(
    depth_preview,
    cv2.COLORMAP_TURBO,
)


cv2.imwrite(
    str(
        OUTPUT_DIR
        / "depth.png"
    ),
    depth_colored,
)


# ============================================================
# NORMAL VISUALIZATION
# ============================================================

if normals is not None:

    normal_preview = (
        normals + 1.0
    ) * 0.5

    normal_preview = np.clip(
        normal_preview,
        0.0,
        1.0,
    )

    normal_preview = (
        normal_preview
        * 255.0
    ).astype(
        np.uint8
    )


    normal_preview[
        ~geometry_valid
    ] = 0


    normal_preview_bgr = (
        cv2.cvtColor(
            normal_preview,
            cv2.COLOR_RGB2BGR,
        )
    )


    cv2.imwrite(
        str(
            OUTPUT_DIR
            / "normals.png"
        ),
        normal_preview_bgr,
    )


# ============================================================
# POINT MAP SANITY CHECK
# ============================================================

valid_points = points[
    geometry_valid
]


point_min = np.percentile(
    valid_points,
    1,
    axis=0,
)

point_median = np.median(
    valid_points,
    axis=0,
)

point_max = np.percentile(
    valid_points,
    99,
    axis=0,
)


print()
print("3D POINT STATISTICS")
print("-" * 70)

print("1%:    ", point_min)
print("median:", point_median)
print("99%:   ", point_max)


# ============================================================
# FINISHED
# ============================================================

print()
print("=" * 70)
print("PHASE 2 COMPLETE")
print("=" * 70)

print()
print("Check these files:")

print(
    OUTPUT_DIR
    / "depth.png"
)

if normals is not None:

    print(
        OUTPUT_DIR
        / "normals.png"
    )

print(
    OUTPUT_DIR
    / "valid_mask.png"
)

print(
    geometry_file
)

print()
print(
    "Do NOT start material replacement yet."
)
