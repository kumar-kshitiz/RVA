import json
import os
from pathlib import Path

import cv2
import numpy as np

# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

ROOM_IMAGE = Path(
    os.getenv("ROOM_IMAGE", ROOT / "data" / "rooms" / "room.webp")
)

MATERIAL_IMAGE = Path(
    os.getenv("MATERIAL_IMAGE", ROOT / "data" / "materials" / "carpet_material.jpg")
)

GEOMETRY_FILE = (
    ROOT
    / "output"
    / "02_moge"
    / "geometry.npz"
)

FLOOR_PLANE_FILE = (
    ROOT
    / "output"
    / "03_floor_plane"
    / "floor_plane.json"
)

SAM_OUTPUT = (
    ROOT
    / "output"
    / "01_sam3"
)

OUTPUT_DIR = (
    ROOT
    / "output"
    / "04d_carpet_material"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# SETTINGS
# ============================================================

# Physical size represented by ONE repeat of carpet_material.jpg.
#
# For a generic repeating carpet pattern:
#
# 0.50m x 0.50m
#
# If the uploaded image represents an entire rug instead,
# see the note after this script.

MATERIAL_WIDTH_M = 0.50
MATERIAL_HEIGHT_M = 0.50


# Rotate carpet texture relative to room.
#
# 0   = follows floor direction
# 90  = rotate by quarter turn

MATERIAL_ROTATION_DEG = 0.0


# Inward-only anti-aliasing.
EDGE_FEATHER_PX = 1.5


# Preserve large-scale original rug/carpet illumination.
PRESERVE_SHADING = True


# Protect objects sitting on top of the carpet.
PROTECT_CLASSES = [
    "sofa",
    "chair",
    "table",
    "bed",
    "plant",
    "cabinet",
    "ottoman",
]


# ============================================================
# HELPERS
# ============================================================

def normalize(vector):
    vector = np.asarray(
        vector,
        dtype=np.float64,
    )

    length = np.linalg.norm(
        vector
    )

    if length < 1e-10:
        raise ValueError(
            "Cannot normalize zero vector."
        )

    return vector / length


def load_mask(
    path,
    width,
    height,
):
    mask = cv2.imread(
        str(path),
        cv2.IMREAD_GRAYSCALE,
    )

    if mask is None:
        return None

    if mask.shape != (
        height,
        width,
    ):
        mask = cv2.resize(
            mask,
            (
                width,
                height,
            ),
            interpolation=cv2.INTER_NEAREST,
        )

    return mask > 127


def build_inward_alpha(
    mask,
    feather_px,
):
    mask_u8 = (
        mask.astype(
            np.uint8
        )
        * 255
    )

    distance = cv2.distanceTransform(
        mask_u8,
        cv2.DIST_L2,
        5,
    )

    alpha = np.clip(
        distance
        / max(
            feather_px,
            1e-6,
        ),
        0.0,
        1.0,
    )

    alpha[
        ~mask
    ] = 0.0

    return alpha.astype(
        np.float32
    )


def apply_original_shading(
    mapped,
    original,
    mask,
):
    """
    Temporary lighting preservation.

    This is NOT our final Phase-5 lighting system.

    It only keeps broad illumination/shadows so the
    replacement does not look completely flat.
    """

    original_float = (
        original.astype(
            np.float32
        )
        / 255.0
    )


    # BGR luminance
    luminance = (
        original_float[..., 2] * 0.2126
        +
        original_float[..., 1] * 0.7152
        +
        original_float[..., 0] * 0.0722
    )


    # Large-scale lighting.
    large_scale = cv2.GaussianBlur(
        luminance,
        (0, 0),
        sigmaX=35,
        sigmaY=35,
    )


    selected = large_scale[
        mask
    ]


    if len(selected) == 0:
        return mapped


    reference = np.median(
        selected
    )


    lighting = (
        large_scale
        / max(
            reference,
            1e-5,
        )
    )


    lighting = np.clip(
        lighting,
        0.60,
        1.40,
    )


    # Medium-scale shadow/detail.
    medium_scale = cv2.GaussianBlur(
        luminance,
        (0, 0),
        sigmaX=8,
        sigmaY=8,
    )


    local_detail = (
        medium_scale
        / np.maximum(
            large_scale,
            1e-4,
        )
    )


    local_detail = np.clip(
        local_detail,
        0.80,
        1.20,
    )


    lighting *= np.power(
        local_detail,
        0.35,
    )


    mapped_float = (
        mapped.astype(
            np.float32
        )
    )


    mapped_float *= (
        lighting[
            :,
            :,
            None,
        ]
    )


    return np.clip(
        mapped_float,
        0,
        255,
    ).astype(
        np.uint8
    )


# ============================================================
# START
# ============================================================

print()
print("=" * 72)
print("CARPET / RUG MATERIAL REPLACEMENT")
print("=" * 72)


# ============================================================
# LOAD ROOM
# ============================================================

room = cv2.imread(
    str(ROOM_IMAGE),
    cv2.IMREAD_COLOR,
)

if room is None:
    raise RuntimeError(
        f"Could not load room:\n{ROOM_IMAGE}"
    )

height, width = (
    room.shape[:2]
)

print()
print(
    "Room:",
    width,
    "x",
    height,
)


# ============================================================
# LOAD MATERIAL
# ============================================================

material = cv2.imread(
    str(MATERIAL_IMAGE),
    cv2.IMREAD_COLOR,
)

if material is None:
    raise RuntimeError(
        "\nCould not load carpet material:\n"
        f"{MATERIAL_IMAGE}\n\n"
        "Put carpet_material.jpg inside data/materials/"
    )

material_h, material_w = (
    material.shape[:2]
)

print()
print(
    "Material:",
    material_w,
    "x",
    material_h,
)

print(
    "Physical repeat:",
    MATERIAL_WIDTH_M,
    "m x",
    MATERIAL_HEIGHT_M,
    "m",
)


# ============================================================
# LOAD CARPET + RUG MASKS
# ============================================================

carpet_mask = np.zeros(
    (
        height,
        width,
    ),
    dtype=bool,
)


for class_name in [
    "carpet",
    "rug",
]:

    path = (
        SAM_OUTPUT
        / class_name
        / "union.png"
    )

    mask = load_mask(
        path,
        width,
        height,
    )

    if mask is None:
        print(
            class_name,
            ": mask not found"
        )

        continue


    pixels = int(
        mask.sum()
    )

    print(
        class_name,
        ":",
        pixels,
        "pixels",
    )


    carpet_mask |= mask


if carpet_mask.sum() == 0:
    raise RuntimeError(
        "Neither carpet nor rug was detected by SAM3."
    )


# ============================================================
# LOAD GEOMETRY
# ============================================================

geometry = np.load(
    GEOMETRY_FILE
)

points = geometry[
    "points"
].astype(
    np.float32
)

valid_geometry = geometry[
    "valid_mask"
].astype(
    bool
)


carpet_mask &= (
    valid_geometry
)


# ============================================================
# PROTECT OBJECTS ON TOP OF CARPET
# ============================================================

print()
print(
    "Protecting furniture..."
)


protect_mask = np.zeros(
    (
        height,
        width,
    ),
    dtype=bool,
)


for class_name in PROTECT_CLASSES:

    path = (
        SAM_OUTPUT
        / class_name
        / "union.png"
    )

    object_mask = load_mask(
        path,
        width,
        height,
    )

    if object_mask is None:
        continue


    print(
        " ",
        class_name,
        ":",
        int(
            object_mask.sum()
        ),
        "pixels",
    )


    protect_mask |= (
        object_mask
    )


# Small safety dilation so new carpet never leaks
# around chair/table/sofa boundaries.

protect_mask = (
    cv2.dilate(
        (
            protect_mask.astype(
                np.uint8
            )
            * 255
        ),
        np.ones(
            (5, 5),
            np.uint8,
        ),
        iterations=1,
    )
    > 0
)


carpet_mask &= (
    ~protect_mask
)


# ============================================================
# CLEAN MASK
# ============================================================

carpet_u8 = (
    carpet_mask.astype(
        np.uint8
    )
    * 255
)


carpet_u8 = cv2.morphologyEx(
    carpet_u8,
    cv2.MORPH_OPEN,
    np.ones(
        (3, 3),
        np.uint8,
    ),
)


carpet_mask = (
    carpet_u8
    > 0
)


print()
print(
    "Final replaceable carpet pixels:",
    int(
        carpet_mask.sum()
    ),
)


# ============================================================
# LOAD FLOOR COORDINATE SYSTEM
# ============================================================

with open(
    FLOOR_PLANE_FILE,
    "r",
    encoding="utf-8",
) as file:

    floor_data = json.load(
        file
    )


origin = np.asarray(
    floor_data[
        "plane"
    ][
        "origin"
    ],
    dtype=np.float64,
)


u_axis = normalize(
    floor_data[
        "basis"
    ][
        "u_axis"
    ]
)


v_axis = normalize(
    floor_data[
        "basis"
    ][
        "v_axis"
    ]
)


print()
print(
    "Using floor UV coordinate system."
)


# ============================================================
# METRIC UV FROM MOGE POINTS
# ============================================================

px = points[
    ...,
    0
].astype(
    np.float64
)

py = points[
    ...,
    1
].astype(
    np.float64
)

pz = points[
    ...,
    2
].astype(
    np.float64
)


dx = (
    px - origin[0]
)

dy = (
    py - origin[1]
)

dz = (
    pz - origin[2]
)


u = (
    dx * u_axis[0]
    +
    dy * u_axis[1]
    +
    dz * u_axis[2]
)


v = (
    dx * v_axis[0]
    +
    dy * v_axis[1]
    +
    dz * v_axis[2]
)


# ============================================================
# ROTATION
# ============================================================

angle = np.deg2rad(
    MATERIAL_ROTATION_DEG
)

cos_a = np.cos(
    angle
)

sin_a = np.sin(
    angle
)


u_rot = (
    cos_a * u
    -
    sin_a * v
)


v_rot = (
    sin_a * u
    +
    cos_a * v
)


# ============================================================
# REPEATING MATERIAL COORDINATES
# ============================================================

material_u = np.mod(
    u_rot
    / MATERIAL_WIDTH_M,
    1.0,
)


material_v = np.mod(
    v_rot
    / MATERIAL_HEIGHT_M,
    1.0,
)


map_x = (
    material_u
    * (
        material_w - 1
    )
).astype(
    np.float32
)


map_y = (
    material_v
    * (
        material_h - 1
    )
).astype(
    np.float32
)


# ============================================================
# SAMPLE CARPET MATERIAL
# ============================================================

mapped_material = cv2.remap(
    material,
    map_x,
    map_y,
    interpolation=cv2.INTER_LINEAR,
    borderMode=cv2.BORDER_WRAP,
)


# ============================================================
# PRESERVE ORIGINAL CARPET SHADING
# ============================================================

if PRESERVE_SHADING:

    print()
    print(
        "Preserving original carpet shading..."
    )

    mapped_material = (
        apply_original_shading(
            mapped_material,
            room,
            carpet_mask,
        )
    )


# ============================================================
# INWARD ALPHA
# ============================================================

alpha = build_inward_alpha(
    carpet_mask,
    EDGE_FEATHER_PX,
)


alpha3 = alpha[
    :,
    :,
    None,
]


# ============================================================
# COMPOSITE
# ============================================================

result = (
    room.astype(
        np.float32
    )
    * (
        1.0 - alpha3
    )
    +
    mapped_material.astype(
        np.float32
    )
    * alpha3
)


result = np.clip(
    result,
    0,
    255,
).astype(
    np.uint8
)


# ============================================================
# DEBUG RAW MATERIAL
# ============================================================

raw_material = np.zeros_like(
    mapped_material
)

raw_material[
    carpet_mask
] = mapped_material[
    carpet_mask
]


cv2.imwrite(
    str(
        OUTPUT_DIR
        / "mapped_carpet.png"
    ),
    raw_material,
)


# ============================================================
# SAVE MASK
# ============================================================

cv2.imwrite(
    str(
        OUTPUT_DIR
        / "carpet_mask.png"
    ),
    (
        carpet_mask.astype(
            np.uint8
        )
        * 255
    ),
)


# ============================================================
# SAVE FINAL
# ============================================================

output_path = (
    OUTPUT_DIR
    / "carpet_material.jpg"
)


cv2.imwrite(
    str(output_path),
    result,
    [
        cv2.IMWRITE_JPEG_QUALITY,
        97,
    ],
)


print()
print("=" * 72)
print("CARPET REPLACEMENT COMPLETE")
print("=" * 72)

print()
print(
    "Final:"
)
print(
    output_path
)

print()
print(
    "Mask:"
)
print(
    OUTPUT_DIR
    / "carpet_mask.png"
)

print()
print(
    "Raw mapped material:"
)
print(
    OUTPUT_DIR
    / "mapped_carpet.png"
)
