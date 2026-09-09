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
    os.getenv("MATERIAL_IMAGE", ROOT / "data" / "materials" / "sofa_material2.jpg")
)

GEOMETRY_FILE = (
    ROOT
    / "output"
    / "02_moge"
    / "geometry.npz"
)

SOFA_DIR = (
    ROOT
    / "output"
    / "01_sam3"
    / "sofa"
)

OUTPUT_DIR = (
    ROOT
    / "output"
    / "04c_sofa_material"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# SETTINGS
# ============================================================

# Physical repeat size of upholstery texture.
#
# For generic fabric, start around 20-30 cm.

TEXTURE_WIDTH_M = 0.85
TEXTURE_HEIGHT_M = 0.85


EDGE_FEATHER_PX = 1.5


# Larger value makes projection transitions sharper.
#
# 1 = soft
# 4 = usually good
# 8 = sharp

TRIPLANAR_SHARPNESS = 4.0


# Preserve original sofa shading.
PRESERVE_SHADING = True


# ============================================================
# HELPERS
# ============================================================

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


def resize_geometry_map(
    array,
    width,
    height,
    interpolation,
):
    if array.shape[:2] == (
        height,
        width,
    ):
        return array

    return cv2.resize(
        array,
        (
            width,
            height,
        ),
        interpolation=interpolation,
    )


def inward_alpha(
    mask,
    feather,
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
        distance / feather,
        0.0,
        1.0,
    )

    alpha[
        ~mask
    ] = 0.0

    return alpha.astype(
        np.float32
    )


def sample_projection(
    texture,
    coord_u,
    coord_v,
):
    texture_h, texture_w = (
        texture.shape[:2]
    )

    uu = np.mod(
        coord_u
        / TEXTURE_WIDTH_M,
        1.0,
    )

    vv = np.mod(
        coord_v
        / TEXTURE_HEIGHT_M,
        1.0,
    )

    map_x = (
        uu
        * (
            texture_w - 1
        )
    ).astype(np.float32)

    map_y = (
        vv
        * (
            texture_h - 1
        )
    ).astype(np.float32)

    return cv2.remap(
        texture,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_WRAP,
    )


def apply_original_shading(
    mapped,
    original,
    mask,
):
    """
    Retain large-scale original sofa lighting.

    This is intentionally conservative.
    We'll build a more physically meaningful lighting
    system later.
    """

    original_float = (
        original.astype(
            np.float32
        )
        / 255.0
    )


    # BGR luminance approximation.

    luminance = (
        original_float[..., 2] * 0.2126
        +
        original_float[..., 1] * 0.7152
        +
        original_float[..., 0] * 0.0722
    )


    # Large-scale shape illumination.

    low_frequency = cv2.GaussianBlur(
        luminance,
        (0, 0),
        sigmaX=25,
        sigmaY=25,
    )


    values = low_frequency[
        mask
    ]


    if len(values) == 0:
        return mapped


    reference = np.median(
        values
    )


    lighting = (
        low_frequency
        / max(
            reference,
            1e-5,
        )
    )


    lighting = np.clip(
        lighting,
        0.55,
        1.45,
    )


    # Preserve some smaller cushion/fold structure.

    medium = cv2.GaussianBlur(
        luminance,
        (0, 0),
        sigmaX=6,
        sigmaY=6,
    )


    detail = (
        luminance
        / np.maximum(
            medium,
            1e-4,
        )
    )


    detail = np.clip(
        detail,
        0.80,
        1.20,
    )


    lighting = (
        lighting
        * np.power(
            detail,
            0.45,
        )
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
    ).astype(np.uint8)


# ============================================================
# LOAD ROOM
# ============================================================

print()
print("=" * 72)
print("SOFA CURVED MATERIAL REPLACEMENT")
print("=" * 72)

room = cv2.imread(
    str(ROOM_IMAGE)
)

if room is None:
    raise RuntimeError(
        "Could not load room."
    )

height, width = (
    room.shape[:2]
)


# ============================================================
# MATERIAL
# ============================================================

material = cv2.imread(
    str(MATERIAL_IMAGE)
)

if material is None:
    raise RuntimeError(
        "Could not load sofa material."
    )


# ============================================================
# GEOMETRY
# ============================================================

geometry = np.load(
    GEOMETRY_FILE
)

points = geometry[
    "points"
].astype(
    np.float32
)

normals = geometry[
    "normals"
].astype(
    np.float32
)

valid = geometry[
    "valid_mask"
].astype(
    bool
)


# MoGe output can be lower resolution than the room image.
# Resize geometry buffers once so all downstream masks align.
points = resize_geometry_map(
    points,
    width,
    height,
    cv2.INTER_LINEAR,
)

normals = resize_geometry_map(
    normals,
    width,
    height,
    cv2.INTER_LINEAR,
)

valid = (
    resize_geometry_map(
        valid.astype(np.uint8),
        width,
        height,
        cv2.INTER_NEAREST,
    )
    > 0
)


# Normalize normals.

normal_length = np.linalg.norm(
    normals,
    axis=2,
    keepdims=True,
)

normals = (
    normals
    / np.maximum(
        normal_length,
        1e-8,
    )
)


# ============================================================
# SOFA INSTANCES
# ============================================================

sofa_paths = sorted(
    SOFA_DIR.glob(
        "instance_*.png"
    )
)

if not sofa_paths:
    raise RuntimeError(
        "No SAM3 sofa instance masks found."
    )


print()
print(
    "Sofa instances:",
    len(sofa_paths),
)


# ============================================================
# BUILD TRIPLANAR PROJECTIONS
# ============================================================

print()
print(
    "Generating triplanar texture projections..."
)


x = points[..., 0]
y = points[..., 1]
z = points[..., 2]


# ------------------------------------------------------------
# Projection perpendicular to X:
#
# texture coordinates = Y,Z
# ------------------------------------------------------------

projection_x = sample_projection(
    material,
    z,
    y,
)


# ------------------------------------------------------------
# Projection perpendicular to Y:
#
# texture coordinates = X,Z
# ------------------------------------------------------------

projection_y = sample_projection(
    material,
    x,
    z,
)


# ------------------------------------------------------------
# Projection perpendicular to Z:
#
# texture coordinates = X,Y
# ------------------------------------------------------------

projection_z = sample_projection(
    material,
    x,
    y,
)


# ============================================================
# NORMAL-BASED BLENDING
# ============================================================

absolute_normals = np.abs(
    normals
)


weights = np.power(
    absolute_normals,
    TRIPLANAR_SHARPNESS,
)


weight_sum = np.sum(
    weights,
    axis=2,
    keepdims=True,
)


weights = (
    weights
    / np.maximum(
        weight_sum,
        1e-8,
    )
)


wx = weights[
    ...,
    0:1
]

wy = weights[
    ...,
    1:2
]

wz = weights[
    ...,
    2:3
]


mapped = (
    projection_x.astype(
        np.float32
    )
    * wx
    +
    projection_y.astype(
        np.float32
    )
    * wy
    +
    projection_z.astype(
        np.float32
    )
    * wz
)


mapped = np.clip(
    mapped,
    0,
    255,
).astype(np.uint8)


# ============================================================
# COMPOSITE EACH SOFA
# ============================================================

result = room.copy()


for index, sofa_path in enumerate(
    sofa_paths
):

    print()
    print(
        "Sofa",
        index,
        sofa_path.name,
    )


    sofa_mask = load_mask(
        sofa_path,
        width,
        height,
    )


    if sofa_mask is None:
        continue


    sofa_mask &= valid


    # Remove tiny SAM edge noise.

    sofa_mask = (
        cv2.morphologyEx(
            (
                sofa_mask.astype(
                    np.uint8
                )
                * 255
            ),
            cv2.MORPH_OPEN,
            np.ones(
                (3, 3),
                np.uint8,
            ),
        )
        > 0
    )


    sofa_material = (
        mapped.copy()
    )


    if PRESERVE_SHADING:

        sofa_material = (
            apply_original_shading(
                sofa_material,
                room,
                sofa_mask,
            )
        )


    alpha = inward_alpha(
        sofa_mask,
        EDGE_FEATHER_PX,
    )


    alpha3 = (
        alpha[
            :,
            :,
            None,
        ]
    )


    result = (
        result.astype(
            np.float32
        )
        * (
            1.0 - alpha3
        )
        +
        sofa_material.astype(
            np.float32
        )
        * alpha3
    )


    result = np.clip(
        result,
        0,
        255,
    ).astype(np.uint8)


    cv2.imwrite(
        str(
            OUTPUT_DIR
            / f"sofa_{index}_mask.png"
        ),
        (
            sofa_mask.astype(
                np.uint8
            )
            * 255
        ),
    )


# ============================================================
# SAVE RAW TRIPLANAR MATERIAL
# ============================================================

cv2.imwrite(
    str(
        OUTPUT_DIR
        / "triplanar_debug.jpg"
    ),
    mapped,
)


# ============================================================
# SAVE RESULT
# ============================================================

output_path = (
    OUTPUT_DIR
    / "sofa_material.jpg"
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
print("DONE")
print("=" * 72)

print()
print(output_path)

print()
print(
    "Remember: sofa rendering is approximate"
    " because the source photograph has no true"
    " upholstery UV map."
)
