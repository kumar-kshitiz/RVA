from pathlib import Path
import json
import os

import cv2
import numpy as np


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

ROOM_IMAGE = Path(
    os.environ.get(
        "ROOM_IMAGE",
        ROOT / "data" / "rooms" / "room.webp",
    )
)

GEOMETRY_NPZ = (
    ROOT
    / "output"
    / "02_moge"
    / "geometry.npz"
)

FLOOR_PLANE_JSON = (
    ROOT
    / "output"
    / "03_floor_plane"
    / "floor_plane.json"
)

FLOOR_MASK_PATH = (
    ROOT
    / "output"
    / "03_floor_plane"
    / "clean_floor_mask.png"
)

FLOOR_LAYOUT_JSON = (
    ROOT
    / "output"
    / "07_flooring_layout_v2"
    / "flooring_layout.json"
)

TEXTURED_TILE_PATH = (
    ROOT
    / "output"
    / "08_sam3_textured_flooring_v2"
    / "01_textured_tile.png"
)

OUTPUT_DIR = (
    ROOT
    / "output"
    / "09_room_floor_render"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# PRODUCT / INSTALLATION SCALE
# ============================================================
#
# You should set these to the real plank dimensions for the
# product whenever available.
#
# Example:
#   48 inch x 7 inch plank
#   -> 1.2192 m x 0.1778 m
#
# These numbers decide how large the repeated textured tile is
# in real room-space.

REAL_PLANK_LENGTH_M = 1.2192
REAL_PLANK_WIDTH_M = 0.1778


# ============================================================
# MAPPING OPTIONS
# ============================================================

# Shift the installation in plane-space if you want to nudge the
# pattern start point on the floor without changing geometry.
OFFSET_U_METERS = 0.0
OFFSET_V_METERS = 0.0

# Additional global scaling multiplier.
# > 1.0 means boards appear larger
# < 1.0 means boards appear smaller
GLOBAL_SCALE_MULTIPLIER = 1.0


# ============================================================
# SHADING / BLENDING
# ============================================================

# Preserve room lighting from the original floor.
PRESERVE_LOW_FREQUENCY_LIGHTING = True

# Blur radius for illumination estimation.
ILLUMINATION_BLUR_SIGMA = 35.0

# How strongly original room lighting affects final floor.
# 1.0 = full
# 0.0 = none
LIGHTING_STRENGTH = 0.95

# Clamp lighting to avoid extreme contrast changes.
LIGHTING_MIN = 0.72
LIGHTING_MAX = 1.28

# Edge softness on the floor mask.
MASK_BLUR_SIGMA = 2.0

# Slight texture sharpening after lighting.
TEXTURE_SHARPEN_AMOUNT = 0.18

# Preserve tiny original contact darkening a little.
PRESERVE_CONTACT_DARKENING = True
CONTACT_DARKENING_STRENGTH = 0.30
CONTACT_DARKENING_BLUR_SIGMA = 9.0


# ============================================================
# HELPERS
# ============================================================

def load_json(path):
    with open(
        path,
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def get_first(
    data,
    keys,
    default=None,
):
    for key in keys:
        if key in data:
            return data[key]
    return default


def recursive_find_first(
    obj,
    candidate_keys,
):
    """
    Recursively search nested dict/list structures for the first
    matching key.
    """
    if isinstance(obj, dict):
        for key in candidate_keys:
            if key in obj:
                return obj[key]

        for value in obj.values():
            found = recursive_find_first(
                value,
                candidate_keys,
            )
            if found is not None:
                return found

    elif isinstance(obj, list):
        for item in obj:
            found = recursive_find_first(
                item,
                candidate_keys,
            )
            if found is not None:
                return found

    return None


def collect_dict_paths(
    obj,
    prefix="root",
    max_depth=3,
    depth=0,
):
    """
    Small debug helper to show available JSON structure when a key
    is missing.
    """
    paths = []

    if depth > max_depth:
        return paths

    if isinstance(obj, dict):
        for key, value in obj.items():
            current = f"{prefix}.{key}"
            paths.append(current)

            if isinstance(value, (dict, list)):
                paths.extend(
                    collect_dict_paths(
                        value,
                        prefix=current,
                        max_depth=max_depth,
                        depth=depth + 1,
                    )
                )

    elif isinstance(obj, list):
        for index, value in enumerate(obj[:8]):
            current = f"{prefix}[{index}]"
            paths.append(current)

            if isinstance(value, (dict, list)):
                paths.extend(
                    collect_dict_paths(
                        value,
                        prefix=current,
                        max_depth=max_depth,
                        depth=depth + 1,
                    )
                )

    return paths


def to_vec3(value, name):
    arr = np.asarray(
        value,
        dtype=np.float32,
    ).reshape(-1)

    if arr.size != 3:
        raise RuntimeError(
            f"{name} must contain 3 values. Got: {value}"
        )

    return arr.astype(
        np.float32
    )


def normalize_vector(vec, name):
    vec = np.asarray(
        vec,
        dtype=np.float32,
    )

    norm = float(
        np.linalg.norm(
            vec
        )
    )

    if norm < 1e-8:
        raise RuntimeError(
            f"{name} has near-zero norm."
        )

    return vec / norm


def load_floor_plane():
    if not FLOOR_PLANE_JSON.exists():
        raise RuntimeError(
            "Missing floor plane json:\n"
            f"{FLOOR_PLANE_JSON}"
        )

    plane = load_json(
        FLOOR_PLANE_JSON
    )

    # --------------------------------------------------------
    # Search both top-level and nested keys because earlier
    # phase scripts may save the plane data in different JSON
    # structures.
    # --------------------------------------------------------

    origin_value = recursive_find_first(
        plane,
        [
            "origin",
            "plane_origin",
            "point_on_plane",
            "plane_point",
            "origin_3d",
            "plane_origin_world",
            "ransac_origin",
        ],
    )

    u_axis_value = recursive_find_first(
        plane,
        [
            "u_axis",
            "U_axis",
            "u",
            "u_dir",
            "u_direction",
            "u_basis",
            "u_vector",
        ],
    )

    v_axis_value = recursive_find_first(
        plane,
        [
            "v_axis",
            "V_axis",
            "v",
            "v_dir",
            "v_direction",
            "v_basis",
            "v_vector",
        ],
    )

    normal_value = recursive_find_first(
        plane,
        [
            "normal",
            "plane_normal",
            "n",
        ],
    )

    # --------------------------------------------------------
    # If basis/origin are stored inside nested structures named
    # like "plane" / "uv_basis", recursive search above should
    # already find them.
    # --------------------------------------------------------

    if origin_value is None or u_axis_value is None or v_axis_value is None:
        available = collect_dict_paths(
            plane,
            max_depth=4,
        )

        raise RuntimeError(
            "Could not find required floor-plane fields in floor_plane.json.\n\n"
            "Needed:\n"
            "  - origin / point_on_plane\n"
            "  - u_axis\n"
            "  - v_axis\n\n"
            f"Resolved values:\n"
            f"  origin: {origin_value}\n"
            f"  u_axis: {u_axis_value}\n"
            f"  v_axis: {v_axis_value}\n\n"
            "Available JSON paths (first few):\n"
            + "\n".join(available[:120])
        )

    origin = to_vec3(
        origin_value,
        "origin",
    )

    u_axis = to_vec3(
        u_axis_value,
        "u_axis",
    )

    v_axis = to_vec3(
        v_axis_value,
        "v_axis",
    )

    normal = None

    if normal_value is not None:
        try:
            normal = normalize_vector(
                to_vec3(
                    normal_value,
                    "normal",
                ),
                "normal",
            )
        except Exception:
            normal = None

    return {
        "origin":
            origin,

        "u_axis":
            normalize_vector(
                u_axis,
                "u_axis",
            ),

        "v_axis":
            normalize_vector(
                v_axis,
                "v_axis",
            ),

        "normal":
            normal,

        "raw":
            plane,
    }


def load_floor_layout():
    if not FLOOR_LAYOUT_JSON.exists():
        raise RuntimeError(
            "Missing flooring layout json:\n"
            f"{FLOOR_LAYOUT_JSON}"
        )

    layout = load_json(
        FLOOR_LAYOUT_JSON
    )

    tile = layout[
        "tile"
    ]

    canonical_width = int(
        tile.get(
            "canonical_horizontal_width_px",
            tile[
                "width_px"
            ],
        )
    )

    canonical_height = int(
        tile.get(
            "canonical_horizontal_height_px",
            tile[
                "height_px"
            ],
        )
    )

    output_rotation = tile.get(
        "output_rotation",
        "none",
    )

    row_count = int(
        tile[
            "row_count"
        ]
    )

    plank_length_px = int(
        tile[
            "plank_length_px"
        ]
    )

    plank_width_px = int(
        tile[
            "plank_width_px"
        ]
    )

    plank_lengths_across = int(
        round(
            canonical_width
            / float(
                plank_length_px
            )
        )
    )

    return {
        "canonical_width":
            canonical_width,

        "canonical_height":
            canonical_height,

        "output_rotation":
            output_rotation,

        "row_count":
            row_count,

        "plank_length_px":
            plank_length_px,

        "plank_width_px":
            plank_width_px,

        "plank_lengths_across":
            plank_lengths_across,
    }


def compute_tile_physical_size(layout_info):
    """
    The installer engine built one canonical horizontal tile where:

        X axis = several plank lengths
        Y axis = several plank widths (row count)

    Then Phase 07 may rotate the complete result if the source
    material orientation was vertical.

    Here we compute the REAL physical size of the final textured
    tile image that Phase 08 exported.
    """

    canonical_phys_w = (
        layout_info[
            "plank_lengths_across"
        ]
        * REAL_PLANK_LENGTH_M
    )

    canonical_phys_h = (
        layout_info[
            "row_count"
        ]
        * REAL_PLANK_WIDTH_M
    )

    if layout_info[
        "output_rotation"
    ] == "90_clockwise":
        final_phys_w = canonical_phys_h
        final_phys_h = canonical_phys_w
    else:
        final_phys_w = canonical_phys_w
        final_phys_h = canonical_phys_h

    final_phys_w *= GLOBAL_SCALE_MULTIPLIER
    final_phys_h *= GLOBAL_SCALE_MULTIPLIER

    return (
        float(
            final_phys_w
        ),
        float(
            final_phys_h
        ),
    )


def build_soft_mask(mask):
    mask_u8 = (
        mask.astype(
            np.uint8
        )
        * 255
    )

    blur_ksize = (
        0,
        0,
    )

    soft = cv2.GaussianBlur(
        mask_u8.astype(
            np.float32
        ) / 255.0,
        blur_ksize,
        sigmaX=MASK_BLUR_SIGMA,
        sigmaY=MASK_BLUR_SIGMA,
        borderType=cv2.BORDER_REPLICATE,
    )

    return np.clip(
        soft,
        0.0,
        1.0,
    )


def estimate_lighting(
    room_bgr,
    floor_mask,
):
    gray = cv2.cvtColor(
        room_bgr,
        cv2.COLOR_BGR2GRAY,
    ).astype(
        np.float32
    ) / 255.0

    illumination = cv2.GaussianBlur(
        gray,
        (
            0,
            0,
        ),
        sigmaX=ILLUMINATION_BLUR_SIGMA,
        sigmaY=ILLUMINATION_BLUR_SIGMA,
        borderType=cv2.BORDER_REFLECT,
    )

    if floor_mask.sum() == 0:
        median_value = float(
            np.median(
                illumination
            )
        )
    else:
        median_value = float(
            np.median(
                illumination[
                    floor_mask
                ]
            )
        )

    median_value = max(
        median_value,
        1e-5,
    )

    ratio = illumination / median_value
    ratio = np.clip(
        ratio,
        LIGHTING_MIN,
        LIGHTING_MAX,
    )

    # Blend with neutral 1.0 so user can control lighting effect.
    ratio = (
        1.0
        * (1.0 - LIGHTING_STRENGTH)
        +
        ratio * LIGHTING_STRENGTH
    )

    return ratio.astype(
        np.float32
    )


def estimate_contact_darkening(
    room_bgr,
    floor_mask,
):
    """
    Small local darkening map from original floor to preserve
    contact realism near furniture / edges.
    """
    gray = cv2.cvtColor(
        room_bgr,
        cv2.COLOR_BGR2GRAY,
    ).astype(
        np.float32
    ) / 255.0

    local = cv2.GaussianBlur(
        gray,
        (
            0,
            0,
        ),
        sigmaX=CONTACT_DARKENING_BLUR_SIGMA,
        sigmaY=CONTACT_DARKENING_BLUR_SIGMA,
        borderType=cv2.BORDER_REFLECT,
    )

    if floor_mask.sum() == 0:
        baseline = float(
            np.median(
                local
            )
        )
    else:
        baseline = float(
            np.median(
                local[
                    floor_mask
                ]
            )
        )

    baseline = max(
        baseline,
        1e-5,
    )

    ratio = local / baseline
    ratio = np.clip(
        ratio,
        0.75,
        1.10,
    )

    effect = (
        1.0
        - CONTACT_DARKENING_STRENGTH
        + CONTACT_DARKENING_STRENGTH * ratio
    )

    return effect.astype(
        np.float32
    )


def sharpen_image(image_bgr, amount):
    if amount <= 0.0:
        return image_bgr

    blur = cv2.GaussianBlur(
        image_bgr,
        (
            0,
            0,
        ),
        sigmaX=1.0,
        sigmaY=1.0,
        borderType=cv2.BORDER_REFLECT,
    )

    sharp = cv2.addWeighted(
        image_bgr,
        1.0 + amount,
        blur,
        -amount,
        0.0,
    )

    return np.clip(
        sharp,
        0,
        255,
    ).astype(
        np.uint8
    )


# ============================================================
# MAIN
# ============================================================

print()
print("=" * 90)
print("PHASE 09 - MAP TEXTURED FLOOR TILE ONTO ROOM FLOOR")
print("=" * 90)

# ------------------------------------------------------------
# Load images / geometry
# ------------------------------------------------------------

room_bgr = cv2.imread(
    str(
        ROOM_IMAGE
    ),
    cv2.IMREAD_COLOR,
)

if room_bgr is None:
    raise RuntimeError(
        f"Could not load room image:\n{ROOM_IMAGE}"
    )

floor_mask_img = cv2.imread(
    str(
        FLOOR_MASK_PATH
    ),
    cv2.IMREAD_GRAYSCALE,
)

if floor_mask_img is None:
    raise RuntimeError(
        f"Could not load floor mask:\n{FLOOR_MASK_PATH}"
    )

textured_tile = cv2.imread(
    str(
        TEXTURED_TILE_PATH
    ),
    cv2.IMREAD_COLOR,
)

if textured_tile is None:
    raise RuntimeError(
        f"Could not load textured tile:\n{TEXTURED_TILE_PATH}"
    )

if not GEOMETRY_NPZ.exists():
    raise RuntimeError(
        f"Missing geometry npz:\n{GEOMETRY_NPZ}"
    )

geometry_data = np.load(
    GEOMETRY_NPZ
)

if "points" not in geometry_data:
    raise RuntimeError(
        "geometry.npz must contain 'points'."
    )

points = geometry_data[
    "points"
].astype(
    np.float32
)

floor_plane = load_floor_plane()
layout_info = load_floor_layout()

h, w = room_bgr.shape[:2]

if points.shape[:2] != (h, w):
    raise RuntimeError(
        "Room image and geometry resolution mismatch.\n"
        f"Room: {w} x {h}\n"
        f"Points: {points.shape[1]} x {points.shape[0]}"
    )

floor_mask = floor_mask_img > 127

print()
print(
    "Room:",
    w,
    "x",
    h,
)

print(
    "Textured tile:",
    textured_tile.shape[1],
    "x",
    textured_tile.shape[0],
)

print(
    "Floor pixels:",
    int(
        floor_mask.sum()
    ),
)

# ------------------------------------------------------------
# Physical tile size
# ------------------------------------------------------------

tile_phys_w_m, tile_phys_h_m = compute_tile_physical_size(
    layout_info
)

print()
print(
    "Real plank length (m):",
    REAL_PLANK_LENGTH_M,
)

print(
    "Real plank width (m):",
    REAL_PLANK_WIDTH_M,
)

print(
    "Final textured tile physical size (m):",
    f"{tile_phys_w_m:.4f}",
    "x",
    f"{tile_phys_h_m:.4f}",
)

# ------------------------------------------------------------
# Compute floor UV coordinates in room plane-space
# ------------------------------------------------------------

origin = floor_plane[
    "origin"
]
u_axis = floor_plane[
    "u_axis"
]
v_axis = floor_plane[
    "v_axis"
]

relative = points - origin.reshape(
    1,
    1,
    3,
)

u_map = np.sum(
    relative * u_axis.reshape(
        1,
        1,
        3,
    ),
    axis=2,
).astype(
    np.float32
)

v_map = np.sum(
    relative * v_axis.reshape(
        1,
        1,
        3,
    ),
    axis=2,
).astype(
    np.float32
)

valid_u = u_map[
    floor_mask
]
valid_v = v_map[
    floor_mask
]

if len(valid_u) == 0:
    raise RuntimeError(
        "Floor mask has no valid pixels."
    )

u_anchor = float(
    valid_u.min()
) + OFFSET_U_METERS

v_anchor = float(
    valid_v.min()
) + OFFSET_V_METERS

print()
print(
    "Room floor visible U extent:",
    f"{valid_u.min():.4f}",
    "to",
    f"{valid_u.max():.4f}",
    "m",
)

print(
    "Room floor visible V extent:",
    f"{valid_v.min():.4f}",
    "to",
    f"{valid_v.max():.4f}",
    "m",
)

# ------------------------------------------------------------
# Convert room floor plane-space to repeated tile image coords
# ------------------------------------------------------------

tile_h, tile_w = textured_tile.shape[:2]

tex_x = (
    (
        (u_map - u_anchor)
        / tile_phys_w_m
    )
    % 1.0
) * tile_w

tex_y = (
    (
        (v_map - v_anchor)
        / tile_phys_h_m
    )
    % 1.0
) * tile_h

tex_x = tex_x.astype(
    np.float32
)
tex_y = tex_y.astype(
    np.float32
)

# Outside floor doesn't matter; still keep map valid.
warped_texture = cv2.remap(
    textured_tile,
    tex_x,
    tex_y,
    interpolation=cv2.INTER_LINEAR,
    borderMode=cv2.BORDER_WRAP,
)

# ------------------------------------------------------------
# Lighting / realism
# ------------------------------------------------------------

warped_float = warped_texture.astype(
    np.float32
) / 255.0

lighting_ratio = np.ones(
    (
        h,
        w,
    ),
    dtype=np.float32,
)

if PRESERVE_LOW_FREQUENCY_LIGHTING:
    lighting_ratio = estimate_lighting(
        room_bgr,
        floor_mask,
    )

warped_float *= lighting_ratio[
    :,
    :,
    None,
]

if PRESERVE_CONTACT_DARKENING:
    contact = estimate_contact_darkening(
        room_bgr,
        floor_mask,
    )

    warped_float *= contact[
        :,
        :,
        None,
    ]

warped_lit = np.clip(
    warped_float * 255.0,
    0,
    255,
).astype(
    np.uint8
)

warped_lit = sharpen_image(
    warped_lit,
    TEXTURE_SHARPEN_AMOUNT,
)

# ------------------------------------------------------------
# Blend into room
# ------------------------------------------------------------

soft_mask = build_soft_mask(
    floor_mask
)

soft_mask_3 = soft_mask[
    :,
    :,
    None,
]

room_float = room_bgr.astype(
    np.float32
)
floor_float = warped_lit.astype(
    np.float32
)

final_float = (
    room_float * (1.0 - soft_mask_3)
    +
    floor_float * soft_mask_3
)

final_bgr = np.clip(
    final_float,
    0,
    255,
).astype(
    np.uint8
)

# ------------------------------------------------------------
# Save outputs
# ------------------------------------------------------------

render_path = (
    OUTPUT_DIR
    / "01_room_floor_render.png"
)

warped_path = (
    OUTPUT_DIR
    / "02_warped_floor_texture.png"
)

lighting_vis_path = (
    OUTPUT_DIR
    / "03_lighting_map.png"
)

mask_vis_path = (
    OUTPUT_DIR
    / "04_floor_blend_mask.png"
)

uv_vis_path = (
    OUTPUT_DIR
    / "05_uv_debug.png"
)

cv2.imwrite(
    str(
        render_path
    ),
    final_bgr,
    [
        cv2.IMWRITE_PNG_COMPRESSION,
        2,
    ],
)

cv2.imwrite(
    str(
        warped_path
    ),
    warped_lit,
    [
        cv2.IMWRITE_PNG_COMPRESSION,
        2,
    ],
)

lighting_vis = np.clip(
    lighting_ratio * 255.0,
    0,
    255,
).astype(
    np.uint8
)

cv2.imwrite(
    str(
        lighting_vis_path
    ),
    lighting_vis,
    [
        cv2.IMWRITE_PNG_COMPRESSION,
        2,
    ],
)

mask_vis = np.clip(
    soft_mask * 255.0,
    0,
    255,
).astype(
    np.uint8
)

cv2.imwrite(
    str(
        mask_vis_path
    ),
    mask_vis,
    [
        cv2.IMWRITE_PNG_COMPRESSION,
        2,
    ],
)

# Simple UV debug for inspection.
u_norm = (
    u_map - valid_u.min()
) / max(
    float(
        valid_u.max() - valid_u.min()
    ),
    1e-6,
)

v_norm = (
    v_map - valid_v.min()
) / max(
    float(
        valid_v.max() - valid_v.min()
    ),
    1e-6,
)

uv_debug = np.zeros(
    (
        h,
        w,
        3,
    ),
    dtype=np.uint8,
)

uv_debug[..., 2] = np.clip(
    u_norm * 255.0,
    0,
    255,
).astype(
    np.uint8
)

uv_debug[..., 1] = np.clip(
    v_norm * 255.0,
    0,
    255,
).astype(
    np.uint8
)

uv_debug[..., 0] = 80
uv_debug[~floor_mask] = 0

cv2.imwrite(
    str(
        uv_vis_path
    ),
    uv_debug,
    [
        cv2.IMWRITE_PNG_COMPRESSION,
        2,
    ],
)

# ------------------------------------------------------------
# Metadata
# ------------------------------------------------------------

metadata = {
    "version":
        "room-floor-render-v1",

    "inputs": {
        "room_image":
            str(
                ROOM_IMAGE
            ),
        "geometry":
            str(
                GEOMETRY_NPZ
            ),
        "floor_plane":
            str(
                FLOOR_PLANE_JSON
            ),
        "floor_mask":
            str(
                FLOOR_MASK_PATH
            ),
        "floor_layout":
            str(
                FLOOR_LAYOUT_JSON
            ),
        "textured_tile":
            str(
                TEXTURED_TILE_PATH
            ),
    },

    "product_scale": {
        "real_plank_length_m":
            float(
                REAL_PLANK_LENGTH_M
            ),
        "real_plank_width_m":
            float(
                REAL_PLANK_WIDTH_M
            ),
        "global_scale_multiplier":
            float(
                GLOBAL_SCALE_MULTIPLIER
            ),
        "final_textured_tile_physical_width_m":
            float(
                tile_phys_w_m
            ),
        "final_textured_tile_physical_height_m":
            float(
                tile_phys_h_m
            ),
    },

    "mapping": {
        "u_anchor_m":
            float(
                u_anchor
            ),
        "v_anchor_m":
            float(
                v_anchor
            ),
        "offset_u_m":
            float(
                OFFSET_U_METERS
            ),
        "offset_v_m":
            float(
                OFFSET_V_METERS
            ),
    },

    "shading": {
        "preserve_low_frequency_lighting":
            bool(
                PRESERVE_LOW_FREQUENCY_LIGHTING
            ),
        "lighting_strength":
            float(
                LIGHTING_STRENGTH
            ),
        "lighting_min":
            float(
                LIGHTING_MIN
            ),
        "lighting_max":
            float(
                LIGHTING_MAX
            ),
        "preserve_contact_darkening":
            bool(
                PRESERVE_CONTACT_DARKENING
            ),
        "contact_darkening_strength":
            float(
                CONTACT_DARKENING_STRENGTH
            ),
    },

    "outputs": {
        "room_render":
            str(
                render_path
            ),
        "warped_floor_texture":
            str(
                warped_path
            ),
        "lighting_map":
            str(
                lighting_vis_path
            ),
        "blend_mask":
            str(
                mask_vis_path
            ),
        "uv_debug":
            str(
                uv_vis_path
            ),
    },
}

meta_path = (
    OUTPUT_DIR
    / "render_meta.json"
)

with open(
    meta_path,
    "w",
    encoding="utf-8",
) as file:
    json.dump(
        metadata,
        file,
        indent=2,
    )

print()
print("=" * 90)
print("ROOM FLOOR RENDER COMPLETE")
print("=" * 90)

print()
print("1. Final room render:")
print(render_path)

print()
print("2. Warped floor only:")
print(warped_path)

print()
print("3. Lighting map:")
print(lighting_vis_path)

print()
print("4. Blend mask:")
print(mask_vis_path)

print()
print("5. UV debug:")
print(uv_vis_path)

print()
print("6. Metadata:")
print(meta_path)

print()
print("IMPORTANT:")
print("If board size looks too large/small, change REAL_PLANK_LENGTH_M")
print("and REAL_PLANK_WIDTH_M at the top of the script.")
