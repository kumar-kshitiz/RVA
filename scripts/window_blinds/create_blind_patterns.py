import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np


# ============================================================
# INPUTS
# ============================================================
#
# Image 1:
#   one horizontal wooden slat
#
# Image 2:
#   one vertical woven tape / ladder strip
#
# These two component images are used to construct ONE complete
# canonical blind pattern.
# ============================================================

SLAT_IMAGE = Path(os.getenv("MATERIAL_IMAGE", ROOT / "data" / "materials" / "slat.png"))

# Prefer a custom tape texture when provided. The master tape asset keeps the
# API workflow usable when the optional local data/materials/tape.png is absent.
DEFAULT_TAPE_IMAGE = ROOT / "data" / "materials" / "tape.png"
FALLBACK_TAPE_IMAGE = ROOT / "output" / "window_blinds_v3_master" / "01_material_tape_source.png"
TAPE_IMAGE = Path(os.getenv("TAPE_IMAGE", DEFAULT_TAPE_IMAGE))
if not TAPE_IMAGE.is_file() and FALLBACK_TAPE_IMAGE.is_file():
    TAPE_IMAGE = FALLBACK_TAPE_IMAGE


# ============================================================
# OUTPUT
# ============================================================

OUTPUT_DIR = (
    ROOT
    / "output"
    / "window_blinds"
    / "01_pattern"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# BLIND SIZE
# ============================================================
#
# This is the canonical/master blind.
#
# Later, when mapping onto a room window, this whole master can
# be projected onto the window geometry using SAM3 + MoGe.
# ============================================================

BLIND_WIDTH_PX = 1200
BLIND_HEIGHT_PX = 1600


# ============================================================
# SLAT SETTINGS
# ============================================================

# Height of one visible slat in the final canonical blind.
SLAT_HEIGHT_PX = 40

# Empty space between two neighboring slats.
#
# This area remains transparent in the RGBA output, so the real
# window can remain visible through the blind.
SLAT_GAP_PX = 11

# Start slightly above canvas so first slat reaches top edge.
SLAT_TOP_OFFSET_PX = 0

# False:
#   resize ONE input slat across the complete blind width.
#
# True:
#   tile source slat horizontally instead.
#
# For your supplied horizontal slat image, False is recommended.
SLAT_TILE_HORIZONTALLY = False

# Small visual contact shadow underneath every slat.
ADD_SLAT_SHADOW = True
SLAT_SHADOW_HEIGHT_PX = 10
SLAT_SHADOW_BLUR_PX = 5.0
SLAT_SHADOW_OPACITY = 0.28


# ============================================================
# TAPE SETTINGS
# ============================================================

# Number of vertical tapes over the blind.
TAPE_COUNT = 4

# Tape width in the final blind.
TAPE_WIDTH_PX = 20

# Keep the first/last tape away from blind edges.
TAPE_EDGE_MARGIN_RATIO = 0.08

# False:
#   scale the complete source tape to full blind height.
#
# True:
#   preserve its vertical scale better and repeat it downward.
#
# For a woven repetitive strip, True is recommended.
TAPE_TILE_VERTICALLY = True

# Width used when resizing source tape before vertical tiling.
TAPE_SOURCE_TARGET_WIDTH_PX = TAPE_WIDTH_PX


# ============================================================
# OPTIONAL TAPE POSITION OVERRIDE
# ============================================================
#
# None:
#   automatic evenly-spaced tapes.
#
# Or provide normalized positions:
#
# TAPE_POSITIONS = [0.08, 0.28, 0.55, 0.82]
# ============================================================

TAPE_POSITIONS = None


# ============================================================
# PREVIEW SETTINGS
# ============================================================

# Preview background only.
# RGBA output itself remains transparent in slat gaps.
PREVIEW_BACKGROUND_BGR = (
    235,
    235,
    235,
)

PNG_COMPRESSION = 2


# ============================================================
# HELPERS
# ============================================================

def load_bgr(
    path,
):
    image = cv2.imread(
        str(path),
        cv2.IMREAD_COLOR,
    )

    if image is None:
        raise RuntimeError(
            f"Could not load image:\n{path}"
        )

    return image


def make_tape_from_slat(slat):
    """Create a material-matched ladder tape when no tape asset exists."""
    height, width = slat.shape[:2]
    crop_width = max(1, min(width, TAPE_SOURCE_TARGET_WIDTH_PX))
    x0 = max(0, (width - crop_width) // 2)
    tape = slat[:, x0:x0 + crop_width].copy()
    tape = np.clip(
        tape.astype(np.float32) * 0.78,
        0.0,
        255.0,
    ).astype(np.uint8)
    return tape


def resize_slat_to_width(
    slat,
    width,
    height,
):
    """
    Build one complete horizontal slat.

    By default we DO NOT repeat the source slat horizontally.
    The supplied slat component is resized to the required blind
    width and requested slat height.
    """

    if not SLAT_TILE_HORIZONTALLY:
        return cv2.resize(
            slat,
            (
                width,
                height,
            ),
            interpolation=cv2.INTER_CUBIC,
        )

    sh, sw = slat.shape[
        :2
    ]

    scale = (
        height
        /
        float(
            max(
                sh,
                1,
            )
        )
    )

    rw = max(
        1,
        int(
            round(
                sw
                *
                scale
            )
        ),
    )

    resized = cv2.resize(
        slat,
        (
            rw,
            height,
        ),
        interpolation=cv2.INTER_CUBIC,
    )

    repeats = (
        width
        //
        rw
        +
        2
    )

    tiled = np.tile(
        resized,
        (
            1,
            repeats,
            1,
        ),
    )

    return tiled[
        :,
        :width,
    ].copy()


def build_tape_strip(
    tape,
    width,
    height,
):
    """
    Construct one full vertical tape.

    For woven texture, vertical tiling is useful because the source
    strip already represents the real tape material.
    """

    th, tw = tape.shape[
        :2
    ]

    if not TAPE_TILE_VERTICALLY:
        return cv2.resize(
            tape,
            (
                width,
                height,
            ),
            interpolation=cv2.INTER_CUBIC,
        )

    scale = (
        width
        /
        float(
            max(
                tw,
                1,
            )
        )
    )

    rh = max(
        1,
        int(
            round(
                th
                *
                scale
            )
        ),
    )

    resized = cv2.resize(
        tape,
        (
            width,
            rh,
        ),
        interpolation=cv2.INTER_CUBIC,
    )

    repeats = (
        height
        //
        rh
        +
        2
    )

    tiled = np.tile(
        resized,
        (
            repeats,
            1,
            1,
        ),
    )

    return tiled[
        :height,
        :,
    ].copy()


def get_tape_centers(
    width,
):
    if TAPE_POSITIONS is not None:
        positions = [
            float(
                np.clip(
                    p,
                    0.0,
                    1.0,
                )
            )
            for p
            in TAPE_POSITIONS
        ]

    else:
        if TAPE_COUNT <= 0:
            return []

        left = float(
            TAPE_EDGE_MARGIN_RATIO
        )

        right = (
            1.0
            -
            float(
                TAPE_EDGE_MARGIN_RATIO
            )
        )

        if TAPE_COUNT == 1:
            positions = [
                0.5
            ]

        else:
            positions = np.linspace(
                left,
                right,
                TAPE_COUNT,
            ).tolist()

    return [
        int(
            round(
                p
                *
                (
                    width
                    -
                    1
                )
            )
        )
        for p
        in positions
    ]


def alpha_composite_bgr(
    base_bgr,
    overlay_bgr,
    overlay_alpha,
):
    alpha = (
        overlay_alpha.astype(
            np.float32
        )
        /
        255.0
    )

    alpha3 = alpha[
        :,
        :,
        None,
    ]

    out = (
        base_bgr.astype(
            np.float32
        )
        *
        (
            1.0
            -
            alpha3
        )
        +
        overlay_bgr.astype(
            np.float32
        )
        *
        alpha3
    )

    return np.clip(
        out,
        0,
        255,
    ).astype(
        np.uint8
    )


def make_slat_shadow(
    width,
    height,
):
    shadow = np.zeros(
        (
            height,
            width,
        ),
        dtype=np.float32,
    )

    if not ADD_SLAT_SHADOW:
        return shadow

    y1 = min(
        height,
        SLAT_SHADOW_HEIGHT_PX,
    )

    if y1 <= 0:
        return shadow

    gradient = np.linspace(
        1.0,
        0.0,
        y1,
        dtype=np.float32,
    )

    shadow[
        :y1,
        :
    ] = gradient[
        :,
        None,
    ]

    if SLAT_SHADOW_BLUR_PX > 0:
        shadow = cv2.GaussianBlur(
            shadow,
            (
                0,
                0,
            ),
            sigmaX=SLAT_SHADOW_BLUR_PX,
            sigmaY=SLAT_SHADOW_BLUR_PX,
        )

    shadow *= float(
        SLAT_SHADOW_OPACITY
    )

    return np.clip(
        shadow,
        0.0,
        1.0,
    )


# ============================================================
# LOAD COMPONENTS
# ============================================================

print()
print("=" * 82)
print("WINDOW BLIND PATTERN BUILDER")
print("=" * 82)

print()
print(
    "Slat:",
    SLAT_IMAGE,
)

print(
    "Tape:",
    TAPE_IMAGE,
)

slat_source = load_bgr(
    SLAT_IMAGE
)

if TAPE_IMAGE.is_file():
    tape_source = load_bgr(TAPE_IMAGE)
    tape_source_kind = "image"
else:
    print("Tape image not found; deriving tape from the supplied slat material.")
    tape_source = make_tape_from_slat(slat_source)
    tape_source_kind = "derived_from_slat"


# ============================================================
# BUILD CANVAS
# ============================================================

rgb = np.zeros(
    (
        BLIND_HEIGHT_PX,
        BLIND_WIDTH_PX,
        3,
    ),
    dtype=np.uint8,
)

alpha = np.zeros(
    (
        BLIND_HEIGHT_PX,
        BLIND_WIDTH_PX,
    ),
    dtype=np.uint8,
)

shadow_map = np.zeros(
    (
        BLIND_HEIGHT_PX,
        BLIND_WIDTH_PX,
    ),
    dtype=np.float32,
)


# ============================================================
# BUILD ONE SLAT
# ============================================================

single_slat = resize_slat_to_width(
    slat_source,
    BLIND_WIDTH_PX,
    SLAT_HEIGHT_PX,
)


# ============================================================
# STACK SLATS VERTICALLY
# ============================================================

pitch = (
    SLAT_HEIGHT_PX
    +
    SLAT_GAP_PX
)

slat_count = 0

y = int(
    SLAT_TOP_OFFSET_PX
)

while y < BLIND_HEIGHT_PX:
    y0 = max(
        0,
        y,
    )

    y1 = min(
        BLIND_HEIGHT_PX,
        y
        +
        SLAT_HEIGHT_PX,
    )

    if y1 > y0:
        src_y0 = max(
            0,
            -
            y,
        )

        src_y1 = (
            src_y0
            +
            (
                y1
                -
                y0
            )
        )

        rgb[
            y0:y1,
            :,
        ] = single_slat[
            src_y0:src_y1,
            :,
        ]

        alpha[
            y0:y1,
            :
        ] = 255

        slat_count += 1

    # Shadow goes immediately below the slat.
    if (
        ADD_SLAT_SHADOW
        and
        y
        +
        SLAT_HEIGHT_PX
        <
        BLIND_HEIGHT_PX
    ):
        sy0 = max(
            0,
            y
            +
            SLAT_HEIGHT_PX,
        )

        sy1 = min(
            BLIND_HEIGHT_PX,
            sy0
            +
            SLAT_SHADOW_HEIGHT_PX,
        )

        if sy1 > sy0:
            local_shadow = make_slat_shadow(
                BLIND_WIDTH_PX,
                sy1
                -
                sy0,
            )

            shadow_map[
                sy0:sy1,
                :
            ] = np.maximum(
                shadow_map[
                    sy0:sy1,
                    :
                ],
                local_shadow,
            )

    y += pitch


# ============================================================
# BUILD VERTICAL TAPES
# ============================================================

tape_centers = get_tape_centers(
    BLIND_WIDTH_PX
)

full_tape = build_tape_strip(
    tape_source,
    TAPE_WIDTH_PX,
    BLIND_HEIGHT_PX,
)

for center_x in tape_centers:
    x0 = (
        center_x
        -
        TAPE_WIDTH_PX
        //
        2
    )

    x1 = (
        x0
        +
        TAPE_WIDTH_PX
    )

    src_x0 = 0
    src_x1 = TAPE_WIDTH_PX

    if x0 < 0:
        src_x0 = -x0
        x0 = 0

    if x1 > BLIND_WIDTH_PX:
        src_x1 -= (
            x1
            -
            BLIND_WIDTH_PX
        )
        x1 = BLIND_WIDTH_PX

    if x1 <= x0:
        continue

    rgb[
        :,
        x0:x1,
    ] = full_tape[
        :,
        src_x0:src_x1,
    ]

    # Tape stays visible even across the transparent gaps.
    alpha[
        :,
        x0:x1,
    ] = 255


# ============================================================
# CREATE RGBA
# ============================================================

rgba = cv2.cvtColor(
    rgb,
    cv2.COLOR_BGR2BGRA,
)

rgba[
    :,
    :,
    3
] = alpha


# ============================================================
# PREVIEW
# ============================================================

preview = np.zeros(
    (
        BLIND_HEIGHT_PX,
        BLIND_WIDTH_PX,
        3,
    ),
    dtype=np.uint8,
)

preview[
    :
] = PREVIEW_BACKGROUND_BGR

preview = alpha_composite_bgr(
    preview,
    rgb,
    alpha,
)

# Apply visual slat shadow only to preview.
# The RGBA material itself stays exact and transparent in gaps.
shadow_factor = (
    1.0
    -
    shadow_map[
        :,
        :,
        None,
    ]
)

preview = np.clip(
    preview.astype(
        np.float32
    )
    *
    shadow_factor,
    0,
    255,
).astype(
    np.uint8
)


# ============================================================
# SAVE OUTPUTS
# ============================================================

slat_path = (
    OUTPUT_DIR
    /
    "00_resized_single_slat.png"
)

tape_path = (
    OUTPUT_DIR
    /
    "01_full_vertical_tape.png"
)

rgba_path = (
    OUTPUT_DIR
    /
    "02_master_blind_rgba.png"
)

alpha_path = (
    OUTPUT_DIR
    /
    "03_master_blind_alpha.png"
)

preview_path = (
    OUTPUT_DIR
    /
    "04_master_blind_preview.png"
)

cv2.imwrite(
    str(
        slat_path
    ),
    single_slat,
    [
        cv2.IMWRITE_PNG_COMPRESSION,
        PNG_COMPRESSION,
    ],
)

cv2.imwrite(
    str(
        tape_path
    ),
    full_tape,
    [
        cv2.IMWRITE_PNG_COMPRESSION,
        PNG_COMPRESSION,
    ],
)

cv2.imwrite(
    str(
        rgba_path
    ),
    rgba,
    [
        cv2.IMWRITE_PNG_COMPRESSION,
        PNG_COMPRESSION,
    ],
)

cv2.imwrite(
    str(
        alpha_path
    ),
    alpha,
    [
        cv2.IMWRITE_PNG_COMPRESSION,
        PNG_COMPRESSION,
    ],
)

cv2.imwrite(
    str(
        preview_path
    ),
    preview,
    [
        cv2.IMWRITE_PNG_COMPRESSION,
        PNG_COMPRESSION,
    ],
)


# ============================================================
# METADATA
# ============================================================

metadata = {
    "version":
        "blind-pattern-builder-v1-two-component-images",

    "inputs": {
        "slat":
            str(
                SLAT_IMAGE
            ),

        "tape":
            str(
                TAPE_IMAGE
            ),

        "tape_source_kind":
            tape_source_kind,
    },

    "blind": {
        "width_px":
            int(
                BLIND_WIDTH_PX
            ),

        "height_px":
            int(
                BLIND_HEIGHT_PX
            ),
    },

    "slats": {
        "height_px":
            int(
                SLAT_HEIGHT_PX
            ),

        "gap_px":
            int(
                SLAT_GAP_PX
            ),

        "count":
            int(
                slat_count
            ),

        "horizontal_tile":
            bool(
                SLAT_TILE_HORIZONTALLY
            ),
    },

    "tapes": {
        "count":
            int(
                len(
                    tape_centers
                )
            ),

        "width_px":
            int(
                TAPE_WIDTH_PX
            ),

        "center_x_px":
            [
                int(
                    x
                )
                for x
                in tape_centers
            ],

        "vertical_tile":
            bool(
                TAPE_TILE_VERTICALLY
            ),
    },

    "outputs": {
        "master_rgba":
            str(
                rgba_path
            ),

        "master_alpha":
            str(
                alpha_path
            ),

        "preview":
            str(
                preview_path
            ),
    },
}

metadata_path = (
    OUTPUT_DIR
    /
    "pattern_meta.json"
)

metadata_path.write_text(
    json.dumps(
        metadata,
        indent=2,
    ),
    encoding="utf-8",
)


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 82)
print("DONE")
print("=" * 82)

print()
print(
    "Slats:",
    slat_count,
)

print(
    "Tapes:",
    len(
        tape_centers
    ),
)

print()
print(
    "Master RGBA:",
    rgba_path,
)

print(
    "Preview:",
    preview_path,
)

print(
    "Metadata:",
    metadata_path,
)
