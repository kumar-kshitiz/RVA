import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

MATERIAL_IMAGE = Path(
    os.getenv("MATERIAL_IMAGE", ROOT / "data" / "materials" / "floor_material8.png")
)

SAM3_DIR = (
    ROOT
    / "output"
    / "06b_sam3_material_test"
)

OUT = (
    ROOT
    / "output"
    / "06d_sam3_primary_pieces"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# SAM3 SOURCE
# ============================================================
#
# Phase 06b is the source of truth.
#
# This phase DOES NOT:
#   - invent pieces
#   - split pieces
#   - merge pieces
#   - edge-snap SAM3 boundaries
#   - assume rows/columns
#   - assume horizontal/vertical material layout
#
# It only:
#   1. loads the SAM3 instances from the selected prompt
#   2. removes near-identical duplicate SAM3 masks
#   3. computes each plank's oriented rectangle
#   4. rectifies each detected plank into canonical horizontal space
#
# This works for source images containing:
#   - horizontal planks
#   - vertical planks
#   - diagonal planks
#   - herringbone
#   - mixed orientations
# ============================================================

BEST_PROMPT_TEXT = (
    "individual wooden flooring plank"
)


# ============================================================
# VALIDATION
# ============================================================

# 06b already performed the semantic detection.
# Keep this permissive so 06d does not throw away good SAM3 pieces.
MIN_SAM_SCORE = 0.0

# Only reject essentially empty masks.
MIN_MASK_PIXELS = 64

# Deduplicate masks themselves, NOT their axis-aligned boxes.
#
# This is important for diagonal / herringbone pieces because their
# bounding boxes can overlap heavily even when the actual masks do not.
DUPLICATE_MASK_IOU = 0.90


# ============================================================
# CANONICAL CROP
# ============================================================

# Small alpha-mask erosion removes 1 px of uncertain segmentation edge
# from canonical crops without changing the underlying RGB pixels.
CANONICAL_MASK_ERODE_PX = 1

# Minimum canonical crop dimensions.
MIN_CANONICAL_LONG_PX = 12
MIN_CANONICAL_SHORT_PX = 4

# RGB crops plus their lossless masks are the Phase-08 source. RGBA crops are
# duplicate convenience outputs and are disabled on the latency-critical path.
# Set SAVE_RGBA_CROPS=1 when they are specifically needed.
SAVE_RGBA_CROPS = (
    os.getenv(
        "SAVE_RGBA_CROPS",
        "0",
    )
    == "1"
)

# The layout image is diagnostic only. Set SAVE_DEBUG_PREVIEW=1 to generate it.
SAVE_DEBUG_PREVIEW = (
    os.getenv(
        "SAVE_DEBUG_PREVIEW",
        "0",
    )
    == "1"
)

# Independent crop encodes can run concurrently. Four workers avoids excessive
# CPU and disk contention while removing serialized PNG-write latency.
PNG_WRITE_WORKERS = max(
    1,
    min(
        4,
        os.cpu_count()
        or 1,
    ),
)


# ============================================================
# HELPERS
# ============================================================

def load_json(
    path,
):
    return json.loads(
        Path(
            path
        ).read_text(
            encoding="utf-8"
        )
    )


def resolve_path(
    value,
):
    p = Path(
        value
    )

    if not p.is_absolute():
        p = (
            ROOT
            / p
        )

    return p


def bbox_from_mask(
    mask,
):
    x, y, width, height = cv2.boundingRect(
        mask
    )

    if width <= 0 or height <= 0:
        return None

    return [
        int(x),
        int(y),
        int(x + width),
        int(y + height),
    ]


def mask_iou(
    a,
    b,
    a_box,
    b_box,
    a_area,
    b_area,
):
    # The maximum possible IoU is bounded by the masks' area ratio. This exact
    # early rejection avoids touching any pixels for clearly different masks.
    if (
        min(
            a_area,
            b_area,
        )
        / float(
            max(
                a_area,
                b_area,
            )
        )
        < DUPLICATE_MASK_IOU
    ):
        return 0.0

    x0 = max(
        a_box[0],
        b_box[0],
    )
    y0 = max(
        a_box[1],
        b_box[1],
    )
    x1 = min(
        a_box[2],
        b_box[2],
    )
    y1 = min(
        a_box[3],
        b_box[3],
    )

    if x1 <= x0 or y1 <= y0:
        return 0.0

    inter = cv2.countNonZero(
        cv2.bitwise_and(
            a[
                y0:y1,
                x0:x1,
            ],
            b[
                y0:y1,
                x0:x1,
            ],
        )
    )

    if inter == 0:
        return 0.0

    union = int(
        a_area
        + b_area
        - inter
    )

    if union <= 0:
        return 0.0

    return (
        inter
        / float(
            union
        )
    )


def save_png(
    path,
    image,
):
    written = cv2.imwrite(
        str(
            path
        ),
        image,
        [
            cv2.IMWRITE_PNG_COMPRESSION,
            2,
        ],
    )

    if not written:
        raise RuntimeError(
            f"Could not write PNG: {path}"
        )


def load_prompt():
    summary_path = (
        SAM3_DIR
        / "summary.json"
    )

    if not summary_path.exists():
        raise FileNotFoundError(
            "Missing SAM3 material-test summary:\n"
            f"{summary_path}\n\n"
            "Run scripts/06b_sam3_material_test.py first."
        )

    summary = load_json(
        summary_path
    )

    prompts = summary.get(
        "prompts",
        [],
    )

    for result in prompts:
        if (
            result.get(
                "prompt"
            )
            ==
            BEST_PROMPT_TEXT
        ):
            return result

    available = [
        str(
            result.get(
                "prompt"
            )
        )
        for result
        in prompts
    ]

    raise RuntimeError(
        "Requested SAM3 prompt was not found.\n"
        f"Requested: {BEST_PROMPT_TEXT}\n"
        f"Available: {available}"
    )


def load_sam3_instances(
    prompt,
    image_shape,
):
    """
    Load exact SAM3 masks from 06b.

    No box rectangularity filtering is used because an axis-aligned
    rectangle is a bad quality measure for diagonal / herringbone planks.
    """

    h, w = image_shape[
        :2
    ]

    candidates = []

    for source_index, item in enumerate(
        prompt.get(
            "instances",
            [],
        )
    ):
        score = float(
            item.get(
                "score",
                0.0,
            )
        )

        if score < MIN_SAM_SCORE:
            continue

        mask_value = item.get(
            "mask"
        )

        if not mask_value:
            continue

        mask_path = resolve_path(
            mask_value
        )

        mask_u8 = cv2.imread(
            str(
                mask_path
            ),
            cv2.IMREAD_GRAYSCALE,
        )

        if mask_u8 is None:
            print(
                "WARNING: missing SAM3 mask:",
                mask_path,
            )
            continue

        if mask_u8.shape != (
            h,
            w,
        ):
            mask_u8 = cv2.resize(
                mask_u8,
                (
                    w,
                    h,
                ),
                interpolation=cv2.INTER_NEAREST,
            )

        _, mask = cv2.threshold(
            mask_u8,
            127,
            255,
            cv2.THRESH_BINARY,
        )

        area = cv2.countNonZero(
            mask
        )

        if area < MIN_MASK_PIXELS:
            continue

        box = bbox_from_mask(
            mask
        )

        if box is None:
            continue

        candidates.append(
            {
                "source_instance_index":
                    int(
                        source_index
                    ),

                "sam_score":
                    float(
                        score
                    ),

                "mask_path":
                    str(
                        mask_path
                    ),

                "mask":
                    mask,

                "area_px":
                    int(
                        area
                    ),

                "box":
                    box,
            }
        )

    # Highest-confidence SAM3 result wins when masks are duplicates.
    candidates.sort(
        key=lambda item:
            (
                item[
                    "sam_score"
                ],
                item[
                    "area_px"
                ],
            ),
        reverse=True,
    )

    kept = []

    for candidate in candidates:
        duplicate_of = None

        for kept_index, old in enumerate(
            kept
        ):
            overlap = mask_iou(
                candidate[
                    "mask"
                ],
                old[
                    "mask"
                ],
                candidate[
                    "box"
                ],
                old[
                    "box"
                ],
                candidate[
                    "area_px"
                ],
                old[
                    "area_px"
                ],
            )

            if overlap >= DUPLICATE_MASK_IOU:
                duplicate_of = (
                    kept_index,
                    overlap,
                )
                break

        if duplicate_of is not None:
            print(
                "Duplicate SAM3 mask skipped:",
                f"instance={candidate['source_instance_index']}",
                f"IoU={duplicate_of[1]:.3f}",
            )
            continue

        kept.append(
            candidate
        )

    return kept


def largest_contour(
    mask,
):
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    if not contours:
        return None

    return max(
        contours,
        key=cv2.contourArea,
    )


def cyclic_order_points(
    pts,
):
    """
    Return 4 rectangle corners in cyclic order.
    """

    pts = np.asarray(
        pts,
        dtype=np.float32,
    ).reshape(
        4,
        2,
    )

    center = np.mean(
        pts,
        axis=0,
    )

    angles = np.arctan2(
        pts[
            :,
            1
        ]
        - center[
            1
        ],
        pts[
            :,
            0
        ]
        - center[
            0
        ],
    )

    order = np.argsort(
        angles
    )

    return pts[
        order
    ]


def make_long_edge_first(
    pts,
):
    """
    Rotate cyclic corner order so points 0->1 follow a LONG plank edge.
    """

    pts = cyclic_order_points(
        pts
    )

    edge_lengths = []

    for i in range(
        4
    ):
        a = pts[
            i
        ]

        b = pts[
            (
                i + 1
            )
            % 4
        ]

        edge_lengths.append(
            float(
                np.linalg.norm(
                    b - a
                )
            )
        )

    long_edge_index = int(
        np.argmax(
            edge_lengths
        )
    )

    ordered = np.array(
        [
            pts[
                (
                    long_edge_index
                    + i
                )
                % 4
            ]
            for i
            in range(
                4
            )
        ],
        dtype=np.float32,
    )

    return ordered


def oriented_geometry(
    mask,
    mask_area=None,
):
    """
    Estimate physical plank rectangle from the SAM3 mask.

    Returns a canonical perspective transform where the plank LONG axis
    always runs left -> right.
    """

    contour = largest_contour(
        mask
    )

    if contour is None:
        return None

    rect = cv2.minAreaRect(
        contour
    )

    (
        center,
        size,
        raw_angle,
    ) = rect

    raw_w = float(
        size[
            0
        ]
    )

    raw_h = float(
        size[
            1
        ]
    )

    if (
        raw_w < 1.0
        or raw_h < 1.0
    ):
        return None

    box_points = cv2.boxPoints(
        rect
    )

    src = make_long_edge_first(
        box_points
    )

    edge_long = float(
        np.linalg.norm(
            src[
                1
            ]
            - src[
                0
            ]
        )
    )

    edge_short = float(
        np.linalg.norm(
            src[
                2
            ]
            - src[
                1
            ]
        )
    )

    long_px = max(
        MIN_CANONICAL_LONG_PX,
        int(
            round(
                edge_long
            )
        ),
    )

    short_px = max(
        MIN_CANONICAL_SHORT_PX,
        int(
            round(
                edge_short
            )
        ),
    )

    # Long-axis direction in source image.
    vec = (
        src[
            1
        ]
        - src[
            0
        ]
    )

    source_angle_deg = math.degrees(
        math.atan2(
            float(
                vec[
                    1
                ]
            ),
            float(
                vec[
                    0
                ]
            ),
        )
    )

    # Normalize to [-90, 90).
    while source_angle_deg >= 90.0:
        source_angle_deg -= 180.0

    while source_angle_deg < -90.0:
        source_angle_deg += 180.0

    dst = np.array(
        [
            [
                0.0,
                0.0,
            ],
            [
                float(
                    long_px
                    - 1
                ),
                0.0,
            ],
            [
                float(
                    long_px
                    - 1
                ),
                float(
                    short_px
                    - 1
                ),
            ],
            [
                0.0,
                float(
                    short_px
                    - 1
                ),
            ],
        ],
        dtype=np.float32,
    )

    transform = cv2.getPerspectiveTransform(
        src.astype(
            np.float32
        ),
        dst,
    )

    rect_area = max(
        edge_long
        * edge_short,
        1.0,
    )

    if mask_area is None:
        mask_area = cv2.countNonZero(
            mask
        )

    mask_area = float(
        mask_area
    )

    oriented_rectangularity = (
        mask_area
        / rect_area
    )

    return {
        "center":
            [
                float(
                    center[
                        0
                    ]
                ),
                float(
                    center[
                        1
                    ]
                ),
            ],

        "source_angle_deg":
            float(
                source_angle_deg
            ),

        "long_px":
            int(
                long_px
            ),

        "short_px":
            int(
                short_px
            ),

        "aspect_ratio":
            float(
                long_px
                / max(
                    short_px,
                    1,
                )
            ),

        "oriented_rectangularity":
            float(
                oriented_rectangularity
            ),

        "box_points":
            [
                [
                    float(
                        x
                    ),
                    float(
                        y
                    ),
                ]
                for x, y
                in src.tolist()
            ],

        "transform":
            transform,
    }


def erode_mask_if_needed(
    mask_u8,
):
    if CANONICAL_MASK_ERODE_PX <= 0:
        return mask_u8

    radius = int(
        CANONICAL_MASK_ERODE_PX
    )

    size = (
        radius
        * 2
        + 1
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (
            size,
            size,
        ),
    )

    eroded = cv2.erode(
        mask_u8,
        kernel,
        iterations=1,
    )

    # Never accidentally erase a narrow plank.
    if cv2.countNonZero(
        eroded
    ) < MIN_MASK_PIXELS:
        return mask_u8

    return eroded


def rectify_piece(
    image,
    mask,
    geometry,
):
    long_px = int(
        geometry[
            "long_px"
        ]
    )

    short_px = int(
        geometry[
            "short_px"
        ]
    )

    transform = geometry[
        "transform"
    ]

    rgb = cv2.warpPerspective(
        image,
        transform,
        (
            long_px,
            short_px,
        ),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    warped_mask = cv2.warpPerspective(
        mask,
        transform,
        (
            long_px,
            short_px,
        ),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    warped_mask = erode_mask_if_needed(
        warped_mask
    )

    return (
        rgb,
        warped_mask,
    )


def classify_source_orientation(
    angle_deg,
):
    """
    Descriptive source orientation only.
    It does NOT control installation direction.
    """

    a = abs(
        float(
            angle_deg
        )
    )

    if a <= 15.0:
        return "horizontal"

    if a >= 75.0:
        return "vertical"

    return "diagonal"


def choose_preview_color(
    index,
):
    colors = [
        (
            0,
            255,
            255,
        ),
        (
            255,
            170,
            0,
        ),
        (
            70,
            255,
            70,
        ),
        (
            255,
            80,
            200,
        ),
        (
            60,
            160,
            255,
        ),
        (
            200,
            120,
            255,
        ),
    ]

    return colors[
        index
        % len(
            colors
        )
    ]


# ============================================================
# MAIN
# ============================================================

script_start_time = time.perf_counter()

image = cv2.imread(
    str(
        MATERIAL_IMAGE
    ),
    cv2.IMREAD_COLOR,
)

if image is None:
    raise RuntimeError(
        "Could not load material image:\n"
        f"{MATERIAL_IMAGE}"
    )

h, w = image.shape[
    :2
]

print()
print("=" * 88)
print("PHASE 06D - SAM3 PRIMARY MATERIAL PIECE EXTRACTOR V2")
print("EXACT SAM3 MASKS + ORIENTED RECTIFICATION")
print("=" * 88)

print()
print(
    "Material:",
    w,
    "x",
    h,
)

prompt = load_prompt()

print(
    "SAM3 prompt:",
    prompt.get(
        "prompt"
    ),
)

mask_load_start = time.perf_counter()

pieces = load_sam3_instances(
    prompt,
    image.shape,
)

print(
    "Mask load and deduplication time:",
    f"{time.perf_counter() - mask_load_start:.3f} seconds",
)

print(
    "Unique SAM3 instances:",
    len(
        pieces
    ),
)

if not pieces:
    raise RuntimeError(
        "No usable SAM3 plank instances were found."
    )


# ============================================================
# OUTPUT DIRECTORIES
# ============================================================

crop_dir = (
    OUT
    / "piece_crops"
)

mask_dir = (
    OUT
    / "piece_masks"
)

rgba_dir = (
    OUT
    / "piece_crops_rgba"
)

crop_dir.mkdir(
    parents=True,
    exist_ok=True,
)

mask_dir.mkdir(
    parents=True,
    exist_ok=True,
)

if SAVE_RGBA_CROPS:
    rgba_dir.mkdir(
        parents=True,
        exist_ok=True,
)


# ============================================================
# RECTIFY EVERY SAM3 PIECE
# ============================================================

final_pieces = []

rectify_start = time.perf_counter()
png_write_pool = ThreadPoolExecutor(
    max_workers=PNG_WRITE_WORKERS
)
png_write_jobs = []

for piece_id, piece in enumerate(
    pieces
):
    mask = piece[
        "mask"
    ]

    geometry = oriented_geometry(
        mask,
        mask_area=piece[
            "area_px"
        ],
    )

    if geometry is None:
        print(
            "WARNING: could not build oriented geometry for "
            f"SAM3 instance {piece['source_instance_index']}"
        )
        continue

    canonical_rgb, canonical_mask = rectify_piece(
        image=
            image,

        mask=
            mask,

        geometry=
            geometry,
    )

    crop_path = (
        crop_dir
        / f"piece_{piece_id:03d}.png"
    )

    crop_mask_path = (
        mask_dir
        / f"piece_{piece_id:03d}_mask.png"
    )

    png_write_jobs.append(
        png_write_pool.submit(
            save_png,
            crop_path,
            canonical_rgb,
        )
    )

    png_write_jobs.append(
        png_write_pool.submit(
            save_png,
            crop_mask_path,
            canonical_mask,
        )
    )

    rgba_path = None

    if SAVE_RGBA_CROPS:
        rgba = cv2.cvtColor(
            canonical_rgb,
            cv2.COLOR_BGR2BGRA,
        )

        rgba[
            :,
            :,
            3
        ] = canonical_mask

        rgba_path = (
            rgba_dir
            / f"piece_{piece_id:03d}.png"
        )

        png_write_jobs.append(
            png_write_pool.submit(
                save_png,
                rgba_path,
                rgba,
            )
        )

    source_orientation = classify_source_orientation(
        geometry[
            "source_angle_deg"
        ]
    )

    # NOTE:
    # `column_index` is kept only for backward compatibility with
    # the old Phase 08 scorer.
    #
    # There is deliberately NO geometric column grouping anymore,
    # because diagonal/herringbone source materials do not have
    # meaningful "columns".
    #
    # Give every source piece its own index so the old scorer does
    # not incorrectly treat every diagonal plank as one same column.
    compatibility_column_index = int(
        piece_id
    )

    final_pieces.append(
        {
            "piece_id":
                int(
                    piece_id
                ),

            "source_instance_index":
                int(
                    piece[
                        "source_instance_index"
                    ]
                ),

            "sam_score":
                float(
                    piece[
                        "sam_score"
                    ]
                ),

            "area_px":
                int(
                    piece[
                        "area_px"
                    ]
                ),

            "mask_path":
                str(
                    piece[
                        "mask_path"
                    ]
                ),

            # Backward-compatible axis-aligned box.
            "box":
                [
                    int(
                        value
                    )
                    for value
                    in piece[
                        "box"
                    ]
                ],

            "oriented_box_points":
                geometry[
                    "box_points"
                ],

            "source_center_xy":
                geometry[
                    "center"
                ],

            "source_long_axis_angle_deg":
                float(
                    geometry[
                        "source_angle_deg"
                    ]
                ),

            "source_orientation":
                source_orientation,

            "canonical_width_px":
                int(
                    geometry[
                        "long_px"
                    ]
                ),

            "canonical_height_px":
                int(
                    geometry[
                        "short_px"
                    ]
                ),

            "canonical_aspect_ratio":
                float(
                    geometry[
                        "aspect_ratio"
                    ]
                ),

            "oriented_rectangularity":
                float(
                    geometry[
                        "oriented_rectangularity"
                    ]
                ),

            # Preferred Phase-08 source.
            "crop_path":
                str(
                    crop_path
                ),

            "canonical_crop_path":
                str(
                    crop_path
                ),

            "canonical_mask_path":
                str(
                    crop_mask_path
                ),

            "canonical_rgba_path":
                (
                    str(
                        rgba_path
                    )
                    if rgba_path
                    is not None
                    else None
                ),

            "column_index":
                compatibility_column_index,

            "source_group_index":
                compatibility_column_index,
        }
    )


for png_write_job in png_write_jobs:
    png_write_job.result()

png_write_pool.shutdown(
    wait=True
)

print(
    "Rectification and crop-write time:",
    f"{time.perf_counter() - rectify_start:.3f} seconds",
)


if not final_pieces:
    raise RuntimeError(
        "SAM3 instances were loaded, but none could be rectified."
    )


# ============================================================
# DEBUG IMAGE
# ============================================================

debug = image.copy()

for piece in final_pieces:
    piece_id = int(
        piece[
            "piece_id"
        ]
    )

    color = choose_preview_color(
        piece_id
    )

    polygon = np.round(
        np.asarray(
            piece[
                "oriented_box_points"
            ],
            dtype=np.float32,
        )
    ).astype(
        np.int32
    )

    cv2.polylines(
        debug,
        [
            polygon
        ],
        True,
        color,
        2,
        cv2.LINE_AA,
    )

    center = piece[
        "source_center_xy"
    ]

    cx = int(
        round(
            center[
                0
            ]
        )
    )

    cy = int(
        round(
            center[
                1
            ]
        )
    )

    angle = math.radians(
        float(
            piece[
                "source_long_axis_angle_deg"
            ]
        )
    )

    axis_len = max(
        25,
        min(
            90,
            int(
                round(
                    piece[
                        "canonical_width_px"
                    ]
                    * 0.30
                )
            ),
        ),
    )

    p2 = (
        int(
            round(
                cx
                + math.cos(
                    angle
                )
                * axis_len
            )
        ),
        int(
            round(
                cy
                + math.sin(
                    angle
                )
                * axis_len
            )
        ),
    )

    cv2.arrowedLine(
        debug,
        (
            cx,
            cy,
        ),
        p2,
        color,
        2,
        cv2.LINE_AA,
        tipLength=0.22,
    )

    x0, y0, _, _ = piece[
        "box"
    ]

    label = (
        f"P{piece_id} "
        f"{piece['source_long_axis_angle_deg']:+.1f}deg "
        f"S={piece['sam_score']:.2f}"
    )

    cv2.putText(
        debug,
        label,
        (
            int(
                x0
            )
            + 4,
            max(
                18,
                int(
                    y0
                )
                + 20,
            ),
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        color,
        2,
        cv2.LINE_AA,
    )


debug_path = None

if SAVE_DEBUG_PREVIEW:
    debug_path = (
        OUT
        / "01_sam3_primary_piece_layout.png"
    )

    save_png(
        debug_path,
        debug,
    )


# ============================================================
# SOURCE ORIENTATION SUMMARY
# ============================================================

orientation_counts = {
    "horizontal":
        0,

    "vertical":
        0,

    "diagonal":
        0,
}

for piece in final_pieces:
    orientation_counts[
        piece[
            "source_orientation"
        ]
    ] += 1

dominant_source_orientation = max(
    orientation_counts,
    key=lambda key:
        orientation_counts[
            key
        ],
)

if (
    orientation_counts[
        dominant_source_orientation
    ]
    <= len(
        final_pieces
    )
    * 0.55
):
    dominant_source_orientation = (
        "mixed"
    )


# ============================================================
# METADATA
# ============================================================

metadata = {
    "version":
        "sam3-primary-piece-extractor-v2-oriented",

    "material":
        str(
            MATERIAL_IMAGE
        ),

    "prompt":
        BEST_PROMPT_TEXT,

    "piece_count":
        int(
            len(
                final_pieces
            )
        ),

    "source_orientation_summary": {
        "dominant":
            dominant_source_orientation,

        "counts":
            orientation_counts,
    },

    "pieces":
        final_pieces,

    # Kept only so old code expecting this field does not crash.
    # These are NOT spatial columns anymore.
    "column_count":
        int(
            len(
                final_pieces
            )
        ),

    "columns":
        [
            {
                "column_index":
                    int(
                        piece[
                            "piece_id"
                        ]
                    ),

                "piece_ids": [
                    int(
                        piece[
                            "piece_id"
                        ]
                    )
                ],

                "compatibility_only":
                    True,
            }
            for piece
            in final_pieces
        ],

    "rules": {
        "sam3_is_primary":
            True,

        "sam3_mask_is_source_of_truth":
            True,

        "automatic_piece_splitting":
            False,

        "automatic_piece_rescue":
            False,

        "edge_snap":
            False,

        "axis_aligned_rectangularity_filter":
            False,

        "deduplication_uses_mask_iou":
            True,

        "source_layout_assumption":
            "none",

        "supports_horizontal_source":
            True,

        "supports_vertical_source":
            True,

        "supports_diagonal_source":
            True,

        "supports_herringbone_source":
            True,

        "canonical_piece_direction":
            "long_axis_left_to_right",

        "color_modified":
            False,

        "lighting_modified":
            False,
    },

    "outputs": {
        "debug":
            (
                str(
                    debug_path
                )
                if debug_path
                is not None
                else None
            ),

        "canonical_crop_dir":
            str(
                crop_dir
            ),

        "canonical_mask_dir":
            str(
                mask_dir
            ),

        "canonical_rgba_dir":
            (
                str(
                    rgba_dir
                )
                if SAVE_RGBA_CROPS
                else None
            ),
    },
}


json_path = (
    OUT
    / "piece_layout.json"
)

json_path.write_text(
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
print("=" * 88)
print("PHASE 06D V2 COMPLETE")
print("=" * 88)

print()
print(
    "SAM3 pieces retained:",
    len(
        final_pieces
    ),
)

print(
    "Source orientations:",
    orientation_counts,
)

print(
    "Dominant source orientation:",
    dominant_source_orientation,
)

print()
if debug_path is not None:
    print(
        "1. Debug:",
        debug_path,
    )

print(
    "2. JSON:",
    json_path,
)

print(
    "3. Canonical RGB crops:",
    crop_dir,
)

print(
    "4. Canonical masks:",
    mask_dir,
)

if SAVE_RGBA_CROPS:
    print(
        "5. Canonical RGBA crops:",
        rgba_dir,
    )

print()
print(
    "IMPORTANT:"
)

print(
    "No extra material pieces were invented."
)

print(
    "No SAM3 boundary edge-snapping was performed."
)

print(
    "Every retained SAM3 plank was rectified by its OWN oriented geometry."
)

print(
    "The resulting canonical crops can be used by Phase 08 regardless of "
    "whether the source material was horizontal, vertical, diagonal, "
    "herringbone, or mixed."
)

print()
print(
    "Total runtime:",
    f"{time.perf_counter() - script_start_time:.3f} seconds",
)
