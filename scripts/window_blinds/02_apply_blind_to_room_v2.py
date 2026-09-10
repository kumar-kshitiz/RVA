import os
import json
import sys
from pathlib import Path

# ============================================================
# PROJECT PATHS
# ============================================================
#
# This file should be placed at:
#
#   scripts/window_blinds/02_apply_blind_to_room.py
#
# Therefore:
#   parents[0] -> scripts/window_blinds
#   parents[1] -> scripts
#   parents[2] -> project root
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = ROOT / "scripts"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import cv2
import numpy as np

from config import (
    ROOM_IMAGE as DEFAULT_ROOM_IMAGE,
)

REQUEST_ROOM_IMAGE = os.environ.get(
    "ROOM_IMAGE",
    "",
).strip()

ROOM_IMAGE = (
    Path(
        REQUEST_ROOM_IMAGE
    )
    .expanduser()
    .resolve()
    if REQUEST_ROOM_IMAGE
    else DEFAULT_ROOM_IMAGE
)


# ============================================================
# INPUT PATHS
# ============================================================

# Stage 1 output:
#
# Generated from:
#   slat.png
#   tape.png
#
# This is the ONE canonical blind asset that will be mapped to
# every physical window.
MASTER_BLIND_RGBA = (
    ROOT
    / "output"
    / "window_blinds"
    / "01_pattern"
    / "02_master_blind_rgba.png"
)

# Already stored MoGe output.
GEOMETRY_FILE = (
    ROOT
    / "output"
    / "02_moge"
    / "geometry.npz"
)

# Already stored SAM3 physical-window masks.
#
# The window segmentation stage should now produce one
# instance_*.png per physical window assembly.
WINDOW_DIR = (
    ROOT
    / "output"
    / "01_sam3"
    / "window"
)

SAM3_ROOT = (
    ROOT
    / "output"
    / "01_sam3"
)


# ============================================================
# OUTPUT
# ============================================================

OUTPUT_DIR = (
    ROOT
    / "output"
    / "window_blinds"
    / "02_room_mapping"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# MOUNT SETTINGS
# ============================================================
#
# "inside":
#   keep the outer window frame visible.
#
# "outside":
#   blind can extend over the outer frame.
#
# For your current use case "inside" is recommended.
# ============================================================

MOUNT_MODE = "inside"

# Because the SAM3 window mask includes the outer frame, the blind
# should be slightly inset from the full physical-window extent.
#
# Ratios are relative to each detected physical window.
INSIDE_MARGIN_LEFT_RATIO = 0.035
INSIDE_MARGIN_RIGHT_RATIO = 0.035
INSIDE_MARGIN_TOP_RATIO = 0.030
INSIDE_MARGIN_BOTTOM_RATIO = 0.035

# Outside-mount expansion if needed later.
OUTSIDE_EXPAND_LEFT_RATIO = 0.025
OUTSIDE_EXPAND_RIGHT_RATIO = 0.025
OUTSIDE_EXPAND_TOP_RATIO = 0.035
OUTSIDE_EXPAND_BOTTOM_RATIO = 0.025

# 1.0 -> blind covers full detected window height.
# 0.8 -> blind drops only 80% down.
BLIND_DROP_FRACTION = 1.0


# ============================================================
# WINDOW MASK / FRAME SETTINGS
# ============================================================

# Clip final blind to a slightly eroded physical-window mask.
# This prevents material from leaking onto wall/curtain edges.
WINDOW_CLIP_ERODE_PX = 2

# Use robust quantiles when converting the SAM3 physical-window
# mask to metric MoGe U/V extents.
WINDOW_EXTENT_LOW_Q = 0.01
WINDOW_EXTENT_HIGH_Q = 0.99


# ============================================================
# WINDOW SOURCE-OF-TRUTH + PERSPECTIVE QUAD
# ============================================================
#
# IMPORTANT:
#
# output/01_sam3/window/overlay.jpg is generated from union.png.
# Raw instance_*.png can still contain rejected false-positive
# detections. Therefore the renderer MUST prefer union.png.
#
# This directly fixes cases where a raw instance exists on a wall
# but is absent from overlay.jpg.
# ============================================================

USE_FINAL_WINDOW_UNION_AS_TRUTH = True

# Reject tiny connected components that somehow survive union.png.
MIN_FINAL_WINDOW_COMPONENT_AREA_RATIO = 0.004

# Basic physical-window shape guards.
MIN_WINDOW_BBOX_WIDTH_RATIO = 0.035
MIN_WINDOW_BBOX_HEIGHT_RATIO = 0.10

# Derive a real 4-corner window quadrilateral from the final SAM3
# physical-window mask. This quad controls the exact image-space
# perspective of the blind.
QUAD_APPROX_EPSILONS = [
    0.008,
    0.012,
    0.016,
    0.020,
    0.025,
    0.030,
    0.040,
]

# Keep blind inside the outer window frame.
#
# These are applied in QUAD coordinates, not as an axis-aligned box,
# so perspective is preserved.
QUAD_INSIDE_LEFT = 0.035
QUAD_INSIDE_RIGHT = 0.035
QUAD_INSIDE_TOP = 0.030
QUAD_INSIDE_BOTTOM = 0.035

# If outside mounting is used.
QUAD_OUTSIDE_LEFT = 0.025
QUAD_OUTSIDE_RIGHT = 0.025
QUAD_OUTSIDE_TOP = 0.035
QUAD_OUTSIDE_BOTTOM = 0.025

# Use the fitted 3D plane only when its support and projected window
# agree with the detected frame. Glass depth can be unreliable.
MIN_PLANE_INLIER_RATIO = 0.65
MAX_PLANE_CORNER_ERROR_RATIO = 0.12


# ============================================================
# MOGE PLANE FITTING
# ============================================================
#
# Window glass can have unreliable monocular depth.
#
# Therefore plane fitting is done primarily from the FRAME BAND
# near the boundary of the full physical-window mask.
# ============================================================

FRAME_INSIDE_BAND_PX = 12
FRAME_OUTSIDE_BAND_PX = 5

MIN_PLANE_POINTS = 600
MAX_PLANE_POINTS = 120000

RANSAC_ITERATIONS = 450
RANSAC_DISTANCE_THRESHOLD_M = 0.035

# After RANSAC, refine using SVD and reject remaining distant points.
PLANE_REFINE_ROUNDS = 3
PLANE_REFINE_THRESHOLD_M = 0.030


# ============================================================
# RENDER / SHARPNESS SETTINGS
# ============================================================

# High-quality inverse sampling from the Stage-1 blind asset.
REMAP_INTERPOLATION = cv2.INTER_LANCZOS4

# Mild sharpening after perspective mapping.
#
# Keep this conservative. Too much will create halos around slats.
ENABLE_SHARPEN = True
SHARPEN_SIGMA = 0.85
SHARPEN_AMOUNT = 0.22

# Edge feathering only at the overall blind/window boundary.
# Internal slat edges are preserved from the Stage-1 RGBA asset.
BLIND_EDGE_FEATHER_PX = 1.0


# ============================================================
# NATURAL LIGHTING
# ============================================================
#
# We do NOT copy bright glass appearance onto the blind.
#
# Instead, derive only low-frequency illumination from the room and
# the area immediately around the physical window.
# ============================================================

PRESERVE_ROOM_LIGHTING = True

ROOM_LIGHT_BLUR_SIGMA = 32.0

# 0 = ignore room lighting
# 1 = fully follow room lighting
ROOM_LIGHT_STRENGTH = 0.26

ROOM_LIGHT_MIN = 0.78
ROOM_LIGHT_MAX = 1.18

# Oblique windows should be slightly less front-lit.
VIEW_ANGLE_LIGHT_MIN = 0.90
VIEW_ANGLE_LIGHT_MAX = 1.00


# ============================================================
# BLIND CONTACT / SLAT SHADOW
# ============================================================
#
# The Stage-1 RGBA already contains transparent gaps.
#
# We create a subtle plane-aware shadow by offsetting the same
# alpha in WINDOW-LOCAL V coordinates, rather than shifting pixels
# blindly in screen space.
# ============================================================

ADD_PLANE_SHADOW = True

# Fraction of the physical blind height.
SHADOW_OFFSET_V_FRACTION = 0.006

SHADOW_BLUR_PX = 2.8
SHADOW_OPACITY = 0.20

# Prevent shadow from darkening the solid blind itself.
SHADOW_REMOVE_SOLID_FACTOR = 0.95


# ============================================================
# FOREGROUND OCCLUDERS
# ============================================================
#
# Objects in front of the window must remain in front of blinds.
# Curtains are especially important.
# ============================================================

PROTECT_CLASSES = [
    "curtain",
    "plant",
]

PROTECT_DILATE_PX = 1


# ============================================================
# DEBUG
# ============================================================

SAVE_DEBUG = True
PNG_COMPRESSION = 2


# ============================================================
# BASIC HELPERS
# ============================================================

def normalize(
    vector,
):
    vector = np.asarray(
        vector,
        dtype=np.float64,
    )

    length = float(
        np.linalg.norm(
            vector
        )
    )

    if length < 1e-10:
        raise RuntimeError(
            "Cannot normalize a zero-length vector."
        )

    return (
        vector
        /
        length
    )


def load_mask(
    path,
    width,
    height,
):
    mask = cv2.imread(
        str(
            path
        ),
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

    return (
        mask
        >
        127
    )


def keep_largest_component(
    mask,
):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(
            np.uint8
        ),
        connectivity=8,
    )

    if count <= 1:
        return mask

    areas = stats[
        1:,
        cv2.CC_STAT_AREA,
    ]

    largest = int(
        np.argmax(
            areas
        )
        +
        1
    )

    return (
        labels
        ==
        largest
    )


def erode_mask(
    mask,
    radius,
):
    if radius <= 0:
        return mask.copy()

    size = radius * 2 + 1

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (
            size,
            size,
        ),
    )

    result = cv2.erode(
        (
            mask.astype(
                np.uint8
            )
            *
            255
        ),
        kernel,
        iterations=1,
    )

    return (
        result
        >
        127
    )


def dilate_mask(
    mask,
    radius,
):
    if radius <= 0:
        return mask.copy()

    size = radius * 2 + 1

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (
            size,
            size,
        ),
    )

    result = cv2.dilate(
        (
            mask.astype(
                np.uint8
            )
            *
            255
        ),
        kernel,
        iterations=1,
    )

    return (
        result
        >
        127
    )


def mask_bbox(
    mask,
    pad=0,
):
    ys, xs = np.where(
        mask
    )

    if len(
        xs
    ) == 0:
        return None

    height, width = mask.shape

    x0 = max(
        0,
        int(
            xs.min()
        )
        -
        pad,
    )

    x1 = min(
        width,
        int(
            xs.max()
        )
        +
        1
        +
        pad,
    )

    y0 = max(
        0,
        int(
            ys.min()
        )
        -
        pad,
    )

    y1 = min(
        height,
        int(
            ys.max()
        )
        +
        1
        +
        pad,
    )

    return (
        x0,
        y0,
        x1,
        y1,
    )


def inward_alpha(
    mask,
    feather_px,
):
    if feather_px <= 0:
        return mask.astype(
            np.float32
        )

    mask_u8 = (
        mask.astype(
            np.uint8
        )
        *
        255
    )

    distance = cv2.distanceTransform(
        mask_u8,
        cv2.DIST_L2,
        5,
    )

    alpha = np.clip(
        distance
        /
        float(
            feather_px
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


# ============================================================
# WINDOW DISCOVERY
# ============================================================

def split_union_components(
    union_mask,
):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        union_mask.astype(
            np.uint8
        ),
        connectivity=8,
    )

    components = []

    for label in range(
        1,
        count,
    ):
        area = int(
            stats[
                label,
                cv2.CC_STAT_AREA,
            ]
        )

        if area < 100:
            continue

        components.append(
            labels
            ==
            label
        )

    return components


def discover_window_masks(
    width,
    height,
):
    """
    IMPORTANT:
    Prefer final union.png over raw instance_*.png.

    Why:
        instance_*.png contains raw SAM3 candidates.
        union.png is the cleaned/final window result used by overlay.jpg.

    Therefore, if overlay.jpg does not show a false window, this
    renderer will no longer use that rejected raw instance.
    """

    windows = []

    union_path = (
        WINDOW_DIR
        /
        "union.png"
    )

    if (
        USE_FINAL_WINDOW_UNION_AS_TRUTH
        and
        union_path.exists()
    ):
        union = load_mask(
            union_path,
            width,
            height,
        )

        if union is None:
            raise RuntimeError(
                f"Could not read final window union:\n{union_path}"
            )

        components = split_union_components(
            union
        )

        image_area = float(
            width
            *
            height
        )

        accepted = []

        for component in components:
            component = keep_largest_component(
                component
            )

            area = int(
                component.sum()
            )

            if (
                area
                /
                image_area
                <
                MIN_FINAL_WINDOW_COMPONENT_AREA_RATIO
            ):
                continue

            bbox = mask_bbox(
                component
            )

            if bbox is None:
                continue

            x0, y0, x1, y1 = bbox

            bw = (
                x1
                -
                x0
            )

            bh = (
                y1
                -
                y0
            )

            if (
                bw
                /
                float(
                    width
                )
                <
                MIN_WINDOW_BBOX_WIDTH_RATIO
            ):
                continue

            if (
                bh
                /
                float(
                    height
                )
                <
                MIN_WINDOW_BBOX_HEIGHT_RATIO
            ):
                continue

            accepted.append(
                {
                    "mask":
                        component,

                    "area":
                        area,

                    "bbox":
                        bbox,
                }
            )

        # Stable left-to-right ordering.
        accepted.sort(
            key=lambda item:
                item[
                    "bbox"
                ][
                    0
                ]
        )

        for index, item in enumerate(
            accepted
        ):
            windows.append(
                {
                    "index":
                        int(
                            index
                        ),

                    "source":
                        str(
                            union_path
                        )
                        +
                        f"#final_component_{index}",

                    "mask":
                        item[
                            "mask"
                        ],

                    "source_mode":
                        "final_union_component",
                }
            )

        if windows:
            print()
            print(
                "Window source-of-truth: final union.png"
            )

            print(
                "Raw instance_*.png window candidates are ignored."
            )

            return windows

        raise RuntimeError("No usable windows in final SAM3 window union.")

    # --------------------------------------------------------
    # Fallback ONLY if final union.png does not exist.
    # --------------------------------------------------------

    paths = sorted(
        WINDOW_DIR.glob(
            "instance_*.png"
        )
    )

    for index, path in enumerate(
        paths
    ):
        mask = load_mask(
            path,
            width,
            height,
        )

        if mask is None:
            continue

        mask = keep_largest_component(
            mask
        )

        if int(
            mask.sum()
        ) < 100:
            continue

        windows.append(
            {
                "index":
                    int(
                        index
                    ),

                "source":
                    str(
                        path
                    ),

                "mask":
                    mask,

                "source_mode":
                    "raw_instance_fallback",
            }
        )

    if not windows:
        raise RuntimeError(
            "No usable stored SAM3 window masks found at:\n"
            f"{WINDOW_DIR}"
        )

    print()
    print(
        "WARNING: final union.png was unavailable; "
        "falling back to raw instance_*.png."
    )

    return windows


# ============================================================
# WINDOW QUAD / IMAGE-SPACE PERSPECTIVE
# ============================================================

def order_quad_points(
    points,
):
    """
    Return:
        top-left, top-right, bottom-right, bottom-left
    """

    points = np.asarray(
        points,
        dtype=np.float32,
    ).reshape(
        4,
        2,
    )

    ordered = np.zeros(
        (
            4,
            2,
        ),
        dtype=np.float32,
    )

    sums = points.sum(
        axis=1
    )

    diffs = np.diff(
        points,
        axis=1,
    ).reshape(
        -1
    )

    ordered[
        0
    ] = points[
        np.argmin(
            sums
        )
    ]

    ordered[
        2
    ] = points[
        np.argmax(
            sums
        )
    ]

    ordered[
        1
    ] = points[
        np.argmin(
            diffs
        )
    ]

    ordered[
        3
    ] = points[
        np.argmax(
            diffs
        )
    ]

    return ordered


def polygon_area(
    points,
):
    points = np.asarray(
        points,
        dtype=np.float32,
    )

    x = points[
        :,
        0
    ]

    y = points[
        :,
        1
    ]

    return 0.5 * abs(
        float(
            np.dot(
                x,
                np.roll(
                    y,
                    -1,
                ),
            )
            -
            np.dot(
                y,
                np.roll(
                    x,
                    -1,
                ),
            )
        )
    )


def window_quad_from_mask(
    mask,
):
    """
    Derive the actual outer-window perspective from the final
    physical-window mask.

    Try a true 4-corner convex approximation first.
    Use minAreaRect only as a fallback.
    """

    mask_u8 = (
        mask.astype(
            np.uint8
        )
        *
        255
    )

    contours, _ = cv2.findContours(
        mask_u8,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    if not contours:
        raise RuntimeError(
            "Could not find a contour for final window mask."
        )

    contour = max(
        contours,
        key=cv2.contourArea,
    )

    hull = cv2.convexHull(
        contour
    )

    perimeter = float(
        cv2.arcLength(
            hull,
            True,
        )
    )

    chosen = None
    chosen_mode = None

    for epsilon_ratio in QUAD_APPROX_EPSILONS:
        approx = cv2.approxPolyDP(
            hull,
            epsilon_ratio
            *
            perimeter,
            True,
        )

        if len(
            approx
        ) == 4:
            candidate = order_quad_points(
                approx[
                    :,
                    0,
                    :
                ]
            )

            if polygon_area(
                candidate
            ) > 20.0:
                chosen = candidate
                chosen_mode = (
                    f"convex_approx_{epsilon_ratio:.3f}"
                )
                break

    if chosen is None:
        rect = cv2.minAreaRect(
            hull
        )

        box = cv2.boxPoints(
            rect
        )

        chosen = order_quad_points(
            box
        )

        chosen_mode = (
            "min_area_rect_fallback"
        )

    return (
        chosen.astype(
            np.float32
        ),
        chosen_mode,
    )


def window_quad_from_frame(room, window_mask, initial_quad):
    """Use four independently supported image edges to recover a clipped frame.

    The segmentation locates the window; it may lose a corner behind a plant
    or truncate the sill. Interior mullions are rejected because they cut
    through the accepted window pixels. No correction is made unless all four
    sides have substantial straight-edge support near the detected boundary.
    """
    quad = np.asarray(initial_quad, dtype=np.float64)
    center = quad.mean(axis=0)
    x0, y0, x1, y1 = mask_bbox(window_mask)
    span = min(x1 - x0, y1 - y0)
    pad = max(8, int(span * .25))
    h, w = window_mask.shape
    rx0, ry0 = max(0, x0-pad), max(0, y0-pad)
    rx1, ry1 = min(w, x1+pad), min(h, y1+pad)
    gray = cv2.cvtColor(room[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 40, 120)
    edge_distance = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)
    segments = cv2.HoughLinesP(edges, 1, np.pi / 720, threshold=max(15, int(span * .15)),
                               minLineLength=max(15, int(span * .3)), maxLineGap=6)
    if segments is None:
        return initial_quad, False
    segments = segments.reshape(-1, 2, 2).astype(float)
    segments += (rx0, ry0)
    ys, xs = np.where(window_mask)
    stride = max(1, len(xs) // 4000)
    samples = np.column_stack((xs[::stride], ys[::stride]))
    lines = []
    for index in range(4):
        a, b = quad[index], quad[(index + 1) % 4]
        direction = b - a
        length = np.linalg.norm(direction)
        direction /= length
        midpoint = (a + b) / 2
        normal = np.array([-direction[1], direction[0]])
        if np.dot(normal, center - midpoint) < 0:
            normal *= -1
        best = None
        for p, q in segments:
            vector = q - p
            support = np.linalg.norm(vector)
            if support < length * .15:
                continue
            vector /= support
            if abs(np.dot(vector, direction)) < np.cos(np.deg2rad(18)):
                continue
            n = np.array([-vector[1], vector[0]])
            if np.dot(n, normal) < 0:
                n *= -1
            d = -np.dot(n, p)
            # Candidate must enclose the window and remain near this side.
            if np.mean(samples @ n + d < -2.5) > .03:
                continue
            offset = float(np.dot(n, midpoint) + d)
            if offset < -3 or offset > span * .25:
                continue
            # Combine collinear edge fragments across mullion intersections.
            # A single Hough segment need not span the entire frame side.
            probe = np.linspace(a, b, max(20, int(length)))
            probe -= (probe @ n + d)[:, None] * n
            px = np.rint(probe[:, 0] - rx0).astype(int)
            py = np.rint(probe[:, 1] - ry0).astype(int)
            valid = (px >= 0) & (px < rx1-rx0) & (py >= 0) & (py < ry1-ry0)
            support_fraction = np.count_nonzero(
                edge_distance[py[valid], px[valid]] <= 2
            ) / len(probe)
            if support_fraction < .65:
                continue
            # Prefer the nearest enclosing frame edge, with a small bonus for
            # long support. This avoids snapping to outer trim or wall seams.
            score = abs(offset) / span + .04 * (1 - support_fraction)
            if best is None or score < best[0]:
                best = (score, np.array([n[0], n[1], d]))
        if best is None:
            return initial_quad, False
        lines.append(best[1])
    corners = []
    for index in range(4):
        corner = np.cross(lines[index - 1], lines[index])
        if abs(corner[2]) < 1e-6:
            return initial_quad, False
        corners.append(corner[:2] / corner[2])
    recovered = np.asarray(corners, dtype=np.float32)
    if not np.isfinite(recovered).all() or not cv2.isContourConvex(recovered):
        return initial_quad, False
    area_ratio = polygon_area(recovered) / max(polygon_area(initial_quad), 1)
    if not .9 <= area_ratio <= 1.5:
        return initial_quad, False
    if np.max(np.linalg.norm(recovered - quad, axis=1)) > span * .4:
        return initial_quad, False
    if (recovered[:, 0].min() < 0 or recovered[:, 0].max() >= w
            or recovered[:, 1].min() < 0 or recovered[:, 1].max() >= h):
        return initial_quad, False
    return recovered, True


def quad_point(quad, s, t):
    """Project window-local coordinates, preserving perspective for mount/drop."""
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(unit, np.asarray(quad, dtype=np.float32))
    point = np.array([[[s, t]]], dtype=np.float32)
    return cv2.perspectiveTransform(point, transform)[0, 0]


def build_blind_quad(
    outer_quad,
):
    """
    Build blind destination quad in the SAME perspective as the
    detected physical window.
    """

    if MOUNT_MODE == "inside":
        left = float(
            QUAD_INSIDE_LEFT
        )

        right = (
            1.0
            -
            float(
                QUAD_INSIDE_RIGHT
            )
        )

        top = float(
            QUAD_INSIDE_TOP
        )

        full_bottom = (
            1.0
            -
            float(
                QUAD_INSIDE_BOTTOM
            )
        )

    elif MOUNT_MODE == "outside":
        left = (
            -float(
                QUAD_OUTSIDE_LEFT
            )
        )

        right = (
            1.0
            +
            float(
                QUAD_OUTSIDE_RIGHT
            )
        )

        top = (
            -float(
                QUAD_OUTSIDE_TOP
            )
        )

        full_bottom = (
            1.0
            +
            float(
                QUAD_OUTSIDE_BOTTOM
            )
        )

    else:
        raise RuntimeError(
            f"Unknown MOUNT_MODE: {MOUNT_MODE}"
        )

    drop = float(
        np.clip(
            BLIND_DROP_FRACTION,
            0.05,
            1.0,
        )
    )

    bottom = (
        top
        +
        (
            full_bottom
            -
            top
        )
        *
        drop
    )

    blind_quad = np.stack(
        [
            quad_point(
                outer_quad,
                left,
                top,
            ),

            quad_point(
                outer_quad,
                right,
                top,
            ),

            quad_point(
                outer_quad,
                right,
                bottom,
            ),

            quad_point(
                outer_quad,
                left,
                bottom,
            ),
        ],
        axis=0,
    )

    return blind_quad.astype(
        np.float32
    )


def draw_window_quad_debug(
    room,
    outer_quad,
    blind_quad,
):
    debug = room.copy()

    outer_poly = np.round(
        outer_quad
    ).astype(
        np.int32
    ).reshape(
        -1,
        1,
        2,
    )

    blind_poly = np.round(
        blind_quad
    ).astype(
        np.int32
    ).reshape(
        -1,
        1,
        2,
    )

    cv2.polylines(
        debug,
        [
            outer_poly
        ],
        True,
        (
            0,
            255,
            0,
        ),
        2,
        cv2.LINE_AA,
    )

    cv2.polylines(
        debug,
        [
            blind_poly
        ],
        True,
        (
            0,
            0,
            255,
        ),
        2,
        cv2.LINE_AA,
    )

    labels = [
        "TL",
        "TR",
        "BR",
        "BL",
    ]

    for label, point in zip(
        labels,
        outer_quad,
    ):
        p = tuple(
            np.round(
                point
            ).astype(
                int
            )
        )

        cv2.circle(
            debug,
            p,
            5,
            (
                0,
                255,
                0,
            ),
            -1,
        )

        cv2.putText(
            debug,
            label,
            (
                p[
                    0
                ]
                +
                5,
                p[
                    1
                ]
                -
                5,
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (
                0,
                180,
                0,
            ),
            1,
            cv2.LINE_AA,
        )

    return debug


def quad_plane_metrics(
    quad,
    K_inv,
    plane,
):
    """
    Use MoGe plane + intrinsics to convert the exact image quad
    corners into 3D points and physical width/height.
    """

    rays = pixels_to_rays(
        quad[
            :,
            0
        ],
        quad[
            :,
            1
        ],
        K_inv,
    )

    points_3d, valid = intersect_rays_with_plane(
        rays,
        plane[
            "normal"
        ],
        plane[
            "d"
        ],
    )

    if not np.all(
        valid
    ):
        return None

    tl, tr, br, bl = points_3d

    top_w = float(
        np.linalg.norm(
            tr
            -
            tl
        )
    )

    bottom_w = float(
        np.linalg.norm(
            br
            -
            bl
        )
    )

    left_h = float(
        np.linalg.norm(
            bl
            -
            tl
        )
    )

    right_h = float(
        np.linalg.norm(
            br
            -
            tr
        )
    )

    width_m = (
        top_w
        +
        bottom_w
    ) * 0.5

    height_m = (
        left_h
        +
        right_h
    ) * 0.5

    return {
        "points_3d":
            points_3d,

        "width_m":
            float(
                width_m
            ),

        "height_m":
            float(
                height_m
            ),

        "top_width_m":
            float(
                top_w
            ),

        "bottom_width_m":
            float(
                bottom_w
            ),

        "left_height_m":
            float(
                left_h
            ),

        "right_height_m":
            float(
                right_h
            ),
    }


# ============================================================
# MASTER BLIND
# ============================================================

def load_master_blind(
    path,
):
    rgba = cv2.imread(
        str(
            path
        ),
        cv2.IMREAD_UNCHANGED,
    )

    if rgba is None:
        raise RuntimeError(
            f"Could not load master blind:\n{path}"
        )

    if rgba.ndim != 3:
        raise RuntimeError(
            "Master blind must be an RGBA PNG."
        )

    if rgba.shape[
        2
    ] == 4:
        bgr = rgba[
            ...,
            :3
        ].copy()

        alpha = rgba[
            ...,
            3
        ].copy()

    elif rgba.shape[
        2
    ] == 3:
        bgr = rgba.copy()

        alpha = np.full(
            rgba.shape[
                :2
            ],
            255,
            dtype=np.uint8,
        )

    else:
        raise RuntimeError(
            "Unsupported master blind channel count."
        )

    return {
        "bgr":
            bgr,

        "alpha":
            alpha,

        "width":
            int(
                bgr.shape[
                    1
                ]
            ),

        "height":
            int(
                bgr.shape[
                    0
                ]
            ),
    }


# ============================================================
# CAMERA INTRINSICS
# ============================================================

def prepare_intrinsics(
    intrinsics,
    width,
    height,
):
    """
    Convert normalized MoGe intrinsics to pixel intrinsics if needed.
    """

    K = np.asarray(
        intrinsics,
        dtype=np.float64,
    ).copy()

    if K.shape != (
        3,
        3,
    ):
        raise RuntimeError(
            f"Expected intrinsics shape (3,3), got {K.shape}."
        )

    fx = abs(
        float(
            K[
                0,
                0
            ]
        )
    )

    fy = abs(
        float(
            K[
                1,
                1
            ]
        )
    )

    # Typical normalized MoGe intrinsics have focal values close
    # to 0..3 instead of hundreds/thousands.
    if (
        fx
        <
        10.0
        and
        fy
        <
        10.0
    ):
        K[
            0,
            0
        ] *= width

        K[
            1,
            1
        ] *= height

        K[
            0,
            2
        ] *= width

        K[
            1,
            2
        ] *= height

    return K


def pixels_to_rays(
    xs,
    ys,
    K_inv,
):
    xs = np.asarray(
        xs,
        dtype=np.float64,
    )

    ys = np.asarray(
        ys,
        dtype=np.float64,
    )

    pixels = np.stack(
        [
            xs,
            ys,
            np.ones_like(
                xs
            ),
        ],
        axis=0,
    )

    rays = (
        K_inv
        @
        pixels
    ).T

    return rays


def intersect_rays_with_plane(
    rays,
    normal,
    d,
):
    denominator = (
        rays
        @
        normal
    )

    valid = (
        np.abs(
            denominator
        )
        >
        1e-9
    )

    t = np.full(
        len(
            rays
        ),
        np.nan,
        dtype=np.float64,
    )

    t[
        valid
    ] = (
        -float(
            d
        )
        /
        denominator[
            valid
        ]
    )

    valid &= (
        t
        >
        0.0
    )

    points = (
        rays
        *
        t[
            :,
            None
        ]
    )

    return (
        points,
        valid,
    )


# ============================================================
# ROBUST WINDOW PLANE
# ============================================================

def plane_from_three_points(
    a,
    b,
    c,
):
    ab = (
        b
        -
        a
    )

    ac = (
        c
        -
        a
    )

    normal = np.cross(
        ab,
        ac,
    )

    norm = float(
        np.linalg.norm(
            normal
        )
    )

    if norm < 1e-8:
        return None

    normal = (
        normal
        /
        norm
    )

    d = -float(
        np.dot(
            normal,
            a,
        )
    )

    return (
        normal,
        d,
    )


def fit_plane_svd(
    points,
):
    center = np.mean(
        points,
        axis=0,
    )

    centered = (
        points
        -
        center
    )

    covariance = (
        centered.T
        @
        centered
    )

    _, eigenvectors = np.linalg.eigh(
        covariance
    )

    normal = normalize(
        eigenvectors[
            :,
            0
        ]
    )

    # MoGe camera coordinates are normally +Z forward.
    # Prefer a normal roughly facing back toward the camera.
    if normal[
        2
    ] > 0:
        normal = -normal

    d = -float(
        np.dot(
            normal,
            center,
        )
    )

    return (
        normal,
        d,
        center,
    )


def robust_plane_ransac(
    points,
):
    points = np.asarray(
        points,
        dtype=np.float64,
    )

    finite = np.isfinite(
        points
    ).all(
        axis=1
    )

    points = points[
        finite
    ]

    if len(
        points
    ) < MIN_PLANE_POINTS:
        raise RuntimeError(
            f"Too few valid plane points: {len(points)}"
        )

    if len(
        points
    ) > MAX_PLANE_POINTS:
        rng = np.random.default_rng(
            1234
        )

        ids = rng.choice(
            len(
                points
            ),
            size=MAX_PLANE_POINTS,
            replace=False,
        )

        points = points[
            ids
        ]

    rng = np.random.default_rng(
        5678
    )

    best_inliers = None
    best_count = -1
    best_error = np.inf

    point_count = len(
        points
    )

    for _ in range(
        RANSAC_ITERATIONS
    ):
        ids = rng.choice(
            point_count,
            size=3,
            replace=False,
        )

        plane = plane_from_three_points(
            points[
                ids[
                    0
                ]
            ],
            points[
                ids[
                    1
                ]
            ],
            points[
                ids[
                    2
                ]
            ],
        )

        if plane is None:
            continue

        normal, d = plane

        distances = np.abs(
            points
            @
            normal
            +
            d
        )

        inliers = (
            distances
            <=
            RANSAC_DISTANCE_THRESHOLD_M
        )

        count = int(
            inliers.sum()
        )

        if count <= 0:
            continue

        error = float(
            np.mean(
                distances[
                    inliers
                ]
            )
        )

        if (
            count
            >
            best_count
            or
            (
                count
                ==
                best_count
                and
                error
                <
                best_error
            )
        ):
            best_inliers = inliers
            best_count = count
            best_error = error

    if (
        best_inliers
        is None
        or
        int(
            best_inliers.sum()
        )
        <
        MIN_PLANE_POINTS
    ):
        # Fallback to all points.
        working = points

    else:
        working = points[
            best_inliers
        ]

    # Iterative SVD refinement.
    for _ in range(
        PLANE_REFINE_ROUNDS
    ):
        normal, d, center = fit_plane_svd(
            working
        )

        distances = np.abs(
            working
            @
            normal
            +
            d
        )

        keep = (
            distances
            <=
            PLANE_REFINE_THRESHOLD_M
        )

        if int(
            keep.sum()
        ) < MIN_PLANE_POINTS:
            break

        working = working[
            keep
        ]

    normal, d, center = fit_plane_svd(
        working
    )

    return {
        "normal":
            normal,

        "d":
            float(
                d
            ),

        "origin":
            center,

        "inlier_count": int(np.count_nonzero(
            np.abs(points @ normal + d) <= PLANE_REFINE_THRESHOLD_M
        )),
        "inlier_ratio": float(np.mean(
            np.abs(points @ normal + d) <= PLANE_REFINE_THRESHOLD_M
        )),
    }


def build_frame_band(
    window_mask,
):
    """
    Prefer a band immediately INSIDE the full physical window mask.

    If too little geometry survives there, also include a very small
    outside band around the frame.
    """

    inside_eroded = erode_mask(
        window_mask,
        FRAME_INSIDE_BAND_PX,
    )

    inside_band = (
        window_mask
        &
        (
            ~inside_eroded
        )
    )

    outside_dilated = dilate_mask(
        window_mask,
        FRAME_OUTSIDE_BAND_PX,
    )

    outside_band = (
        outside_dilated
        &
        (
            ~window_mask
        )
    )

    return (
        inside_band
        |
        outside_band
    )


def fit_window_plane(
    window_mask,
    points,
    valid_geometry,
):
    frame_band = build_frame_band(
        window_mask
    )

    fit_mask = (
        frame_band
        &
        valid_geometry
    )

    fit_points = points[
        fit_mask
    ]

    fit_points = fit_points[
        np.isfinite(
            fit_points
        ).all(
            axis=1
        )
    ]

    source = (
        "frame_band"
    )

    if len(
        fit_points
    ) < MIN_PLANE_POINTS:
        fit_mask = (
            window_mask
            &
            valid_geometry
        )

        fit_points = points[
            fit_mask
        ]

        fit_points = fit_points[
            np.isfinite(
                fit_points
            ).all(
                axis=1
            )
        ]

        source = (
            "window_mask_fallback"
        )

    result = robust_plane_ransac(
        fit_points
    )

    result[
        "fit_source"
    ] = source

    result[
        "fit_mask"
    ] = fit_mask

    return result


# ============================================================
# WINDOW PLANE BASIS
# ============================================================

def create_window_basis(
    normal,
):
    """
    MoGe camera coordinate convention used here:

        +X -> image right
        +Y -> image down
        +Z -> forward

    Project image-down onto the physical window plane to get V.
    """

    camera_down = np.array(
        [
            0.0,
            1.0,
            0.0,
        ],
        dtype=np.float64,
    )

    camera_right = np.array(
        [
            1.0,
            0.0,
            0.0,
        ],
        dtype=np.float64,
    )

    v_axis = (
        camera_down
        -
        np.dot(
            camera_down,
            normal,
        )
        *
        normal
    )

    if float(
        np.linalg.norm(
            v_axis
        )
    ) < 1e-6:
        raise RuntimeError(
            "Could not create vertical axis for window plane."
        )

    v_axis = normalize(
        v_axis
    )

    if float(
        np.dot(
            v_axis,
            camera_down,
        )
    ) < 0:
        v_axis = -v_axis

    u_axis = normalize(
        np.cross(
            v_axis,
            normal,
        )
    )

    if float(
        np.dot(
            u_axis,
            camera_right,
        )
    ) < 0:
        u_axis = -u_axis

    return (
        u_axis,
        v_axis,
    )


def points_to_uv(
    points,
    origin,
    u_axis,
    v_axis,
):
    relative = (
        points
        -
        origin.reshape(
            1,
            3,
        )
    )

    u = (
        relative
        @
        u_axis
    )

    v = (
        relative
        @
        v_axis
    )

    return (
        u,
        v,
    )


# ============================================================
# PHYSICAL WINDOW EXTENTS
# ============================================================

def estimate_window_extents(
    window_mask,
    K_inv,
    plane,
    u_axis,
    v_axis,
):
    ys, xs = np.where(
        window_mask
    )

    if len(
        xs
    ) < 50:
        raise RuntimeError(
            "Window mask is too small."
        )

    rays = pixels_to_rays(
        xs,
        ys,
        K_inv,
    )

    projected, valid = intersect_rays_with_plane(
        rays,
        plane[
            "normal"
        ],
        plane[
            "d"
        ],
    )

    projected = projected[
        valid
    ]

    if len(
        projected
    ) < 50:
        raise RuntimeError(
            "Could not project enough window pixels onto fitted plane."
        )

    u, v = points_to_uv(
        projected,
        plane[
            "origin"
        ],
        u_axis,
        v_axis,
    )

    u0 = float(
        np.quantile(
            u,
            WINDOW_EXTENT_LOW_Q,
        )
    )

    u1 = float(
        np.quantile(
            u,
            WINDOW_EXTENT_HIGH_Q,
        )
    )

    v0 = float(
        np.quantile(
            v,
            WINDOW_EXTENT_LOW_Q,
        )
    )

    v1 = float(
        np.quantile(
            v,
            WINDOW_EXTENT_HIGH_Q,
        )
    )

    if (
        u1
        <=
        u0
        or
        v1
        <=
        v0
    ):
        raise RuntimeError(
            "Invalid physical window extents."
        )

    return (
        u0,
        u1,
        v0,
        v1,
    )


def build_blind_rect(
    window_extents,
):
    u0, u1, v0, v1 = window_extents

    width_m = (
        u1
        -
        u0
    )

    height_m = (
        v1
        -
        v0
    )

    if MOUNT_MODE == "inside":
        bu0 = (
            u0
            +
            width_m
            *
            INSIDE_MARGIN_LEFT_RATIO
        )

        bu1 = (
            u1
            -
            width_m
            *
            INSIDE_MARGIN_RIGHT_RATIO
        )

        bv0 = (
            v0
            +
            height_m
            *
            INSIDE_MARGIN_TOP_RATIO
        )

        full_bottom = (
            v1
            -
            height_m
            *
            INSIDE_MARGIN_BOTTOM_RATIO
        )

    elif MOUNT_MODE == "outside":
        bu0 = (
            u0
            -
            width_m
            *
            OUTSIDE_EXPAND_LEFT_RATIO
        )

        bu1 = (
            u1
            +
            width_m
            *
            OUTSIDE_EXPAND_RIGHT_RATIO
        )

        bv0 = (
            v0
            -
            height_m
            *
            OUTSIDE_EXPAND_TOP_RATIO
        )

        full_bottom = (
            v1
            +
            height_m
            *
            OUTSIDE_EXPAND_BOTTOM_RATIO
        )

    else:
        raise RuntimeError(
            f"Unknown MOUNT_MODE: {MOUNT_MODE}"
        )

    if (
        bu1
        <=
        bu0
        or
        full_bottom
        <=
        bv0
    ):
        raise RuntimeError(
            "Blind rectangle became invalid."
        )

    drop = float(
        np.clip(
            BLIND_DROP_FRACTION,
            0.05,
            1.0,
        )
    )

    bv1 = (
        bv0
        +
        (
            full_bottom
            -
            bv0
        )
        *
        drop
    )

    return (
        float(
            bu0
        ),
        float(
            bu1
        ),
        float(
            bv0
        ),
        float(
            bv1
        ),
    )


# ============================================================
# WINDOW PLANE PROJECTION
# ============================================================

def prepare_window_mapping(window_mask, points, valid_geometry, K, K_inv, room=None):
    """Recover a rectangular blind plane, retaining an outline fallback per window.

    The mask supplies the window's orientation (including camera roll). Depth
    supplies its plane; camera intrinsics project physical corners back into
    the room. A frame agreement check prevents glass depth from moving blinds
    away from the detected window.
    """
    mask_quad, quad_mode = window_quad_from_mask(window_mask)
    detected_quad = mask_quad.copy()
    frame_verified = False
    if room is not None:
        mask_quad, frame_verified = window_quad_from_frame(room, window_mask, mask_quad)
    placement_mask = window_mask.copy()
    if frame_verified:
        # Recover missing boundary regions only with explicit occluder masks.
        # Keep holes inside the original silhouette (unclassified foreground).
        occluders_ready = all((SAM3_ROOT / name / "union.png").exists()
                              for name in PROTECT_CLASSES)
        if occluders_ready:
            filled = np.zeros_like(window_mask, dtype=np.uint8)
            contours, _ = cv2.findContours(window_mask.astype(np.uint8),
                                          cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(filled, contours, -1, 1, cv2.FILLED)
            holes = (filled > 0) & ~window_mask
            filled[:] = 0
            cv2.fillConvexPoly(filled, np.rint(mask_quad).astype(np.int32), 1)
            placement_mask = (filled > 0) & ~holes
    mapping = {
        "outer_quad": mask_quad,
        "placement_mask": placement_mask,
        "blind_quad": build_blind_quad(mask_quad),
        "fit_mask": np.zeros_like(window_mask),
        "view_light": 1.0,
        "metadata": {
            "quad_mode": "image_frame_edges" if frame_verified else quad_mode,
            "frame_verified": frame_verified,
            "detected_mask_quad_px": detected_quad.astype(float).tolist(),
            "mapping_mode": "image_frame" if frame_verified else "mask_quad_fallback",
            "fallback_reason": None,
            "mask_quad_px": mask_quad.astype(float).tolist(),
            "plane_fit_source": None,
            "plane_inliers": 0,
            "plane_inlier_ratio": None,
            "plane_normal": None,
            "plane_d": None,
            "plane_origin": None,
            "u_axis": None,
            "v_axis": None,
            "view_cosine": None,
            "window_width_m": None,
            "window_height_m": None,
            "metric_uv_extent": None,
            "blind_metric_extent": None,
        },
    }
    meta = mapping["metadata"]
    try:
        plane = fit_window_plane(placement_mask, points, valid_geometry)
        mapping["fit_mask"] = plane["fit_mask"]
        meta.update(plane_fit_source=plane["fit_source"],
                    plane_inliers=plane["inlier_count"],
                    plane_inlier_ratio=plane["inlier_ratio"])
        if plane["inlier_ratio"] < MIN_PLANE_INLIER_RATIO:
            raise RuntimeError("Window depth does not support a reliable plane.")
        metrics = quad_plane_metrics(mask_quad, K_inv, plane)
        if metrics is None:
            raise RuntimeError("Window corners do not intersect the plane in front of the camera.")
        tl, tr, br, bl = metrics["points_3d"]
        u_axis = normalize((tr - tl) + (br - bl))
        v_axis = normalize(np.cross(plane["normal"], u_axis))
        if np.dot(v_axis, (bl - tl) + (br - tr)) < 0:
            v_axis = -v_axis
        u, v = points_to_uv(metrics["points_3d"], plane["origin"], u_axis, v_axis)
        u0, u1 = float((u[0] + u[3]) / 2), float((u[1] + u[2]) / 2)
        v0, v1 = float((v[0] + v[1]) / 2), float((v[2] + v[3]) / 2)
        if u1 <= u0 or v1 <= v0:
            raise RuntimeError("Invalid physical window dimensions.")
        corners = (plane["origin"]
                   + np.array([u0, u1, u1, u0])[:, None] * u_axis
                   + np.array([v0, v0, v1, v1])[:, None] * v_axis)
        if not np.isfinite(corners).all() or np.any(corners[:, 2] <= 0):
            raise RuntimeError("Projected window lies behind the camera.")
        projected = corners @ K.T
        outer_quad = (projected[:, :2] / projected[:, 2:]).astype(np.float32)
        shortest_edge = min(np.linalg.norm(mask_quad[(i + 1) % 4] - mask_quad[i])
                            for i in range(4))
        corner_error = float(np.max(np.linalg.norm(outer_quad - mask_quad, axis=1)))
        meta["plane_corner_error_px"] = corner_error
        if corner_error > max(2.0, shortest_edge * MAX_PLANE_CORNER_ERROR_RATIO):
            raise RuntimeError("Depth plane disagrees with the detected window frame.")
        # Visible frame edges are stronger placement evidence than monocular
        # depth through glass. Depth must not tilt a verified sill or header.
        if frame_verified:
            outer_quad = mask_quad
        blind_quad = build_blind_quad(outer_quad)
        blind_metrics = quad_plane_metrics(blind_quad, K_inv, plane)
        if blind_metrics is None:
            raise RuntimeError("Blind mount does not intersect the window plane.")
        bu, bv = points_to_uv(blind_metrics["points_3d"], plane["origin"], u_axis, v_axis)
        view_cos = abs(float(np.dot(plane["normal"], normalize(-plane["origin"]))))
        mapping.update(outer_quad=outer_quad, blind_quad=blind_quad,
                       view_light=VIEW_ANGLE_LIGHT_MIN +
                       (VIEW_ANGLE_LIGHT_MAX - VIEW_ANGLE_LIGHT_MIN) * np.clip(view_cos, 0, 1))
        meta.update(
            mapping_mode="image_frame_with_moge" if frame_verified else "moge_window_plane",
            plane_normal=plane["normal"].tolist(), plane_d=plane["d"],
            plane_origin=plane["origin"].tolist(), u_axis=u_axis.tolist(), v_axis=v_axis.tolist(),
            view_cosine=view_cos, window_width_m=u1-u0, window_height_m=v1-v0,
            metric_uv_extent=dict(u_min=u0, u_max=u1, v_min=v0, v_max=v1),
            blind_metric_extent=dict(u_min=float(bu.min()), u_max=float(bu.max()),
                                     v_min=float(bv.min()), v_max=float(bv.max()),
                                     width=blind_metrics["width_m"], height=blind_metrics["height_m"]),
        )
    except (RuntimeError, np.linalg.LinAlgError) as error:
        meta["fallback_reason"] = str(error)
    return mapping


# ============================================================
# FOREGROUND PROTECTION
# ============================================================

def build_protection_mask(
    width,
    height,
):
    protect = np.zeros(
        (
            height,
            width,
        ),
        dtype=bool,
    )

    found = []

    for class_name in PROTECT_CLASSES:
        class_dir = (
            SAM3_ROOT
            /
            class_name
        )

        union_path = (
            class_dir
            /
            "union.png"
        )

        mask = load_mask(
            union_path,
            width,
            height,
        )

        if mask is None:
            continue

        protect |= mask

        found.append(
            class_name
        )

    if (
        PROTECT_DILATE_PX
        >
        0
        and
        np.any(
            protect
        )
    ):
        protect = dilate_mask(
            protect,
            PROTECT_DILATE_PX,
        )

    return (
        protect,
        found,
    )


# ============================================================
# ROOM LIGHTING
# ============================================================

def compute_room_luminance(
    room_bgr,
):
    room_float = (
        room_bgr.astype(
            np.float32
        )
        /
        255.0
    )

    luminance = (
        room_float[
            ...,
            2
        ]
        *
        0.2126
        +
        room_float[
            ...,
            1
        ]
        *
        0.7152
        +
        room_float[
            ...,
            0
        ]
        *
        0.0722
    )

    low = cv2.GaussianBlur(
        luminance,
        (
            0,
            0,
        ),
        sigmaX=ROOM_LIGHT_BLUR_SIGMA,
        sigmaY=ROOM_LIGHT_BLUR_SIGMA,
    )

    return low


def window_lighting_map(
    room_low_luminance,
    window_mask,
):
    """
    Reference illumination from a ring around the full window,
    not from the bright glass itself.
    """

    outer = dilate_mask(
        window_mask,
        16,
    )

    inner = dilate_mask(
        window_mask,
        3,
    )

    ring = (
        outer
        &
        (
            ~inner
        )
    )

    values = room_low_luminance[
        ring
    ]

    if len(
        values
    ) < 20:
        values = room_low_luminance[
            window_mask
        ]

    if len(
        values
    ) == 0:
        reference = 1.0

    else:
        reference = float(
            np.median(
                values
            )
        )

    ratio = (
        room_low_luminance
        /
        max(
            reference,
            1e-5,
        )
    )

    ratio = np.clip(
        ratio,
        ROOM_LIGHT_MIN,
        ROOM_LIGHT_MAX,
    )

    # Keep only a subtle amount of the original room illumination.
    lighting = (
        1.0
        +
        (
            ratio
            -
            1.0
        )
        *
        ROOM_LIGHT_STRENGTH
    )

    return lighting.astype(
        np.float32
    )


# ============================================================
# SHARPENING
# ============================================================

def sharpen_image(
    image,
):
    if not ENABLE_SHARPEN:
        return image

    blurred = cv2.GaussianBlur(
        image,
        (
            0,
            0,
        ),
        sigmaX=SHARPEN_SIGMA,
        sigmaY=SHARPEN_SIGMA,
    )

    sharp = (
        image.astype(
            np.float32
        )
        *
        (
            1.0
            +
            SHARPEN_AMOUNT
        )
        -
        blurred.astype(
            np.float32
        )
        *
        SHARPEN_AMOUNT
    )

    return np.clip(
        sharp,
        0,
        255,
    ).astype(
        np.uint8
    )


# ============================================================
# GEOMETRY-AWARE BLIND REMAP
# ============================================================

def remap_master_blind_to_window(
    master,
    room_shape,
    bbox,
    K_inv,
    plane,
    u_axis,
    v_axis,
    blind_rect,
    clip_mask,
):
    room_h, room_w = room_shape[
        :2
    ]

    x0, y0, x1, y1 = bbox

    region_w = (
        x1
        -
        x0
    )

    region_h = (
        y1
        -
        y0
    )

    xs = np.arange(
        x0,
        x1,
        dtype=np.float64,
    )

    ys = np.arange(
        y0,
        y1,
        dtype=np.float64,
    )

    xx, yy = np.meshgrid(
        xs,
        ys,
    )

    rays = pixels_to_rays(
        xx.ravel(),
        yy.ravel(),
        K_inv,
    )

    plane_points, valid = intersect_rays_with_plane(
        rays,
        plane[
            "normal"
        ],
        plane[
            "d"
        ],
    )

    u, v = points_to_uv(
        plane_points,
        plane[
            "origin"
        ],
        u_axis,
        v_axis,
    )

    bu0, bu1, bv0, bv1 = blind_rect

    nu = (
        u
        -
        bu0
    ) / max(
        bu1
        -
        bu0,
        1e-9,
    )

    nv = (
        v
        -
        bv0
    ) / max(
        bv1
        -
        bv0,
        1e-9,
    )

    inside = (
        valid
        &
        (
            nu
            >=
            0.0
        )
        &
        (
            nu
            <=
            1.0
        )
        &
        (
            nv
            >=
            0.0
        )
        &
        (
            nv
            <=
            1.0
        )
    )

    nu = nu.reshape(
        region_h,
        region_w,
    )

    nv = nv.reshape(
        region_h,
        region_w,
    )

    inside = inside.reshape(
        region_h,
        region_w,
    )

    local_clip = clip_mask[
        y0:y1,
        x0:x1,
    ]

    inside &= (
        local_clip
    )

    map_x = (
        nu
        *
        (
            master[
                "width"
            ]
            -
            1
        )
    ).astype(
        np.float32
    )

    map_y = (
        nv
        *
        (
            master[
                "height"
            ]
            -
            1
        )
    ).astype(
        np.float32
    )

    mapped_bgr = cv2.remap(
        master[
            "bgr"
        ],
        map_x,
        map_y,
        interpolation=REMAP_INTERPOLATION,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(
            0,
            0,
            0,
        ),
    )

    mapped_alpha = cv2.remap(
        master[
            "alpha"
        ],
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(
        np.float32
    ) / 255.0

    mapped_alpha[
        ~inside
    ] = 0.0

    # Mild feather only around the overall blind/window region.
    region_alpha = inward_alpha(
        inside,
        BLIND_EDGE_FEATHER_PX,
    )

    mapped_alpha *= (
        region_alpha
    )

    # --------------------------------------------------------
    # Plane-aware shadow.
    #
    # Sample the SAME master alpha at a small negative V offset.
    # This moves its shadow downward in physical window coordinates.
    # --------------------------------------------------------

    if ADD_PLANE_SHADOW:
        shadow_nv = (
            nv
            -
            SHADOW_OFFSET_V_FRACTION
        )

        shadow_map_y = (
            shadow_nv
            *
            (
                master[
                    "height"
                ]
                -
                1
            )
        ).astype(
            np.float32
        )

        shadow_alpha = cv2.remap(
            master[
                "alpha"
            ],
            map_x,
            shadow_map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        ).astype(
            np.float32
        ) / 255.0

        shadow_alpha[
            ~inside
        ] = 0.0

        # Shadow only where solid geometry has moved away.
        shadow_alpha = np.maximum(
            shadow_alpha
            -
            mapped_alpha
            *
            SHADOW_REMOVE_SOLID_FACTOR,
            0.0,
        )

        if SHADOW_BLUR_PX > 0:
            shadow_alpha = cv2.GaussianBlur(
                shadow_alpha,
                (
                    0,
                    0,
                ),
                sigmaX=SHADOW_BLUR_PX,
                sigmaY=SHADOW_BLUR_PX,
            )

        shadow_alpha *= (
            SHADOW_OPACITY
        )

    else:
        shadow_alpha = np.zeros(
            (
                region_h,
                region_w,
            ),
            dtype=np.float32,
        )

    # --------------------------------------------------------
    # Full-room-sized outputs.
    # --------------------------------------------------------

    full_bgr = np.zeros(
        (
            room_h,
            room_w,
            3,
        ),
        dtype=np.uint8,
    )

    full_alpha = np.zeros(
        (
            room_h,
            room_w,
        ),
        dtype=np.float32,
    )

    full_shadow = np.zeros(
        (
            room_h,
            room_w,
        ),
        dtype=np.float32,
    )

    full_bgr[
        y0:y1,
        x0:x1,
    ] = mapped_bgr

    full_alpha[
        y0:y1,
        x0:x1,
    ] = mapped_alpha

    full_shadow[
        y0:y1,
        x0:x1,
    ] = shadow_alpha

    return (
        full_bgr,
        full_alpha,
        full_shadow,
    )



# ============================================================
# EXACT QUAD HOMOGRAPHY MAPPING
# ============================================================

def warp_master_blind_to_quad(
    master,
    room_shape,
    blind_quad,
    clip_mask,
):
    """
    Project the canonical blind asset using the recovered window-plane quad.
    The caller falls back to the detected outline when depth is unreliable.
    Mount margins, drop and shadows share the same projective coordinates.
    """

    room_h, room_w = room_shape[
        :2
    ]

    src = np.array(
        [
            [
                0.0,
                0.0,
            ],
            [
                float(
                    master[
                        "width"
                    ]
                    -
                    1
                ),
                0.0,
            ],
            [
                float(
                    master[
                        "width"
                    ]
                    -
                    1
                ),
                float(
                    master[
                        "height"
                    ]
                    -
                    1
                ),
            ],
            [
                0.0,
                float(
                    master[
                        "height"
                    ]
                    -
                    1
                ),
            ],
        ],
        dtype=np.float32,
    )

    dst = blind_quad.astype(
        np.float32
    )

    H = cv2.getPerspectiveTransform(
        src,
        dst,
    )

    warped_bgr = cv2.warpPerspective(
        master[
            "bgr"
        ],
        H,
        (
            room_w,
            room_h,
        ),
        flags=REMAP_INTERPOLATION,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(
            0,
            0,
            0,
        ),
    )

    warped_alpha = cv2.warpPerspective(
        master[
            "alpha"
        ],
        H,
        (
            room_w,
            room_h,
        ),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(
        np.float32
    ) / 255.0

    # Clip to the detected window or its independently verified frame opening.
    warped_alpha[
        ~clip_mask
    ] = 0.0

    # Preserve sharp internal slat/tape edges; feather only outer
    # physical-window boundary.
    outer_alpha = inward_alpha(
        clip_mask,
        BLIND_EDGE_FEATHER_PX,
    )

    warped_alpha *= (
        outer_alpha
    )

    # --------------------------------------------------------
    # Plane-aligned shadow direction.
    # --------------------------------------------------------

    if ADD_PLANE_SHADOW:
        shift = np.eye(3, dtype=np.float64)
        shift[1, 2] = (master["height"] - 1) * SHADOW_OFFSET_V_FRACTION
        shifted_alpha = cv2.warpPerspective(
            master["alpha"], H @ shift, (room_w, room_h),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        ).astype(np.float32) / 255.0

        shadow_alpha = np.maximum(
            shifted_alpha
            -
            warped_alpha
            *
            SHADOW_REMOVE_SOLID_FACTOR,
            0.0,
        )

        if SHADOW_BLUR_PX > 0:
            shadow_alpha = cv2.GaussianBlur(
                shadow_alpha,
                (
                    0,
                    0,
                ),
                sigmaX=SHADOW_BLUR_PX,
                sigmaY=SHADOW_BLUR_PX,
            )

        shadow_alpha[
            ~clip_mask
        ] = 0.0

        shadow_alpha *= (
            SHADOW_OPACITY
        )

    else:
        shadow_alpha = np.zeros(
            (
                room_h,
                room_w,
            ),
            dtype=np.float32,
        )

    return (
        warped_bgr,
        warped_alpha,
        shadow_alpha,
        H,
    )



# ============================================================
# COMPOSITING
# ============================================================

def apply_shadow(
    image,
    shadow_alpha,
):
    factor = (
        1.0
        -
        np.clip(
            shadow_alpha,
            0.0,
            1.0,
        )
    )

    output = (
        image.astype(
            np.float32
        )
        *
        factor[
            :,
            :,
            None,
        ]
    )

    return np.clip(
        output,
        0,
        255,
    ).astype(
        np.uint8
    )


def composite(
    base,
    overlay,
    alpha,
):
    alpha = np.clip(
        alpha,
        0.0,
        1.0,
    ).astype(
        np.float32
    )

    alpha3 = alpha[
        :,
        :,
        None,
    ]

    output = (
        base.astype(
            np.float32
        )
        *
        (
            1.0
            -
            alpha3
        )
        +
        overlay.astype(
            np.float32
        )
        *
        alpha3
    )

    return np.clip(
        output,
        0,
        255,
    ).astype(
        np.uint8
    )


# ============================================================
# LOAD ROOM
# ============================================================

print()
print("=" * 94)
print("WINDOW BLINDS - MOGE 3D WINDOW-PLANE RENDER")
print("=" * 94)

room = cv2.imread(
    str(
        ROOM_IMAGE
    ),
    cv2.IMREAD_COLOR,
)

if room is None:
    raise RuntimeError(
        f"Could not load room:\n{ROOM_IMAGE}"
    )

height, width = room.shape[
    :2
]


# ============================================================
# LOAD MASTER BLIND
# ============================================================

master = load_master_blind(
    MASTER_BLIND_RGBA
)

print()
print(
    "Master blind:",
    MASTER_BLIND_RGBA,
)

print(
    "Master size:",
    master[
        "width"
    ],
    "x",
    master[
        "height"
    ],
)


# ============================================================
# LOAD STORED MOGE
# ============================================================

if not GEOMETRY_FILE.exists():
    raise RuntimeError(
        f"Stored MoGe geometry not found:\n{GEOMETRY_FILE}"
    )

geometry = np.load(
    GEOMETRY_FILE
)

required_keys = [
    "points",
    "valid_mask",
    "intrinsics",
]

for key in required_keys:
    if key not in geometry:
        raise RuntimeError(
            f"MoGe geometry is missing required key: {key}"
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

if points.shape[
    :2
] != (
    height,
    width,
):
    raise RuntimeError(
        "Room and MoGe geometry resolution mismatch.\n"
        f"Room: {width}x{height}\n"
        f"MoGe: {points.shape[1]}x{points.shape[0]}"
    )

K = prepare_intrinsics(
    geometry[
        "intrinsics"
    ],
    width,
    height,
)

K_inv = np.linalg.inv(
    K
)

print()
print(
    "Stored MoGe:",
    GEOMETRY_FILE,
)

print(
    "Pixel intrinsics:"
)

print(
    K
)


# ============================================================
# LOAD STORED SAM3 PHYSICAL WINDOWS
# ============================================================

windows = discover_window_masks(
    width,
    height,
)

if not windows:
    raise RuntimeError(
        "No usable physical window masks found."
    )

print()
print(
    "Physical windows:",
    len(
        windows
    ),
)


# ============================================================
# PROTECTION + ROOM LIGHT
# ============================================================

protect_mask, protect_found = build_protection_mask(
    width,
    height,
)

room_low_luminance = compute_room_luminance(
    room
)

print(
    "Foreground protection:",
    protect_found,
)


# ============================================================
# RENDER
# ============================================================

result = room.copy()

metadata_windows = []

for window in windows:
    index = window[
        "index"
    ]

    window_mask = window[
        "mask"
    ]

    print()
    print("-" * 94)
    print(
        f"WINDOW {index}"
    )

    print(
        "Mask source:",
        window[
            "source_mode"
        ],
    )

    mapping = prepare_window_mapping(window_mask, points, valid_geometry, K, K_inv, room)
    outer_quad = mapping["outer_quad"]
    blind_quad = mapping["blind_quad"]
    view_light = mapping["view_light"]

    clip_mask = erode_mask(
        mapping["placement_mask"],
        WINDOW_CLIP_ERODE_PX,
    )

    if not np.any(
        clip_mask
    ):
        clip_mask = mapping["placement_mask"].copy()

    # Project the master asset onto the recovered window plane. A homography
    # is equivalent to inverse ray/plane sampling for this planar surface.
    mapped_bgr, mapped_alpha, mapped_shadow, homography = (
        warp_master_blind_to_quad(
            master=master,
            room_shape=room.shape,
            blind_quad=blind_quad,
            clip_mask=clip_mask,
        )
    )

    # --------------------------------------------------------
    # 7. Natural low-frequency room illumination.
    # --------------------------------------------------------

    if PRESERVE_ROOM_LIGHTING:
        lighting = window_lighting_map(
            room_low_luminance,
            window_mask,
        )

        lighting *= (
            view_light
        )

        mapped_float = (
            mapped_bgr.astype(
                np.float32
            )
            *
            lighting[
                :,
                :,
                None,
            ]
        )

        mapped_bgr = np.clip(
            mapped_float,
            0,
            255,
        ).astype(
            np.uint8
        )

    else:
        mapped_bgr = np.clip(
            mapped_bgr.astype(
                np.float32
            )
            *
            view_light,
            0,
            255,
        ).astype(
            np.uint8
        )

    # --------------------------------------------------------
    # 8. Mild sharpening after the homography.
    # --------------------------------------------------------

    mapped_bgr = sharpen_image(
        mapped_bgr
    )

    # --------------------------------------------------------
    # 9. Keep curtains/plants in front.
    # --------------------------------------------------------

    mapped_alpha[
        protect_mask
    ] = 0.0

    mapped_shadow[
        protect_mask
    ] = 0.0

    # --------------------------------------------------------
    # 10. Composite.
    # --------------------------------------------------------

    result = apply_shadow(
        result,
        mapped_shadow,
    )

    result = composite(
        result,
        mapped_bgr,
        mapped_alpha,
    )

    # --------------------------------------------------------
    # DEBUG
    # --------------------------------------------------------

    window_dir = (
        OUTPUT_DIR
        /
        f"window_{index:02d}"
    )

    window_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    if SAVE_DEBUG:
        cv2.imwrite(
            str(
                window_dir
                /
                "00_authoritative_window_mask.png"
            ),
            window_mask.astype(
                np.uint8
            )
            *
            255,
        )

        quad_debug = draw_window_quad_debug(
            room,
            outer_quad,
            blind_quad,
        )

        cv2.imwrite(
            str(
                window_dir
                /
                "01_window_quad_debug.png"
            ),
            quad_debug,
            [
                cv2.IMWRITE_PNG_COMPRESSION,
                PNG_COMPRESSION,
            ],
        )

        cv2.imwrite(
            str(
                window_dir
                /
                "02_moge_plane_fit_band.png"
            ),
            mapping[
                "fit_mask"
            ].astype(
                np.uint8
            )
            *
            255,
        )

        cv2.imwrite(
            str(
                window_dir
                /
                "03_window_clip_mask.png"
            ),
            clip_mask.astype(
                np.uint8
            )
            *
            255,
        )

        cv2.imwrite(
            str(
                window_dir
                /
                "04_warped_blind.png"
            ),
            mapped_bgr,
            [
                cv2.IMWRITE_PNG_COMPRESSION,
                PNG_COMPRESSION,
            ],
        )

        cv2.imwrite(
            str(
                window_dir
                /
                "05_warped_alpha.png"
            ),
            np.clip(
                mapped_alpha
                *
                255.0,
                0,
                255,
            ).astype(
                np.uint8
            ),
        )

        cv2.imwrite(
            str(
                window_dir
                /
                "06_plane_aligned_shadow.png"
            ),
            np.clip(
                mapped_shadow
                *
                255.0,
                0,
                255,
            ).astype(
                np.uint8
            ),
        )

        isolated = room.copy()

        isolated = apply_shadow(
            isolated,
            mapped_shadow,
        )

        isolated = composite(
            isolated,
            mapped_bgr,
            mapped_alpha,
        )

        cv2.imwrite(
            str(
                window_dir
                /
                "07_window_applied.png"
            ),
            isolated,
            [
                cv2.IMWRITE_PNG_COMPRESSION,
                PNG_COMPRESSION,
            ],
        )

    print("Mapping mode:", mapping["metadata"]["mapping_mode"])
    if mapping["metadata"]["fallback_reason"]:
        print("Depth fallback:", mapping["metadata"]["fallback_reason"])
    metadata_windows.append({
        "window_index": int(index),
        "mask_source": window["source"],
        "mask_source_mode": window["source_mode"],
        **mapping["metadata"],
        "outer_quad_px": outer_quad.astype(float).tolist(),
        "blind_quad_px": blind_quad.astype(float).tolist(),
        "homography": homography.astype(float).tolist(),
    })


# ============================================================
# FINAL OUTPUT
# ============================================================

final_path = (
    OUTPUT_DIR
    /
    "00_final_room_with_blinds.png"
)

cv2.imwrite(
    str(
        final_path
    ),
    result,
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
        "window-blinds-stage2-v4-frame-validated-projection",

    "inputs": {
        "room":
            str(
                ROOM_IMAGE
            ),

        "master_blind_rgba":
            str(
                MASTER_BLIND_RGBA
            ),

        "stored_moge_geometry":
            str(
                GEOMETRY_FILE
            ),

        "stored_sam3_window_dir":
            str(
                WINDOW_DIR
            ),
    },

    "settings": {
        "mount_mode":
            MOUNT_MODE,

        "blind_drop_fraction":
            float(
                BLIND_DROP_FRACTION
            ),

        "room_lighting":
            bool(
                PRESERVE_ROOM_LIGHTING
            ),

        "sharpen":
            bool(
                ENABLE_SHARPEN
            ),

        "plane_shadow":
            bool(
                ADD_PLANE_SHADOW
            ),
    },

    "camera_intrinsics_pixel":
        K.astype(
            float
        ).tolist(),

    "foreground_protection_classes":
        protect_found,

    "windows":
        metadata_windows,

    "outputs": {
        "final":
            str(
                final_path
            ),
    },
}

metadata_path = (
    OUTPUT_DIR
    /
    "render_meta.json"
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
print("=" * 94)
print("WINDOW BLIND ROOM MAPPING COMPLETE")
print("=" * 94)

print()
print(
    "No SAM3 inference was rerun."
)

print(
    "No MoGe inference was rerun."
)

print(
    "Final SAM3 union.png components were used as authoritative windows."
)

print(
    "Raw rejected window instance_*.png masks were ignored when union.png existed."
)

print(
    "Visible frame edges constrain placement; MoGe supplies supported window-plane geometry."
)

print()
print(
    "Final:",
    final_path,
)

print(
    "Metadata:",
    metadata_path,
)
