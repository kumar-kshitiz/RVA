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

CURTAIN_MATERIAL_IMAGE = Path(
    os.getenv("MATERIAL_IMAGE", ROOT / "data" / "materials" / "curtain_material.jpg")
)

WINDOW_DIR = (
    ROOT
    / "output"
    / "01_sam3"
    / "window"
)

OUTPUT_DIR = (
    ROOT
    / "output"
    / "04h_window_curtains_natural"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# SETTINGS
# ============================================================

# Nearby window panes are combined into one window set.
# This prevents one separate curtain from being generated per pane.
GROUP_MAX_HORIZONTAL_GAP_RATIO = 0.055
GROUP_MIN_VERTICAL_OVERLAP = 0.50

# Curtain coverage inside one complete window set.
# Example:
# 0.30 left + 0.30 right = 60% covered, 40% center visible.
SIDE_COVERAGE_RATIO = 0.30

# Number of broad folds per side curtain.
FOLDS_PER_PANEL = 5

# IMPORTANT:
# Keep texture deformation very small.
# Most 3D appearance comes from shading, not from distorting the design.
TEXTURE_WARP_RATIO = 0.008

# Fold lighting.
FOLD_SHADOW_STRENGTH = 0.17
FOLD_HIGHLIGHT_STRENGTH = 0.07

# Small waviness of the free inner curtain edge.
INNER_EDGE_WAVE_RATIO = 0.018

# Small scallop at the bottom.
BOTTOM_WAVE_RATIO = 0.018

# Feathering only at synthetic curtain boundaries.
CURTAIN_EDGE_FEATHER_PX = 2.0

# Render curtain panels larger before perspective mapping.
RENDER_SCALE = 2.0

# Save losslessly.
PNG_COMPRESSION = 1


# ============================================================
# MASK HELPERS
# ============================================================

def load_mask(path, width, height):
    mask = cv2.imread(
        str(path),
        cv2.IMREAD_GRAYSCALE,
    )

    if mask is None:
        return None

    if mask.shape != (height, width):
        mask = cv2.resize(
            mask,
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )

    return mask > 127


def clean_mask(mask):
    return (
        cv2.morphologyEx(
            (
                mask.astype(np.uint8)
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


def mask_bbox(mask):
    ys, xs = np.where(mask)

    if len(xs) == 0:
        return None

    return (
        int(xs.min()),
        int(ys.min()),
        int(xs.max()) + 1,
        int(ys.max()) + 1,
    )


def vertical_overlap_ratio(a, b):
    _, ay0, _, ay1 = a
    _, by0, _, by1 = b

    overlap = max(
        0,
        min(ay1, by1) - max(ay0, by0),
    )

    ah = max(ay1 - ay0, 1)
    bh = max(by1 - by0, 1)

    return overlap / min(ah, bh)


def horizontal_gap(a, b):
    ax0, _, ax1, _ = a
    bx0, _, bx1, _ = b

    if ax1 < bx0:
        return bx0 - ax1

    if bx1 < ax0:
        return ax0 - bx1

    return 0


def group_window_masks(
    masks,
    image_width,
):
    """
    Merge nearby SAM window instances into logical window sets.

    Example:
    - 3 adjacent tall panes on left wall -> one set
    - 2 center panes -> one set

    This is much better for curtains than treating each pane separately.
    """

    items = []

    for mask in masks:
        box = mask_bbox(mask)

        if box is not None:
            items.append(
                {
                    "mask": mask,
                    "box": box,
                }
            )

    n = len(items)

    if n == 0:
        return []

    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri = find(i)
        rj = find(j)

        if ri != rj:
            parent[rj] = ri

    max_gap = (
        image_width
        * GROUP_MAX_HORIZONTAL_GAP_RATIO
    )

    for i in range(n):
        for j in range(i + 1, n):
            a = items[i]["box"]
            b = items[j]["box"]

            gap = horizontal_gap(
                a,
                b,
            )

            overlap = vertical_overlap_ratio(
                a,
                b,
            )

            if (
                gap <= max_gap
                and overlap >= GROUP_MIN_VERTICAL_OVERLAP
            ):
                union(i, j)

    groups = {}

    for i, item in enumerate(items):
        root = find(i)

        groups.setdefault(
            root,
            [],
        ).append(
            item["mask"]
        )

    merged = []

    for group_masks in groups.values():
        union_mask = np.zeros_like(
            group_masks[0],
            dtype=bool,
        )

        for mask in group_masks:
            union_mask |= mask

        merged.append(
            union_mask
        )

    return merged


# ============================================================
# GEOMETRY HELPERS
# ============================================================

def order_points(pts):
    pts = np.asarray(
        pts,
        dtype=np.float32,
    )

    s = pts.sum(axis=1)
    d = np.diff(
        pts,
        axis=1,
    ).reshape(-1)

    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(d)]
    bl = pts[np.argmax(d)]

    return np.array(
        [
            tl,
            tr,
            br,
            bl,
        ],
        dtype=np.float32,
    )


def group_quad(mask):
    """
    Estimate one quadrilateral around the entire window set.
    Uses all mask pixels, not just the largest pane.
    """

    ys, xs = np.where(mask)

    if len(xs) < 4:
        return None

    points = np.stack(
        [
            xs,
            ys,
        ],
        axis=1,
    ).astype(np.float32)

    rect = cv2.minAreaRect(
        points
    )

    quad = cv2.boxPoints(
        rect
    ).astype(np.float32)

    return order_points(
        quad
    )


def quad_size(quad):
    tl, tr, br, bl = quad

    w = max(
        np.linalg.norm(tr - tl),
        np.linalg.norm(br - bl),
    )

    h = max(
        np.linalg.norm(bl - tl),
        np.linalg.norm(br - tr),
    )

    return (
        max(32, int(round(w))),
        max(32, int(round(h))),
    )


# ============================================================
# IMAGE HELPERS
# ============================================================

def cover_resize(
    image,
    target_w,
    target_h,
):
    """
    Resize the fabric once to cover the panel.

    No texture repetition.
    No np.mod().
    No repeated pattern tiling.
    """

    h, w = image.shape[:2]

    scale = max(
        target_w / max(w, 1),
        target_h / max(h, 1),
    )

    new_w = max(
        1,
        int(round(w * scale)),
    )
    new_h = max(
        1,
        int(round(h * scale)),
    )

    resized = cv2.resize(
        image,
        (
            new_w,
            new_h,
        ),
        interpolation=cv2.INTER_LANCZOS4,
    )

    x0 = max(
        0,
        (new_w - target_w) // 2,
    )
    y0 = max(
        0,
        (new_h - target_h) // 2,
    )

    return resized[
        y0:y0 + target_h,
        x0:x0 + target_w,
    ].copy()


def soft_alpha(
    binary_mask,
    feather_px,
):
    mask_u8 = (
        binary_mask.astype(np.uint8)
        * 255
    )

    distance = cv2.distanceTransform(
        mask_u8,
        cv2.DIST_L2,
        5,
    )

    alpha = np.clip(
        distance / max(feather_px, 1e-5),
        0.0,
        1.0,
    )

    alpha[
        ~binary_mask
    ] = 0.0

    return alpha.astype(
        np.float32
    )


# ============================================================
# CURTAIN GENERATION
# ============================================================

def make_panel(
    material,
    width,
    height,
    side,
):
    """
    Create a curtain from the original cloth image.

    Key idea:
    Keep the cloth design almost unchanged.
    The curtain depth comes mainly from light/shadow bands.
    """

    fabric = cover_resize(
        material,
        width,
        height,
    )

    yy, xx = np.meshgrid(
        np.arange(
            height,
            dtype=np.float32,
        ),
        np.arange(
            width,
            dtype=np.float32,
        ),
        indexing="ij",
    )

    xn = xx / max(
        width - 1,
        1,
    )

    yn = yy / max(
        height - 1,
        1,
    )

    phase = (
        2.0
        * np.pi
        * FOLDS_PER_PANEL
        * xn
    )

    # --------------------------------------------------------
    # VERY SMALL texture displacement.
    # --------------------------------------------------------
    # Previous versions warped the cloth too much, which turned
    # the material into vertical noise. Here it is intentionally
    # tiny so the actual fabric design remains recognizable.
    # --------------------------------------------------------

    displacement = (
        TEXTURE_WARP_RATIO
        * width
        * np.sin(phase)
        * (
            0.35
            + 0.65 * yn
        )
    )

    map_x = (
        xx + displacement
    ).astype(np.float32)

    map_y = yy.astype(
        np.float32
    )

    fabric = cv2.remap(
        fabric,
        map_x,
        map_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT101,
    )

    # --------------------------------------------------------
    # FOLD LIGHTING
    # --------------------------------------------------------

    shadow = (
        FOLD_SHADOW_STRENGTH
        * (
            0.5
            + 0.5 * np.cos(phase)
        )
    )

    highlight = (
        FOLD_HIGHLIGHT_STRENGTH
        * (
            0.5
            + 0.5
            * np.cos(
                phase + np.pi
            )
        )
    )

    lighting = (
        1.0
        - shadow
        + highlight
    )

    # Folds become slightly stronger lower down.
    lighting = (
        1.0
        + (
            lighting - 1.0
        )
        * (
            0.65
            + 0.35 * yn
        )
    )

    # Mild top gathering shadow.
    top_shadow = (
        1.0
        - 0.06
        * np.exp(
            -yn / 0.055
        )
    )

    lighting *= top_shadow

    panel = (
        fabric.astype(np.float32)
        * lighting[
            :,
            :,
            None,
        ]
    )

    panel = np.clip(
        panel,
        0,
        255,
    ).astype(np.uint8)

    # --------------------------------------------------------
    # NATURAL PANEL SILHOUETTE
    # --------------------------------------------------------

    binary = np.ones(
        (
            height,
            width,
        ),
        dtype=bool,
    )

    inner_wave = (
        INNER_EDGE_WAVE_RATIO
        * width
        * np.sin(
            2.0
            * np.pi
            * 1.35
            * yn
            + 0.4
        )
    )

    # Bottom is very subtly uneven.
    bottom_wave = (
        BOTTOM_WAVE_RATIO
        * height
        * (
            0.5
            + 0.5
            * np.cos(
                phase
            )
        )
    )

    bottom_limit = (
        height - 1
        - bottom_wave
    )

    binary &= (
        yy <= bottom_limit
    )

    if side == "left":
        inner_limit = (
            width - 1
            - np.maximum(
                0.0,
                inner_wave,
            )
        )

        binary &= (
            xx <= inner_limit
        )

    else:
        inner_limit = np.maximum(
            0.0,
            -inner_wave,
        )

        binary &= (
            xx >= inner_limit
        )

    alpha = soft_alpha(
        binary,
        CURTAIN_EDGE_FEATHER_PX,
    )

    return panel, alpha


def make_curtain_canvas(
    material,
    width,
    height,
):
    """
    Build only TWO panels for the complete window set:
    one left curtain and one right curtain.
    """

    canvas = np.zeros(
        (
            height,
            width,
            3,
        ),
        dtype=np.uint8,
    )

    alpha = np.zeros(
        (
            height,
            width,
        ),
        dtype=np.float32,
    )

    panel_w = max(
        16,
        int(
            round(
                width
                * SIDE_COVERAGE_RATIO
            )
        ),
    )

    left_rgb, left_a = make_panel(
        material,
        panel_w,
        height,
        "left",
    )

    right_rgb, right_a = make_panel(
        material,
        panel_w,
        height,
        "right",
    )

    canvas[
        :,
        :panel_w,
    ] = left_rgb

    alpha[
        :,
        :panel_w,
    ] = left_a

    canvas[
        :,
        width - panel_w:width,
    ] = right_rgb

    alpha[
        :,
        width - panel_w:width,
    ] = np.maximum(
        alpha[
            :,
            width - panel_w:width,
        ],
        right_a,
    )

    return canvas, alpha


# ============================================================
# PERSPECTIVE MAPPING
# ============================================================

def warp_to_window(
    curtain,
    alpha,
    quad,
    out_w,
    out_h,
):
    h, w = curtain.shape[:2]

    src = np.array(
        [
            [0, 0],
            [w - 1, 0],
            [w - 1, h - 1],
            [0, h - 1],
        ],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(
        src,
        quad.astype(np.float32),
    )

    warped_rgb = cv2.warpPerspective(
        curtain,
        matrix,
        (
            out_w,
            out_h,
        ),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )

    warped_alpha = cv2.warpPerspective(
        alpha,
        matrix,
        (
            out_w,
            out_h,
        ),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    return (
        warped_rgb,
        np.clip(
            warped_alpha,
            0.0,
            1.0,
        ).astype(np.float32),
    )


# ============================================================
# LOAD
# ============================================================

print()
print("=" * 72)
print("NATURAL WINDOW CURTAIN MAPPING")
print("=" * 72)

room = cv2.imread(
    str(ROOM_IMAGE)
)

if room is None:
    raise RuntimeError(
        f"Could not load room: {ROOM_IMAGE}"
    )

height, width = room.shape[:2]

material = cv2.imread(
    str(CURTAIN_MATERIAL_IMAGE)
)

if material is None:
    raise RuntimeError(
        f"Could not load curtain material: {CURTAIN_MATERIAL_IMAGE}"
    )


# ============================================================
# LOAD WINDOW MASKS
# ============================================================

window_paths = sorted(
    WINDOW_DIR.glob(
        "instance_*.png"
    )
)

if not window_paths:
    raise RuntimeError(
        f"No window masks found in: {WINDOW_DIR}"
    )

masks = []

for path in window_paths:
    mask = load_mask(
        path,
        width,
        height,
    )

    if mask is None:
        continue

    mask = clean_mask(
        mask
    )

    if np.any(mask):
        masks.append(
            mask
        )


# ============================================================
# GROUP WINDOW PANES
# ============================================================

groups = group_window_masks(
    masks,
    width,
)

print()
print(
    "Raw SAM window instances:",
    len(masks),
)

print(
    "Logical window groups:",
    len(groups),
)


# ============================================================
# APPLY CURTAINS
# ============================================================

result = room.copy()

for index, window_group in enumerate(
    groups
):
    print()
    print(
        "Window group:",
        index,
    )

    quad = group_quad(
        window_group
    )

    if quad is None:
        continue

    base_w, base_h = quad_size(
        quad
    )

    render_w = max(
        64,
        int(round(
            base_w * RENDER_SCALE
        )),
    )

    render_h = max(
        64,
        int(round(
            base_h * RENDER_SCALE
        )),
    )

    curtain_canvas, curtain_alpha = make_curtain_canvas(
        material,
        render_w,
        render_h,
    )

    warped_rgb, warped_alpha = warp_to_window(
        curtain_canvas,
        curtain_alpha,
        quad,
        width,
        height,
    )

    # Critical:
    # curtains are allowed ONLY where SAM says window exists.
    warped_alpha *= (
        window_group.astype(
            np.float32
        )
    )

    alpha3 = warped_alpha[
        :,
        :,
        None,
    ]

    result = (
        result.astype(np.float32)
        * (
            1.0 - alpha3
        )
        +
        warped_rgb.astype(np.float32)
        * alpha3
    )

    result = np.clip(
        result,
        0,
        255,
    ).astype(np.uint8)

    # Debug output.
    cv2.imwrite(
        str(
            OUTPUT_DIR
            / f"group_{index}_window_mask.png"
        ),
        (
            window_group.astype(
                np.uint8
            )
            * 255
        ),
    )

    cv2.imwrite(
        str(
            OUTPUT_DIR
            / f"group_{index}_curtain_alpha.png"
        ),
        np.clip(
            warped_alpha * 255.0,
            0,
            255,
        ).astype(np.uint8),
    )


# ============================================================
# SAVE FINAL LOSSLESS IMAGE
# ============================================================

output_path = (
    OUTPUT_DIR
    / "window_curtains.png"
)

cv2.imwrite(
    str(output_path),
    result,
    [
        cv2.IMWRITE_PNG_COMPRESSION,
        PNG_COMPRESSION,
    ],
)

print()
print("=" * 72)
print("DONE")
print("=" * 72)
print()
print(output_path)
