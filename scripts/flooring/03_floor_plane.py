import os
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from config import ROOM_IMAGE as DEFAULT_ROOM_IMAGE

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
# PATHS
# ============================================================

SAM_OUTPUT = (
    ROOT
    / "output"
    / "01_sam3"
)

SAM_FLOOR_MASK = (
    SAM_OUTPUT
    / "floor"
    / "union.png"
)

GEOMETRY_FILE = (
    ROOT
    / "output"
    / "02_moge"
    / "geometry.npz"
)

OUTPUT_DIR = (
    ROOT
    / "output"
    / "03_floor_plane"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# SETTINGS
# ============================================================

# RANSAC fitting threshold in meters.
# 0.05 = points within 5 cm of the plane.
RANSAC_THRESHOLD = 0.05

# Number of random RANSAC hypotheses.
RANSAC_ITERATIONS = 1000

# Maximum candidate points used during RANSAC.
# We do NOT need millions of points to fit a plane.
RANSAC_SAMPLE_SIZE = 30000

# Number of plane hypotheses evaluated together. Batching keeps the exact
# RANSAC search size while replacing 1,000 small matrix-vector operations with
# a few efficient matrix-matrix operations. 128 keeps peak temporary memory
# modest even at the maximum sample size.
RANSAC_BATCH_SIZE = 128

# Maximum points used for final SVD plane refinement.
REFINE_SAMPLE_SIZE = 200000

# Normal difference allowed from fitted plane.
NORMAL_ANGLE_THRESHOLD_DEGREES = 30.0

# Protect boundaries around occluding objects.
OCCLUDER_DILATION_PIXELS = 3

# Tiny segmentation islands smaller than this are discarded.
MIN_COMPONENT_AREA_RATIO = 0.0001

RANDOM_SEED = 42


# ============================================================
# OPTIONAL OCCLUDERS
# ============================================================

# These are removed from the floor if SAM3 detected them.
#
# Missing masks are simply ignored.

OCCLUDER_CLASSES = [
    "rug",
    "carpet",
    "sofa",
    "chair",
    "table",
    "bed",
    "cabinet",
    "plant",
]


# ============================================================
# HELPERS
# ============================================================

def normalize(vector):
    vector = np.asarray(
        vector,
        dtype=np.float64,
    )

    length = np.linalg.norm(vector)

    if length < 1e-12:
        raise ValueError(
            "Cannot normalize zero-length vector."
        )

    return vector / length


def fit_plane_from_three_points(
    p1,
    p2,
    p3,
):
    """
    Plane:
        n dot X + d = 0

    Returns:
        normal, d

    or:
        None
    """

    v1 = p2 - p1
    v2 = p3 - p1

    normal = np.cross(
        v1,
        v2,
    )

    length = np.linalg.norm(
        normal
    )

    if length < 1e-8:
        return None

    normal = normal / length

    d = -np.dot(
        normal,
        p1,
    )

    return normal, d


def point_plane_distance(
    points,
    normal,
    d,
):
    return np.abs(
        points @ normal + d
    )


def fit_plane_ransac(
    points,
    rng,
    iterations,
    threshold,
    batch_size,
):
    """
    Fit a plane with batched RANSAC evaluation.

    The hypotheses are sampled in the same order as the scalar loop, but their
    distances are evaluated in batches so NumPy can use efficient matrix
    multiplication instead of launching one operation per hypothesis.
    """

    num_points = len(points)

    # Keep per-hypothesis sampling identical to the original implementation.
    sample_ids = np.empty(
        (iterations, 3),
        dtype=np.intp,
    )

    for iteration in range(iterations):
        sample_ids[iteration] = rng.choice(
            num_points,
            size=3,
            replace=False,
        )

    p1 = points[sample_ids[:, 0]]
    p2 = points[sample_ids[:, 1]]
    p3 = points[sample_ids[:, 2]]

    hypothesis_normals = np.cross(
        p2 - p1,
        p3 - p1,
    )

    normal_lengths = np.linalg.norm(
        hypothesis_normals,
        axis=1,
    )

    valid_hypotheses = normal_lengths >= 1e-8

    if not np.any(valid_hypotheses):
        return None

    hypothesis_normals = hypothesis_normals[valid_hypotheses]
    hypothesis_normals /= normal_lengths[valid_hypotheses, None]
    hypothesis_d = -np.einsum(
        "ij,ij->i",
        hypothesis_normals,
        p1[valid_hypotheses],
        optimize=True,
    )

    best_normal = None
    best_d = None
    best_inlier_count = 0
    best_error = np.inf

    for start in range(
        0,
        len(hypothesis_normals),
        batch_size,
    ):
        stop = min(
            start + batch_size,
            len(hypothesis_normals),
        )

        batch_normals = hypothesis_normals[start:stop]
        batch_d = hypothesis_d[start:stop]

        distances = np.abs(
            points @ batch_normals.T
            + batch_d[None, :]
        )
        inliers = distances < threshold
        inlier_counts = np.count_nonzero(
            inliers,
            axis=0,
        )

        batch_best_count = int(inlier_counts.max())

        if batch_best_count < best_inlier_count:
            continue

        candidate_ids = np.flatnonzero(
            inlier_counts == batch_best_count
        )

        if batch_best_count == 0:
            continue

        candidate_distances = distances[:, candidate_ids]
        candidate_inliers = inliers[:, candidate_ids]
        candidate_errors = np.sum(
            candidate_distances,
            axis=0,
            where=candidate_inliers,
        ) / batch_best_count

        local_id = int(np.argmin(candidate_errors))
        candidate_error = float(candidate_errors[local_id])

        if (
            batch_best_count > best_inlier_count
            or candidate_error < best_error
        ):
            hypothesis_id = start + int(candidate_ids[local_id])
            best_normal = hypothesis_normals[hypothesis_id].copy()
            best_d = float(hypothesis_d[hypothesis_id])
            best_inlier_count = batch_best_count
            best_error = candidate_error

    if best_normal is None:
        return None

    return (
        best_normal,
        best_d,
        best_inlier_count,
        best_error,
    )


def refine_plane_svd(points):
    """
    Least-squares plane fitting.
    """

    centroid = np.mean(
        points,
        axis=0,
    )

    centered = (
        points - centroid
    )

    covariance = (
        centered.T
        @ centered
    )

    eigenvalues, eigenvectors = (
        np.linalg.eigh(
            covariance
        )
    )

    normal = eigenvectors[
        :,
        np.argmin(
            eigenvalues
        )
    ]

    normal = normalize(
        normal
    )

    # MoGe camera coordinates:
    #
    # x -> right
    # y -> down
    # z -> forward
    #
    # For a normal room photograph, we prefer the floor
    # normal to point upward, therefore negative Y.

    if normal[1] > 0:
        normal = -normal

    d = -np.dot(
        normal,
        centroid,
    )

    # Project centroid exactly onto the plane.
    origin = (
        centroid
        - (
            np.dot(
                normal,
                centroid,
            )
            + d
        )
        * normal
    )

    return normal, d, origin


def load_binary_mask(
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


def remove_small_components(
    mask,
    min_area,
):
    input_mask = (
        mask.astype(
            np.uint8
        )
    )

    count, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            input_mask,
            connectivity=8,
        )
    )

    keep_component = (
        stats[:, cv2.CC_STAT_AREA]
        >= min_area
    )
    keep_component[0] = False

    return keep_component[labels]


# ============================================================
# START
# ============================================================

print()
print("=" * 72)
print("PHASE 3 - SAM3 + MOGE FLOOR PLANE")
print("=" * 72)

phase_start_time = time.perf_counter()


# ============================================================
# LOAD ROOM IMAGE
# ============================================================

if not ROOM_IMAGE.exists():
    raise FileNotFoundError(
        f"Room image missing:\n{ROOM_IMAGE}"
    )

image = cv2.imread(
    str(ROOM_IMAGE),
    cv2.IMREAD_COLOR,
)

if image is None:
    raise RuntimeError(
        "Could not load room image."
    )

height, width = image.shape[:2]

print()
print(
    "Room:",
    width,
    "x",
    height,
)


# ============================================================
# LOAD SAM FLOOR MASK
# ============================================================

if not SAM_FLOOR_MASK.exists():
    raise FileNotFoundError(
        "\nSAM3 floor mask not found:\n"
        f"{SAM_FLOOR_MASK}\n\n"
        "Check your Phase 1 output path."
    )

floor_mask = load_binary_mask(
    SAM_FLOOR_MASK,
    width,
    height,
)

floor_pixels = int(
    floor_mask.sum()
)

print()
print(
    "SAM3 floor pixels:",
    floor_pixels,
)

print(
    "SAM3 floor coverage:",
    f"{floor_pixels / (width * height) * 100:.2f}%",
)


if floor_pixels < 1000:
    raise RuntimeError(
        "SAM3 floor mask is too small."
    )


# ============================================================
# LOAD MOGE GEOMETRY
# ============================================================

if not GEOMETRY_FILE.exists():
    raise FileNotFoundError(
        f"Geometry missing:\n{GEOMETRY_FILE}"
    )

geometry = np.load(
    GEOMETRY_FILE
)

points = geometry[
    "points"
].astype(
    np.float32,
    copy=False,
)

depth = geometry[
    "depth"
].astype(
    np.float32,
    copy=False,
)

valid_mask = geometry[
    "valid_mask"
].astype(
    bool,
    copy=False,
)


normals = None

if "normals" in geometry.files:
    normals = geometry[
        "normals"
    ].astype(
        np.float32,
        copy=False,
    )


if points.shape != (
    height,
    width,
    3,
):
    raise RuntimeError(
        "MoGe point resolution "
        "does not match room image."
    )


print()
print(
    "Geometry:",
    points.shape,
)

print(
    "Normals available:",
    normals is not None,
)


# ============================================================
# VALID GEOMETRY
# ============================================================

finite_points = np.isfinite(
    points[..., 0]
)
finite_points &= np.isfinite(
    points[..., 1]
)
finite_points &= np.isfinite(
    points[..., 2]
)

finite_depth = (
    np.isfinite(
        depth
    )
)

valid_geometry = valid_mask.copy()
valid_geometry &= finite_points
valid_geometry &= finite_depth
valid_geometry &= depth > 0


# ============================================================
# CREATE TRUSTED FLOOR INTERIOR
# ============================================================

# Slightly erode the SAM mask before fitting the plane.
# This removes uncertain boundary pixels around furniture,
# walls, baseboards, etc.

fit_kernel = np.ones(
    (7, 7),
    np.uint8,
)

floor_eroded = cv2.erode(
    floor_mask.astype(
        np.uint8
    ),
    fit_kernel,
    iterations=1,
) > 0


candidate_mask = (
    floor_eroded
    & valid_geometry
)


candidate_points = points[
    candidate_mask
]


print()
print(
    "Trusted floor geometry points:",
    len(candidate_points),
)


if len(candidate_points) < 500:
    raise RuntimeError(
        "Too few floor points for plane fitting."
    )


# ============================================================
# REMOVE EXTREME DEPTH OUTLIERS
# ============================================================

candidate_depth = (
    candidate_points[
        :,
        2,
    ]
)

depth_low = np.percentile(
    candidate_depth,
    1,
)

depth_high = np.percentile(
    candidate_depth,
    99,
)


depth_keep = (
    (candidate_depth >= depth_low)
    & (candidate_depth <= depth_high)
)

candidate_points = (
    candidate_points[
        depth_keep
    ]
)


print(
    "After depth outlier removal:",
    len(candidate_points),
)


# ============================================================
# SUBSAMPLE FOR RANSAC
# ============================================================

rng = np.random.default_rng(
    RANDOM_SEED
)


if len(candidate_points) > RANSAC_SAMPLE_SIZE:

    indexes = rng.choice(
        len(candidate_points),
        size=RANSAC_SAMPLE_SIZE,
        replace=False,
        shuffle=False,
    )

    ransac_points = (
        candidate_points[
            indexes
        ]
    )

else:

    ransac_points = (
        candidate_points
    )


print()
print(
    "RANSAC sample:",
    len(ransac_points),
)


# ============================================================
# RANSAC
# ============================================================

print()
print(
    "Running 3D RANSAC..."
)

ransac_result = fit_plane_ransac(
    ransac_points,
    rng,
    RANSAC_ITERATIONS,
    RANSAC_THRESHOLD,
    RANSAC_BATCH_SIZE,
)


if ransac_result is None:
    raise RuntimeError(
        "RANSAC could not find a plane."
    )


(
    best_normal,
    best_d,
    best_inlier_count,
    best_error,
) = ransac_result


ransac_ratio = (
    best_inlier_count
    / len(ransac_points)
)


print()
print(
    "Initial RANSAC inliers:",
    best_inlier_count,
    "/",
    len(ransac_points),
)

print(
    "Initial inlier ratio:",
    f"{ransac_ratio * 100:.2f}%",
)

print(
    "Initial mean error:",
    f"{best_error * 100:.2f} cm",
)


# ============================================================
# GET INITIAL INLIERS
# ============================================================

all_candidate_distance = (
    point_plane_distance(
        candidate_points,
        best_normal,
        best_d,
    )
)


initial_inliers = (
    all_candidate_distance
    < RANSAC_THRESHOLD
)


refine_points = (
    candidate_points[
        initial_inliers
    ]
)


if len(refine_points) < 500:
    raise RuntimeError(
        "Plane has too few inliers."
    )


# ============================================================
# SUBSAMPLE FOR FINAL REFINEMENT
# ============================================================

if len(refine_points) > REFINE_SAMPLE_SIZE:

    ids = rng.choice(
        len(refine_points),
        size=REFINE_SAMPLE_SIZE,
        replace=False,
        shuffle=False,
    )

    refine_points = (
        refine_points[
            ids
        ]
    )


# ============================================================
# FINAL SVD PLANE
# ============================================================

normal, d, origin = (
    refine_plane_svd(
        refine_points
    )
)


print()
print("=" * 72)
print("FINAL FLOOR PLANE")
print("=" * 72)

print(
    "Normal:",
    normal,
)

print(
    "d:",
    d,
)

print(
    "Origin:",
    origin,
)


# ============================================================
# DISTANCE OF EVERY IMAGE PIXEL TO FLOOR PLANE
# ============================================================

# H x W distance map.

plane_distance = np.abs(
    np.einsum(
        "ijk,k->ij",
        points,
        normal,
        optimize=True,
    )
    + d
)


geometry_inlier = (
    plane_distance
    < RANSAC_THRESHOLD
)


# ============================================================
# NORMAL CONSISTENCY
# ============================================================

if normals is not None:

    # Normalize MoGe normals.

    normal_lengths = np.einsum(
        "ijk,ijk->ij",
        normals,
        normals,
        optimize=True,
    )
    np.sqrt(
        normal_lengths,
        out=normal_lengths,
    )

    normal_dot = np.abs(
        np.einsum(
            "ijk,k->ij",
            normals,
            normal,
            optimize=True,
        )
    )


    normal_threshold = np.cos(
        np.deg2rad(
            NORMAL_ANGLE_THRESHOLD_DEGREES
        )
    )


    normal_inlier = (
        normal_dot
        >= normal_threshold
        * np.maximum(
            normal_lengths,
            1e-8,
        )
    )

else:

    normal_dot = None

    normal_inlier = np.ones(
        (
            height,
            width,
        ),
        dtype=bool,
    )


# ============================================================
# INITIAL GEOMETRY-VALIDATED FLOOR
# ============================================================

clean_floor = (
    floor_mask
    & valid_geometry
    & geometry_inlier
    & normal_inlier
)


# ============================================================
# REMOVE OCCLUDERS
# ============================================================

print()
print("Removing SAM3 occluders...")


occlusion_mask = np.zeros(
    (
        height,
        width,
    ),
    dtype=bool,
)


for class_name in OCCLUDER_CLASSES:

    path = (
        SAM_OUTPUT
        / class_name
        / "union.png"
    )

    mask = load_binary_mask(
        path,
        width,
        height,
    )

    if mask is None:
        print(
            f"  {class_name:12s}: not found"
        )
        continue


    pixels = int(
        mask.sum()
    )

    print(
        f"  {class_name:12s}: {pixels} pixels"
    )

    occlusion_mask |= mask


# Slight dilation protects object boundaries.

if OCCLUDER_DILATION_PIXELS > 0:

    size = (
        OCCLUDER_DILATION_PIXELS
        * 2
        + 1
    )

    occlusion_mask = (
        cv2.dilate(
            occlusion_mask.astype(
                np.uint8
            ),
            np.ones(
                (
                    size,
                    size,
                ),
                np.uint8,
            ),
            iterations=1,
        )
        > 0
    )


clean_floor &= (
    ~occlusion_mask
)


# ============================================================
# VERY SMALL MORPHOLOGICAL CLEANING
# ============================================================

# IMPORTANT:
#
# Do NOT use a giant closing kernel here.
# Large kernels can incorrectly fill furniture/rug regions.

clean_uint8 = (
    clean_floor.astype(
        np.uint8
    )
)


clean_uint8 = cv2.morphologyEx(
    clean_uint8,
    cv2.MORPH_OPEN,
    np.ones(
        (3, 3),
        np.uint8,
    ),
)


clean_uint8 = cv2.morphologyEx(
    clean_uint8,
    cv2.MORPH_CLOSE,
    np.ones(
        (3, 3),
        np.uint8,
    ),
)


clean_floor = (
    clean_uint8
    > 0
)


# ============================================================
# REMOVE TINY ISLANDS
# ============================================================

min_component_area = int(
    width
    * height
    * MIN_COMPONENT_AREA_RATIO
)


clean_floor = (
    remove_small_components(
        clean_floor,
        min_component_area,
    )
)


# ============================================================
# CALCULATE FINAL FIT STATISTICS
# ============================================================

final_points = points[
    clean_floor
]


if len(final_points) == 0:
    raise RuntimeError(
        "Final floor mask is empty."
    )


final_distances = (
    point_plane_distance(
        final_points,
        normal,
        d,
    )
)


print()
print("=" * 72)
print("FINAL FLOOR STATISTICS")
print("=" * 72)

print(
    "Final floor pixels:",
    len(final_points),
)

print(
    "Final floor coverage:",
    f"{len(final_points) / (width * height) * 100:.2f}%",
)

print(
    "Plane error median:",
    f"{np.median(final_distances) * 100:.2f} cm",
)

print(
    "Plane error 95%:",
    f"{np.percentile(final_distances, 95) * 100:.2f} cm",
)


# ============================================================
# BUILD FLOOR UV BASIS
# ============================================================

# camera X axis:
# left/right direction

camera_x = np.array(
    [
        1.0,
        0.0,
        0.0,
    ],
    dtype=np.float64,
)


# Project camera X onto floor plane.

u_axis = (
    camera_x
    - np.dot(
        camera_x,
        normal,
    )
    * normal
)


# Extremely unusual fallback.

if np.linalg.norm(
    u_axis
) < 1e-5:

    camera_z = np.array(
        [
            0.0,
            0.0,
            1.0,
        ],
        dtype=np.float64,
    )

    u_axis = (
        camera_z
        - np.dot(
            camera_z,
            normal,
        )
        * normal
    )


u_axis = normalize(
    u_axis
)


v_axis = normalize(
    np.cross(
        normal,
        u_axis,
    )
)


# Prefer V to point generally deeper into the room.

camera_forward = np.array(
    [
        0.0,
        0.0,
        1.0,
    ],
    dtype=np.float64,
)


if np.dot(
    v_axis,
    camera_forward,
) < 0:

    v_axis = -v_axis


print()
print("=" * 72)
print("FLOOR UV BASIS")
print("=" * 72)

print(
    "U axis:",
    u_axis,
)

print(
    "V axis:",
    v_axis,
)

print(
    "Normal:",
    normal,
)


# ============================================================
# VISIBLE FLOOR EXTENTS IN METERS
# ============================================================

u_values = (
    final_points
    @ u_axis
    - np.dot(
        origin,
        u_axis,
    )
)

v_values = (
    final_points
    @ v_axis
    - np.dot(
        origin,
        v_axis,
    )
)


# Use percentiles instead of min/max
# to avoid one bad pixel changing dimensions.

u_min = float(
    np.percentile(
        u_values,
        1,
    )
)

u_max = float(
    np.percentile(
        u_values,
        99,
    )
)

v_min = float(
    np.percentile(
        v_values,
        1,
    )
)

v_max = float(
    np.percentile(
        v_values,
        99,
    )
)


visible_width = (
    u_max
    - u_min
)

visible_depth = (
    v_max
    - v_min
)


print()
print(
    "Visible floor U extent:",
    f"{u_min:.3f}",
    "to",
    f"{u_max:.3f}",
    "m",
)

print(
    "Visible floor V extent:",
    f"{v_min:.3f}",
    "to",
    f"{v_max:.3f}",
    "m",
)

print(
    "Visible width:",
    f"{visible_width:.3f} m",
)

print(
    "Visible depth:",
    f"{visible_depth:.3f} m",
)


# ============================================================
# SAVE CLEAN FLOOR MASK
# ============================================================

clean_mask_path = (
    OUTPUT_DIR
    / "clean_floor_mask.png"
)


cv2.imwrite(
    str(clean_mask_path),
    (
        clean_floor.astype(
            np.uint8
        )
        * 255
    ),
)


# ============================================================
# SAVE PLANE INLIER MASK
# ============================================================

plane_inlier_path = (
    OUTPUT_DIR
    / "plane_inliers.png"
)


cv2.imwrite(
    str(plane_inlier_path),
    (
        geometry_inlier.astype(
            np.uint8
        )
        * 255
    ),
)


# ============================================================
# DEBUG PREVIEW
# ============================================================

preview = image.copy()


# Pixels SAM thought were floor but geometry rejected:
# red.

rejected = (
    floor_mask
    & ~clean_floor
)


red = np.array(
    [
        0,
        0,
        255,
    ],
    dtype=np.float32,
)


green = np.array(
    [
        0,
        220,
        0,
    ],
    dtype=np.float32,
)


preview_float = (
    preview.astype(
        np.float32
    )
)


preview_float[
    rejected
] = (
    preview_float[
        rejected
    ] * 0.60
    +
    red * 0.40
)


# Final accepted floor:
# green.

preview_float[
    clean_floor
] = (
    preview_float[
        clean_floor
    ] * 0.45
    +
    green * 0.55
)


preview = np.clip(
    preview_float,
    0,
    255,
).astype(
    np.uint8
)


preview_path = (
    OUTPUT_DIR
    / "floor_plane_preview.jpg"
)


cv2.imwrite(
    str(preview_path),
    preview,
    [
        cv2.IMWRITE_JPEG_QUALITY,
        96,
    ],
)


# ============================================================
# PLANE DISTANCE VISUALIZATION
# ============================================================

distance_preview = np.clip(
    plane_distance
    / 0.20,
    0.0,
    1.0,
)


distance_preview = (
    distance_preview
    * 255
).astype(
    np.uint8
)


distance_preview = cv2.applyColorMap(
    distance_preview,
    cv2.COLORMAP_TURBO,
)


# Only display within original SAM floor candidate.

distance_preview[
    ~floor_mask
] = 0


cv2.imwrite(
    str(
        OUTPUT_DIR
        / "floor_plane_distance.png"
    ),
    distance_preview,
)


# ============================================================
# SAVE PLANE DATA
# ============================================================

plane_data = {
    "plane": {
        "normal": [
            float(x)
            for x in normal
        ],
        "d": float(d),
        "origin": [
            float(x)
            for x in origin
        ],
    },

    "basis": {
        "u_axis": [
            float(x)
            for x in u_axis
        ],
        "v_axis": [
            float(x)
            for x in v_axis
        ],
        "normal": [
            float(x)
            for x in normal
        ],
    },

    "visible_extents_m": {
        "u_min": u_min,
        "u_max": u_max,
        "v_min": v_min,
        "v_max": v_max,
        "width": float(
            visible_width
        ),
        "depth": float(
            visible_depth
        ),
    },

    "statistics": {
        "sam_floor_pixels": int(
            floor_mask.sum()
        ),
        "final_floor_pixels": int(
            clean_floor.sum()
        ),
        "ransac_threshold_m": (
            RANSAC_THRESHOLD
        ),
        "ransac_initial_ratio": float(
            ransac_ratio
        ),
        "median_plane_error_m": float(
            np.median(
                final_distances
            )
        ),
        "p95_plane_error_m": float(
            np.percentile(
                final_distances,
                95,
            )
        ),
    },
}


json_path = (
    OUTPUT_DIR
    / "floor_plane.json"
)


with open(
    json_path,
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        plane_data,
        file,
        indent=2,
    )


# ============================================================
# FINISHED
# ============================================================

print()
print("=" * 72)
print("PHASE 3 COMPLETE")
print("=" * 72)

print()
print(
    "Clean floor mask:"
)
print(
    clean_mask_path
)

print()
print(
    "Floor preview:"
)
print(
    preview_path
)

print()
print(
    "Plane data:"
)
print(
    json_path
)

print()
print(
    "Distance debug:"
)
print(
    OUTPUT_DIR
    / "floor_plane_distance.png"
)

print()
print(
    "Phase runtime:",
    f"{time.perf_counter() - phase_start_time:.3f} seconds",
)

print()
print(
    "Next phase will map a material using"
    " the U/V basis above."
)
