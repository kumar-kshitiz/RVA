import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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
    Path(REQUEST_ROOM_IMAGE)
    .expanduser()
    .resolve()
    if REQUEST_ROOM_IMAGE
    else DEFAULT_ROOM_IMAGE
)

DEFAULT_MATERIAL_IMAGE = (
    ROOT
    / "data"
    / "materials"
    / "6a6da2ff0a072b4918eeed3d_7739aa21cb1a47069b84cfbbb270ce84.jpg"
)
REQUEST_MATERIAL_IMAGE = os.environ.get("MATERIAL_IMAGE", "").strip()
MATERIAL_IMAGE = (
    Path(REQUEST_MATERIAL_IMAGE).expanduser().resolve()
    if REQUEST_MATERIAL_IMAGE
    else DEFAULT_MATERIAL_IMAGE
)
MATERIAL_SOURCE = "visualize_request" if REQUEST_MATERIAL_IMAGE else "default"
GEOMETRY_FILE = ROOT / "output" / "02_moge" / "geometry.npz"
WALL_DIR = ROOT / "output" / "01_sam3" / "wall"
OUTPUT_DIR = ROOT / "output" / "04b_wallpaper_whole_wall"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# "repeat_physical", "repeat_fit_wall", or "mural"
WALLPAPER_MODE = "repeat_fit_wall"
MATERIAL_WIDTH_M = 0.78
MATERIAL_HEIGHT_M = 0.99
REPEATS_ACROSS_WALL = 3.2
REPEATS_DOWN_WALL = None
PRESERVE_REPEAT_ASPECT = True
MATCH_FRONT_WALL_LAYOUT = True

# "straight" or "half_drop"; anchor is "top_left", "center", or "legacy".
REPEAT_MATCH = "straight"
MATERIAL_ROTATION_DEG = 0.0
ANCHOR_MODE = "top_left"
OFFSET_U_M = 0.0
OFFSET_V_M = 0.0

EDGE_FEATHER_PX = 1.5
PLANE_THRESHOLD_M = 0.04
PLANE_MASK_THRESHOLD_M = 0.08
MAX_PLANE_POINTS = 200000
RANSAC_PLANE_POINTS = 30000
RANSAC_ITERATIONS = 160
PROTECT_DILATE_PX = 2
MAX_WALL_VERTICAL_COMPONENT = 0.35
MAX_DUPLICATE_OVERLAP_RATIO = 0.85

PRESERVE_WALL_LIGHTING = False
LIGHTING_STRENGTH = 0.85
LIGHTING_BLUR_SIGMA = 28.0
LIGHTING_MIN = 0.72
LIGHTING_MAX = 1.28

PROTECT_CLASSES = [
    "window", "door", "curtain", "fireplace", "cabinet",
    "plant", "sofa", "chair", "table",
]


def normalize(vector):
    vector = np.asarray(vector, dtype=np.float64)
    length = float(np.linalg.norm(vector))
    if length < 1e-10:
        raise ValueError("Zero-length vector.")
    return vector / length


def load_mask(path, width, height):
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    if mask.shape != (height, width):
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    return mask > 127


def inward_alpha(mask, feather):
    if feather <= 0.0:
        return mask.astype(np.float32)
    distance = cv2.distanceTransform(
        mask.astype(np.uint8) * 255, cv2.DIST_L2, 5
    )
    alpha = np.clip(distance / float(feather), 0.0, 1.0)
    alpha[~mask] = 0.0
    return alpha.astype(np.float32)


def fit_plane(points):
    centroid = np.mean(points, axis=0)
    centered = points - centroid
    covariance = centered.T @ centered
    _, eigenvectors = np.linalg.eigh(covariance)
    normal = normalize(eigenvectors[:, 0])
    d = -float(np.dot(normal, centroid))
    return normal, d, centroid


def refine_wall_plane(points):
    if len(points) > MAX_PLANE_POINTS:
        rng = np.random.default_rng(42)
        points = points[rng.choice(len(points), MAX_PLANE_POINTS, replace=False)]

    # SAM proposals can span multiple walls, so find the strongest vertical
    # plane instead of averaging all geometry in the proposal.
    rng = np.random.default_rng(42)
    if len(points) > RANSAC_PLANE_POINTS:
        score_points = points[
            rng.choice(len(points), RANSAC_PLANE_POINTS, replace=False)
        ]
    else:
        score_points = points

    best_normal = None
    best_d = None
    best_count = 0
    for _ in range(RANSAC_ITERATIONS):
        sample = score_points[rng.choice(len(score_points), 3, replace=False)]
        normal = np.cross(sample[1] - sample[0], sample[2] - sample[0])
        length = float(np.linalg.norm(normal))
        if length < 1e-8:
            continue
        normal = normal / length
        if abs(float(normal[1])) > MAX_WALL_VERTICAL_COMPONENT:
            continue
        d = -float(np.dot(normal, sample[0]))
        count = int(np.count_nonzero(
            np.abs(score_points @ normal + d) < PLANE_THRESHOLD_M
        ))
        if count > best_count:
            best_normal, best_d, best_count = normal, d, count

    if best_normal is None:
        raise RuntimeError("Could not find a vertical wall plane.")
    inliers = np.abs(points @ best_normal + best_d) < PLANE_THRESHOLD_M
    if int(inliers.sum()) < 1000:
        raise RuntimeError("Not enough planar wall points.")

    normal, d, centroid = fit_plane(points[inliers])
    if abs(float(normal[1])) > MAX_WALL_VERTICAL_COMPONENT:
        normal, d = best_normal, best_d
        centroid = np.mean(points[inliers], axis=0)
    return normal, d, centroid


def create_wall_basis(normal):
    camera_down = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    v_axis = camera_down - np.dot(camera_down, normal) * normal
    if float(np.linalg.norm(v_axis)) < 1e-5:
        raise RuntimeError("Could not derive wall vertical axis.")
    v_axis = normalize(v_axis)
    u_axis = normalize(np.cross(v_axis, normal))
    if float(np.dot(u_axis, [1.0, 0.0, 0.0])) < 0.0:
        u_axis = -u_axis
    return u_axis, v_axis


def rotate_uv(u, v, angle_deg):
    if abs(float(angle_deg)) < 1e-10:
        return u, v
    angle = math.radians(float(angle_deg))
    cosine, sine = math.cos(angle), math.sin(angle)
    return cosine * u + sine * v, -sine * u + cosine * v


def point_plane_distance_map(points, normal, d):
    return np.abs(
        points[..., 0] * normal[0]
        + points[..., 1] * normal[1]
        + points[..., 2] * normal[2]
        + d
    ).astype(np.float32)


def overlap_ratio(mask_a, mask_b):
    intersection = int(np.count_nonzero(mask_a & mask_b))
    area = min(int(np.count_nonzero(mask_a)), int(np.count_nonzero(mask_b)))
    return 0.0 if area <= 0 else float(intersection) / float(area)


def stabilize_overlap_labels(owner_map, overlap_mask, kernel_size=5):
    if kernel_size < 3 or kernel_size % 2 == 0 or not np.any(overlap_mask):
        return owner_map
    stabilized = owner_map.copy()
    padding = kernel_size // 2
    padded = np.pad(owner_map, padding, mode="edge")
    ys, xs = np.where(overlap_mask)
    for y, x in zip(ys, xs):
        window = padded[y:y + kernel_size, x:x + kernel_size]
        valid = window[window >= 0]
        if len(valid):
            labels, counts = np.unique(valid, return_counts=True)
            stabilized[y, x] = labels[np.argmax(counts)]
    return stabilized


def preserve_wall_lighting(mapped, room, wall_mask):
    if not PRESERVE_WALL_LIGHTING:
        return mapped
    gray = cv2.cvtColor(room, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    illumination = cv2.GaussianBlur(
        gray, (0, 0),
        sigmaX=LIGHTING_BLUR_SIGMA,
        sigmaY=LIGHTING_BLUR_SIGMA,
        borderType=cv2.BORDER_REFLECT,
    )
    values = illumination[wall_mask]
    if len(values) == 0:
        return mapped
    baseline = max(float(np.median(values)), 1e-6)
    lighting = np.clip(
        illumination / baseline, LIGHTING_MIN, LIGHTING_MAX
    )
    lighting = 1.0 - LIGHTING_STRENGTH + lighting * LIGHTING_STRENGTH
    result = mapped.astype(np.float32) * lighting[:, :, None]
    return np.clip(result, 0.0, 255.0).astype(np.uint8)


def get_anchor(u, v, mask):
    valid_u, valid_v = u[mask], v[mask]
    if len(valid_u) == 0:
        return 0.0, 0.0
    if ANCHOR_MODE == "top_left":
        return valid_u.min() - OFFSET_U_M, valid_v.min() - OFFSET_V_M
    if ANCHOR_MODE == "center":
        return (
            (valid_u.min() + valid_u.max()) * 0.5 - OFFSET_U_M,
            (valid_v.min() + valid_v.max()) * 0.5 - OFFSET_V_M,
        )
    if ANCHOR_MODE == "legacy":
        return OFFSET_U_M, OFFSET_V_M
    raise ValueError(f"Unknown ANCHOR_MODE: {ANCHOR_MODE}")


def remap_repeat(material, uu, vv):
    material_h, material_w = material.shape[:2]
    return cv2.remap(
        material,
        (uu * (material_w - 1)).astype(np.float32),
        (vv * (material_h - 1)).astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_WRAP,
    )


def sample_repeat_physical(material, u, v):
    uu = np.mod(u / MATERIAL_WIDTH_M, 1.0)
    vv = np.mod(v / MATERIAL_HEIGHT_M, 1.0)
    if REPEAT_MATCH == "half_drop":
        strips = np.floor(u / MATERIAL_WIDTH_M).astype(np.int32)
        vv = np.mod(vv + (strips & 1) * 0.5, 1.0)
    elif REPEAT_MATCH != "straight":
        raise ValueError(f"Unknown REPEAT_MATCH: {REPEAT_MATCH}")
    return remap_repeat(material, uu, vv)


def sample_repeat_fit_wall(material, u, v, layout_mask, reference=None):
    material_h, material_w = material.shape[:2]
    valid_u, valid_v = u[layout_mask], v[layout_mask]
    if len(valid_u) == 0:
        return np.zeros((*u.shape, 3), dtype=np.uint8), {}

    u_min, u_max = float(valid_u.min()), float(valid_u.max())
    v_min, v_max = float(valid_v.min()), float(valid_v.max())
    wall_width = max(u_max - u_min, 1e-6)
    wall_height = max(v_max - v_min, 1e-6)
    repeats_x = max(float(REPEATS_ACROSS_WALL), 0.1)

    if reference is not None:
        repeat_width = max(float(reference["repeat_width_m"]), 1e-6)
        repeat_height = max(float(reference["repeat_height_m"]), 1e-6)
        repeats_x = wall_width / repeat_width
        repeats_y = wall_height / repeat_height
    elif REPEATS_DOWN_WALL is not None:
        repeats_y = max(float(REPEATS_DOWN_WALL), 0.1)
        repeat_width = wall_width / repeats_x
        repeat_height = wall_height / repeats_y
    else:
        repeat_width = wall_width / repeats_x
        if PRESERVE_REPEAT_ASPECT:
            repeat_height = repeat_width * float(material_h) / max(material_w, 1)
        else:
            repeat_height = wall_height / repeats_x
        repeats_y = wall_height / max(repeat_height, 1e-6)

    uu = np.mod((u - u_min) / repeat_width, 1.0)
    vv = np.mod((v - v_min) / repeat_height, 1.0)
    if REPEAT_MATCH == "half_drop":
        strips = np.floor((u - u_min) / repeat_width).astype(np.int32)
        vv = np.mod(vv + (strips & 1) * 0.5, 1.0)
    elif REPEAT_MATCH != "straight":
        raise ValueError(f"Unknown REPEAT_MATCH: {REPEAT_MATCH}")

    info = {
        "wall_u_min": u_min, "wall_u_max": u_max,
        "wall_v_min": v_min, "wall_v_max": v_max,
        "wall_width_m": wall_width, "wall_height_m": wall_height,
        "repeats_x": float(repeats_x), "repeats_y": float(repeats_y),
        "repeat_width_m": float(repeat_width),
        "repeat_height_m": float(repeat_height),
    }
    return remap_repeat(material, uu, vv), info


def sample_mural(material, u, v, mask):
    material_h, material_w = material.shape[:2]
    valid_u, valid_v = u[mask], v[mask]
    if len(valid_u) == 0:
        return np.zeros((*u.shape, 3), dtype=np.uint8)
    u_min, u_max = float(valid_u.min()), float(valid_u.max())
    v_min, v_max = float(valid_v.min()), float(valid_v.max())
    map_x = np.clip(
        (u - u_min) / max(u_max - u_min, 1e-6) * (material_w - 1),
        0, material_w - 1,
    ).astype(np.float32)
    map_y = np.clip(
        (v - v_min) / max(v_max - v_min, 1e-6) * (material_h - 1),
        0, material_h - 1,
    ).astype(np.float32)
    return cv2.remap(
        material, map_x, map_y, interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def sample_material(material, u, v, layout_mask, reference=None):
    anchor_u, anchor_v = get_anchor(u, v, layout_mask)
    local_u, local_v = rotate_uv(
        u - anchor_u, v - anchor_v, MATERIAL_ROTATION_DEG
    )
    if WALLPAPER_MODE == "repeat_physical":
        return sample_repeat_physical(material, local_u, local_v), {}
    if WALLPAPER_MODE == "repeat_fit_wall":
        return sample_repeat_fit_wall(
            material, local_u, local_v, layout_mask, reference
        )
    if WALLPAPER_MODE == "mural":
        return sample_mural(material, local_u, local_v, layout_mask), {}
    raise ValueError(f"Unknown WALLPAPER_MODE: {WALLPAPER_MODE}")


print()
print("=" * 78)
print("WALLPAPER WHOLE-WALL RENDER")
print("=" * 78)
print("Mode:", WALLPAPER_MODE)
print("Repeat match:", REPEAT_MATCH)
print("Rotation:", MATERIAL_ROTATION_DEG)
print("Anchor:", ANCHOR_MODE)
print("Material source:", MATERIAL_SOURCE)
print("Material path:", MATERIAL_IMAGE)

room = cv2.imread(str(ROOM_IMAGE))
if room is None:
    raise RuntimeError(f"Could not load room: {ROOM_IMAGE}")
material = cv2.imread(str(MATERIAL_IMAGE))
if material is None:
    raise RuntimeError(f"Could not load material: {MATERIAL_IMAGE}")

geometry = np.load(GEOMETRY_FILE)
points = geometry["points"].astype(np.float32)
valid_geometry = geometry["valid_mask"].astype(bool)
height, width = room.shape[:2]
if points.shape[:2] != (height, width):
    raise RuntimeError("Room / geometry resolution mismatch.")

wall_paths = sorted(WALL_DIR.glob("instance_*.png"))
if not wall_paths and (WALL_DIR / "union.png").exists():
    wall_paths = [WALL_DIR / "union.png"]
if not wall_paths:
    raise RuntimeError("No SAM3 wall masks found.")

print("Wall instances:", len(wall_paths))
print("Room:", width, "x", height)
print("Material:", material.shape[1], "x", material.shape[0])

protect_mask = np.zeros((height, width), dtype=bool)
for class_name in PROTECT_CLASSES:
    mask = load_mask(
        ROOT / "output" / "01_sam3" / class_name / "union.png",
        width, height,
    )
    if mask is not None:
        protect_mask |= mask
if PROTECT_DILATE_PX > 0:
    size = PROTECT_DILATE_PX * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    protect_mask = cv2.dilate(
        protect_mask.astype(np.uint8) * 255, kernel, iterations=1
    ) > 0

# Identify the front wall before rendering. SAM instance order is arbitrary,
# and side walls must not calculate their layout before the reference exists.
wall_entries = list(enumerate(wall_paths))
if MATCH_FRONT_WALL_LAYOUT and WALLPAPER_MODE == "repeat_fit_wall":
    front_scores = []
    for wall_index, wall_path in wall_entries:
        candidate_mask = load_mask(wall_path, width, height)
        if candidate_mask is None:
            continue
        candidate_mask &= valid_geometry
        candidate_mask &= ~protect_mask
        candidate_fit = cv2.erode(
            candidate_mask.astype(np.uint8) * 255,
            np.ones((7, 7), np.uint8),
            iterations=1,
        ) > 0
        candidate_points = points[candidate_fit]
        if len(candidate_points) < 2000:
            continue
        try:
            candidate_normal, _, _ = refine_wall_plane(candidate_points)
        except RuntimeError:
            continue

        # Front walls have a Z-dominant normal; side walls are X-dominant.
        front_score = (
            abs(float(candidate_normal[2]))
            - abs(float(candidate_normal[0]))
        )
        front_scores.append((front_score, wall_index))

    if front_scores:
        _, front_wall_index = max(front_scores)
        front_entry = next(
            entry for entry in wall_entries if entry[0] == front_wall_index
        )
        wall_entries = [front_entry] + [
            entry for entry in wall_entries if entry[0] != front_wall_index
        ]
        print("Front-wall layout reference: wall", front_wall_index)

base_room = room.astype(np.float32)
final_rgb = np.zeros((height, width, 3), dtype=np.float32)
final_alpha = np.zeros((height, width), dtype=np.float32)
owner_map = np.full((height, width), -1, dtype=np.int32)
best_distance = np.full((height, width), np.inf, dtype=np.float32)
overlap_count = np.zeros((height, width), dtype=np.uint16)
meta_walls = []
wall_results = []
accepted_masks = []
front_layout = None

for wall_index, wall_path in wall_entries:
    print()
    print(f"Processing wall {wall_index}: {wall_path.name}")
    wall_mask = load_mask(wall_path, width, height)
    if wall_mask is None:
        continue
    wall_mask &= valid_geometry
    wall_mask &= ~protect_mask

    # Keep full SAM bounds for pattern scale/phase. Plane filtering affects
    # coverage only and therefore cannot rearrange the wallpaper.
    layout_mask = wall_mask.copy()
    fit_mask = cv2.erode(
        wall_mask.astype(np.uint8) * 255,
        np.ones((7, 7), np.uint8), iterations=1,
    ) > 0
    wall_points = points[fit_mask]
    if len(wall_points) < 2000:
        print("Skipping: too few wall pixels.")
        continue
    try:
        normal, d, origin = refine_wall_plane(wall_points)
    except RuntimeError as exc:
        print(f"Skipping: {exc}")
        continue

    if abs(float(normal[1])) > MAX_WALL_VERTICAL_COMPONENT:
        print("Skipping: fitted plane is not wall-like.")
        continue
    plane_distance = point_plane_distance_map(points, normal, d)
    wall_mask &= plane_distance < PLANE_MASK_THRESHOLD_M
    plane_pixels = int(np.count_nonzero(wall_mask))
    if plane_pixels < 1000:
        print("Skipping: too few pixels match the fitted wall plane.")
        continue
    print("Plane-consistent wall pixels:", plane_pixels)

    duplicate_of, duplicate_ratio = None, 0.0
    for accepted_index, accepted_mask in accepted_masks:
        ratio = overlap_ratio(wall_mask, accepted_mask)
        if ratio > duplicate_ratio:
            duplicate_of, duplicate_ratio = accepted_index, ratio
    if duplicate_ratio >= MAX_DUPLICATE_OVERLAP_RATIO:
        print(
            f"Skipping: near-duplicate of wall {duplicate_of} "
            f"(overlap={duplicate_ratio:.3f})."
        )
        continue

    u_axis, v_axis = create_wall_basis(normal)
    is_front = abs(float(normal[2])) >= abs(float(normal[0]))
    delta = points - origin.reshape(1, 1, 3)
    u = np.sum(delta * u_axis.reshape(1, 1, 3), axis=2)
    v = np.sum(delta * v_axis.reshape(1, 1, 3), axis=2)
    reference = front_layout if MATCH_FRONT_WALL_LAYOUT and not is_front else None
    mapped, mode_info = sample_material(
        material, u, v, layout_mask, reference
    )

    if (
        MATCH_FRONT_WALL_LAYOUT and is_front and front_layout is None
        and WALLPAPER_MODE == "repeat_fit_wall"
    ):
        front_layout = {
            "wall_index": int(wall_index),
            "repeat_width_m": float(mode_info["repeat_width_m"]),
            "repeat_height_m": float(mode_info["repeat_height_m"]),
        }
        print(
            "Using this front wall as the shared wallpaper layout:",
            f'{front_layout["repeat_width_m"]:.3f}m x',
            f'{front_layout["repeat_height_m"]:.3f}m per repeat.',
        )

    mapped = preserve_wall_lighting(mapped, room, wall_mask)
    alpha = inward_alpha(wall_mask, EDGE_FEATHER_PX)
    active = alpha > 0.0
    overlap_count[active] += 1
    take = active & (plane_distance < best_distance)
    best_distance[take] = plane_distance[take]
    final_alpha[take] = alpha[take]
    final_rgb[take] = mapped[take].astype(np.float32)
    owner_map[take] = wall_index

    cv2.imwrite(
        str(OUTPUT_DIR / f"wall_{wall_index}_mask.png"),
        wall_mask.astype(np.uint8) * 255,
    )
    mapped_debug = np.zeros_like(room)
    mapped_debug[wall_mask] = mapped[wall_mask]
    cv2.imwrite(str(OUTPUT_DIR / f"wall_{wall_index}_mapped.png"), mapped_debug)

    meta_walls.append({
        "wall_index": int(wall_index), "wall_path": str(wall_path),
        "plane_normal": [float(x) for x in normal.tolist()],
        "plane_d": float(d),
        "origin": [float(x) for x in origin.tolist()],
        "u_axis": [float(x) for x in u_axis.tolist()],
        "v_axis": [float(x) for x in v_axis.tolist()],
        "mode_info": mode_info,
        "uses_front_wall_layout": bool(reference is not None),
        "duplicate_overlap_ratio": float(duplicate_ratio),
        "plane_pixel_count": plane_pixels,
    })
    wall_results.append({"wall_index": wall_index, "mapped": mapped, "alpha": alpha})
    accepted_masks.append((wall_index, wall_mask.copy()))

overlap_mask = overlap_count > 1
stable_owner = stabilize_overlap_labels(owner_map, overlap_mask, kernel_size=5)
if np.any(stable_owner != owner_map):
    final_rgb.fill(0.0)
    final_alpha.fill(0.0)
    for wall in wall_results:
        owned = stable_owner == wall["wall_index"]
        final_rgb[owned] = wall["mapped"][owned].astype(np.float32)
        final_alpha[owned] = wall["alpha"][owned]

alpha3 = final_alpha[:, :, None]
result = np.clip(
    base_room * (1.0 - alpha3) + final_rgb * alpha3, 0.0, 255.0
).astype(np.uint8)
final_path = OUTPUT_DIR / "01_walls_wallpaper.png"
cv2.imwrite(str(final_path), result, [cv2.IMWRITE_PNG_COMPRESSION, 9])
overlap_debug = np.clip(
    overlap_count.astype(np.float32) * 80.0, 0.0, 255.0
).astype(np.uint8)
cv2.imwrite(str(OUTPUT_DIR / "wall_overlap_debug.png"), overlap_debug)

meta = {
    "mode": WALLPAPER_MODE,
    "repeat_match": REPEAT_MATCH,
    "rotation_deg": float(MATERIAL_ROTATION_DEG),
    "anchor_mode": ANCHOR_MODE,
    "repeats_across_wall": float(REPEATS_ACROSS_WALL),
    "repeats_down_wall": None if REPEATS_DOWN_WALL is None else float(REPEATS_DOWN_WALL),
    "preserve_repeat_aspect": bool(PRESERVE_REPEAT_ASPECT),
    "match_front_wall_layout": bool(MATCH_FRONT_WALL_LAYOUT),
    "front_wall_layout": front_layout,
    "overlap_pixels": int(np.count_nonzero(overlap_mask)),
    "room_image": str(ROOM_IMAGE),
    "material_image": str(MATERIAL_IMAGE),
    "material_source": MATERIAL_SOURCE,
    "walls": meta_walls,
    "final_output": str(final_path),
}
with (OUTPUT_DIR / "render_meta.json").open("w", encoding="utf-8") as handle:
    json.dump(meta, handle, indent=2)

print()
print("=" * 78)
print("DONE")
print("=" * 78)
print(final_path)
