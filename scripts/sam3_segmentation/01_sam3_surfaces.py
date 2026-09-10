from pathlib import Path
from contextlib import nullcontext
import json
import os
import re
import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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

# ============================================================
# OUTPUT
# ============================================================

OUTPUT_DIR = Path(
    os.environ.get(
        "SAM3_OUTPUT_DIR",
        str(ROOT / "output" / "01_sam3"),
    )
)


# ============================================================
# ONLY KEEP CLASSES YOU ACTUALLY USE
# ============================================================
#
# Per workflow:
#   SAM3_CLASSES=floor
#   SAM3_CLASSES=wall
#   SAM3_CLASSES=sofa
#   SAM3_CLASSES=window
#   SAM3_CLASSES=curtain
#   SAM3_CLASSES=carpet
#
# Multiple:
#   SAM3_CLASSES=wall,window,curtain
#
# Do NOT query 16 classes for every visualization request.
# ============================================================

PROMPTS = {
    "carpet": "carpet",
    "curtain": "curtain",
    "plant": "plant",
    "floor": "floor",
    "sofa": "sofa",
    "wall": "wall",
    "window": "window",
    "carpet": "carpet",
}

DEFAULT_CLASSES = [
    "floor",
    "wall",
    "sofa",
    "window",
    "curtain",
    "carpet"
]


# ============================================================
# OUTPUT POLICY
# ============================================================

# Downstream code may need separate instances for these.
INSTANCE_REQUIRED_CLASSES = {
    "sofa",
    "window",
    "curtain",
    "wall",
}

SAVE_OVERLAYS = os.environ.get("SAM3_SAVE_OVERLAYS", "0") == "1"
SAVE_METADATA = os.environ.get("SAM3_SAVE_METADATA", "0") == "1"


# ============================================================
# CACHE
# ============================================================

ENABLE_CACHE = os.environ.get("SAM3_ENABLE_CACHE", "0") == "1"
CACHE_FILE = OUTPUT_DIR / "_sam3_cache.json"


# ============================================================
# INFERENCE SETTINGS
# ============================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

USE_BF16 = (
    DEVICE == "cuda"
    and os.environ.get("SAM3_BF16", "1") == "1"
)

if DEVICE == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

torch.set_float32_matmul_precision("high")


# ============================================================
# LONG-LIVED MODEL SINGLETON
# ============================================================
#
# Biggest production improvement:
# import this module in a worker and call segment_room().
# Do NOT launch a fresh Python subprocess for SAM3 on every request.
# ============================================================

_MODEL = None
_PROCESSOR = None


def get_processor():
    global _MODEL, _PROCESSOR

    if _PROCESSOR is not None:
        return _PROCESSOR

    print("Loading SAM3...")

    _MODEL = build_sam3_image_model()
    _MODEL.eval()

    _PROCESSOR = Sam3Processor(_MODEL)

    print("SAM3 loaded.")

    return _PROCESSOR


# ============================================================
# HELPERS
# ============================================================

def get_requested_classes():
    raw = os.environ.get("SAM3_CLASSES", "").strip()

    if not raw:
        return DEFAULT_CLASSES.copy()

    classes = [
        x.strip()
        for x in raw.split(",")
        if x.strip()
    ]

    unknown = [
        x
        for x in classes
        if x not in PROMPTS
    ]

    if unknown:
        raise ValueError(
            f"Unknown SAM3_CLASSES: {unknown}. "
            f"Available: {list(PROMPTS)}"
        )

    return classes


def autocast_context():
    if USE_BF16:
        return torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
        )

    return nullcontext()


def to_numpy(value):
    if torch.is_tensor(value):
        return value.detach().float().cpu().numpy()

    return np.asarray(value)


def prepare_masks(masks):
    masks = to_numpy(masks)

    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    elif masks.ndim == 2:
        masks = masks[None, ...]

    return masks


def make_binary(mask):
    mask = np.asarray(mask)

    if mask.dtype == bool:
        return mask

    if mask.size == 0:
        return mask.astype(bool)

    if mask.min() >= 0 and mask.max() <= 1:
        return mask > 0.5

    return mask > 0


def ensure_size(mask, width, height):
    if mask.shape == (height, width):
        return mask.astype(bool)

    return cv2.resize(
        mask.astype(np.uint8),
        (width, height),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)


def save_mask(path, mask):
    cv2.imwrite(
        str(path),
        mask.astype(np.uint8) * 255,
    )


def clear_old_instances(class_dir):
    for path in class_dir.glob("instance_*.png"):
        try:
            path.unlink()
        except FileNotFoundError:
            pass


def create_overlay(image_rgb, mask):
    output = image_rgb.copy().astype(np.float32)

    output[mask] = (
        output[mask] * 0.45
        + np.array([40, 220, 90], dtype=np.float32) * 0.55
    )

    return np.clip(output, 0, 255).astype(np.uint8)


def image_signature(path):
    stat = path.stat()

    return {
        "path": str(path.resolve()),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def cache_payload(image_path, classes):
    return {
        "image": image_signature(image_path),
        "classes": sorted(classes),
        "bf16": bool(USE_BF16),
    }


def cache_is_valid(image_path, classes):
    if not ENABLE_CACHE or not CACHE_FILE.exists():
        return False

    try:
        saved = json.loads(
            CACHE_FILE.read_text(encoding="utf-8")
        )
    except Exception:
        return False

    if saved != cache_payload(image_path, classes):
        return False

    for class_name in classes:
        if not (
            OUTPUT_DIR
            / class_name
            / "union.png"
        ).exists():
            return False

    return True


def write_cache(image_path, classes):
    if not ENABLE_CACHE:
        return

    CACHE_FILE.write_text(
        json.dumps(
            cache_payload(image_path, classes),
            indent=2,
        ),
        encoding="utf-8",
    )


# ============================================================
# MAIN
# ============================================================

def segment_room(
    image_path=ROOM_IMAGE,
    classes=None,
    processor=None,
):
    image_path = Path(image_path)

    if classes is None:
        classes = get_requested_classes()

    # remove duplicates but preserve order
    classes = list(dict.fromkeys(classes))

    if not image_path.exists():
        raise FileNotFoundError(
            f"Room image not found: {image_path}"
        )

    # --------------------------------------------------------
    # FASTEST PATH:
    # same room + same required masks already exist
    # --------------------------------------------------------

    if cache_is_valid(image_path, classes):
        print("SAM3 cache hit. Skipping segmentation.")
        return {
            "cached": True,
            "classes": classes,
            "output_dir": str(OUTPUT_DIR),
        }

    total_start = time.perf_counter()

    print()
    print("=" * 64)
    print("SAM3 FAST ROOM SEGMENTATION")
    print("=" * 64)

    print("Image:", image_path)
    print("Classes:", classes)
    print("Device:", DEVICE)
    print("BF16:", USE_BF16)

    image_pil = Image.open(image_path).convert("RGB")
    image_rgb = np.asarray(image_pil)

    height, width = image_rgb.shape[:2]

    if processor is None:
        processor = get_processor()

    # --------------------------------------------------------
    # ENCODE ROOM ONCE
    # --------------------------------------------------------

    encode_start = time.perf_counter()

    with torch.inference_mode():
        with autocast_context():
            state = processor.set_image(image_pil)

    if DEVICE == "cuda":
        torch.cuda.synchronize()

    print(
        f"Image encode: "
        f"{time.perf_counter() - encode_start:.3f}s"
    )

    metadata = {}

    # --------------------------------------------------------
    # RUN ONLY REQUIRED CLASSES
    # --------------------------------------------------------

    for class_name in classes:
        class_start = time.perf_counter()
        prompt = PROMPTS[class_name]

        # Avoid prompt state carrying into next class.
        try:
            processor.reset_all_prompts(state)
        except Exception:
            pass

        with torch.inference_mode():
            with autocast_context():
                result = processor.set_text_prompt(
                    state=state,
                    prompt=prompt,
                )

        if DEVICE == "cuda":
            torch.cuda.synchronize()

        masks = prepare_masks(
            result.get("masks", [])
        )

        class_dir = OUTPUT_DIR / class_name
        class_dir.mkdir(parents=True, exist_ok=True)

        clear_old_instances(class_dir)

        union_mask = np.zeros(
            (height, width),
            dtype=bool,
        )

        save_instances = (
            class_name
            in INSTANCE_REQUIRED_CLASSES
        )

        saved_instance_count = 0

        for raw_mask in masks:
            binary = ensure_size(
                make_binary(raw_mask),
                width,
                height,
            )

            if not np.any(binary):
                continue

            union_mask |= binary

            if save_instances:
                save_mask(
                    class_dir
                    / f"instance_{saved_instance_count:02d}.png",
                    binary,
                )

            saved_instance_count += 1

        # Always save union because almost every downstream stage
        # can use it.
        save_mask(
            class_dir / "union.png",
            union_mask,
        )

        # Debug only. Disabled by default in production.
        if SAVE_OVERLAYS:
            overlay = create_overlay(
                image_rgb,
                union_mask,
            )

            cv2.imwrite(
                str(class_dir / "overlay.jpg"),
                cv2.cvtColor(
                    overlay,
                    cv2.COLOR_RGB2BGR,
                ),
                [cv2.IMWRITE_JPEG_QUALITY, 90],
            )

        elapsed = (
            time.perf_counter()
            - class_start
        )

        print(
            f"{class_name}: "
            f"{saved_instance_count} masks, "
            f"{elapsed:.3f}s"
        )

        if SAVE_METADATA:
            metadata[class_name] = {
                "prompt": prompt,
                "instance_count": int(
                    saved_instance_count
                ),
                "instances_saved": bool(
                    save_instances
                ),
                "union": str(
                    class_dir / "union.png"
                ),
            }

    if SAVE_METADATA:
        (
            OUTPUT_DIR / "detections.json"
        ).write_text(
            json.dumps(
                metadata,
                indent=2,
            ),
            encoding="utf-8",
        )

    write_cache(
        image_path,
        classes,
    )

    total_time = (
        time.perf_counter()
        - total_start
    )

    print()
    print(
        f"Total SAM3 time: {total_time:.3f}s"
    )

    return {
        "cached": False,
        "classes": classes,
        "output_dir": str(OUTPUT_DIR),
        "seconds": float(total_time),
    }


def segment_material(
    image_path,
    output_dir=None,
    prompts=None,
    detection_threshold=0.25,
    min_mask_area_px=500,
    max_mask_area_ratio=0.80,
    processor=None,
):
    """Segment flooring pieces with the same long-lived native SAM3 model."""
    image_path = Path(image_path)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_dir = Path(
        output_dir or ROOT / "output" / "06b_sam3_material_test"
    )
    prompts = prompts or [
        "individual wooden flooring plank",
        "single wooden floor plank",
        "wood floor plank",
        "individual laminate flooring plank",
        "floorboard",
    ]
    if not image_path.is_file():
        raise FileNotFoundError(f"Material image not found: {image_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    image_pil = Image.open(image_path).convert("RGB")
    image_rgb = np.asarray(image_pil)
    height, width = image_rgb.shape[:2]
    image_area = height * width
    if processor is None:
        processor = get_processor()

    with torch.inference_mode():
        with autocast_context():
            state = processor.set_image(image_pil)

    summary = {
        "model": "persistent-native-sam3",
        "image": str(image_path),
        "width": int(width),
        "height": int(height),
        "detection_threshold": float(detection_threshold),
        "mask_threshold": 0.5,
        "prompts": [],
    }

    for prompt_index, prompt in enumerate(prompts):
        prompt_name = re.sub(r"[^a-z0-9]+", "_", prompt.lower()).strip("_")
        prompt_dir = output_dir / f"{prompt_index:02d}_{prompt_name}"
        prompt_dir.mkdir(parents=True, exist_ok=True)
        clear_old_instances(prompt_dir)

        try:
            processor.reset_all_prompts(state)
        except Exception:
            pass
        with torch.inference_mode():
            with autocast_context():
                result = processor.set_text_prompt(state=state, prompt=prompt)

        masks = prepare_masks(result.get("masks", []))
        raw_scores = result.get("scores", result.get("confidence", []))
        scores_array = to_numpy(raw_scores)
        scores = scores_array.reshape(-1) if scores_array.size else []
        instances = []
        union_mask = np.zeros((height, width), dtype=bool)

        for mask_index, raw_mask in enumerate(masks):
            score = float(scores[mask_index]) if mask_index < len(scores) else 1.0
            if score < detection_threshold:
                continue
            mask = ensure_size(make_binary(raw_mask), width, height)
            area = int(mask.sum())
            area_ratio = area / float(max(image_area, 1))
            if area < min_mask_area_px or area_ratio > max_mask_area_ratio:
                continue

            ys, xs = np.where(mask)
            if len(xs) == 0:
                continue
            box = [
                float(xs.min()), float(ys.min()),
                float(xs.max() + 1), float(ys.max() + 1),
            ]
            instance_index = len(instances)
            mask_path = prompt_dir / f"instance_{instance_index:03d}.png"
            save_mask(mask_path, mask)
            union_mask |= mask
            instances.append({
                "instance_index": instance_index,
                "score": score,
                "area_px": area,
                "area_ratio": area_ratio,
                "box_xyxy": box,
                "mask": str(mask_path),
            })

        union_path = prompt_dir / "union.png"
        overlay_path = prompt_dir / "overlay.jpg"
        save_mask(union_path, union_mask)
        if SAVE_OVERLAYS:
            overlay = create_overlay(image_rgb, union_mask)
            cv2.imwrite(
                str(overlay_path),
                cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 96],
            )
        prompt_summary = {
            "prompt": prompt,
            "raw_detection_count": int(len(masks)),
            "accepted_detection_count": int(len(instances)),
            "overlay": str(overlay_path),
            "union": str(union_path),
            "instances": instances,
        }
        (prompt_dir / "results.json").write_text(
            json.dumps(prompt_summary, indent=2), encoding="utf-8"
        )
        summary["prompts"].append(prompt_summary)
        print(f"{prompt}: {len(instances)} accepted masks")

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    segment_room()
