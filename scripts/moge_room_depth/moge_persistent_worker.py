#!/usr/bin/env python3
"""Long-lived MoGe process used by api.py."""

import base64
import io
import json
import sys
import traceback
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MOGE_ROOT = ROOT / "third_party" / "MoGe"
for import_path in (ROOT, MOGE_ROOT):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

import torch
from moge.model.v2 import MoGeModel

MODEL_NAME = "Ruicheng/moge-2-vitb-normal"
PROTOCOL_PREFIX = "__MOGE_WORKER__"


def send_event(**payload):
    print(PROTOCOL_PREFIX + json.dumps(payload), flush=True)


def load_model():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available for the persistent MoGe worker.")
    print(f"Loading persistent MoGe model: {MODEL_NAME}", flush=True)
    model = MoGeModel.from_pretrained(MODEL_NAME).to("cuda").eval()
    print("Persistent MoGe model loaded.", flush=True)
    return model


def run_geometry(model, image_bytes, *, compressed=False):
    """Run inference directly and return geometry as an in-memory NPZ payload."""
    encoded = np.frombuffer(image_bytes, dtype=np.uint8)
    image_bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError("MoGe received an unreadable room image.")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    input_tensor = torch.from_numpy(image_rgb).to("cuda", dtype=torch.float32)
    input_tensor = input_tensor.permute(2, 0, 1) / 255.0
    with torch.inference_mode():
        output = model.infer(input_tensor)

    required_keys = ("points", "depth", "mask", "intrinsics")
    missing = [key for key in required_keys if key not in output]
    if missing:
        raise RuntimeError(f"MoGe output missing required keys: {missing}")

    geometry = {
        "points": output["points"].detach().float().cpu().numpy(),
        "depth": output["depth"].detach().float().cpu().numpy(),
        "valid_mask": output["mask"].detach().cpu().numpy().astype(bool, copy=False),
        "intrinsics": output["intrinsics"].detach().float().cpu().numpy(),
    }
    if "normal" in output:
        geometry["normals"] = output["normal"].detach().float().cpu().numpy()

    stream = io.BytesIO()
    # In-process consumers need identical arrays, not a CPU-heavy DEFLATE pass.
    # Keep compression for the subprocess's base64/stdout transport.
    save = np.savez_compressed if compressed else np.savez
    save(stream, **geometry)
    return stream.getvalue()


def main():
    model = load_model()
    send_event(event="ready")

    for raw_line in sys.stdin:
        request = {}
        try:
            request = json.loads(raw_line)
            request_id = request.get("id")
            if request.get("command") == "shutdown":
                send_event(event="stopped", id=request_id)
                return
            image_bytes = base64.b64decode(request["room_image_bytes"])
            geometry_npz = run_geometry(model, image_bytes, compressed=True)
            send_event(
                event="completed",
                id=request_id,
                geometry_npz=base64.b64encode(geometry_npz).decode("ascii"),
            )
        except Exception as exc:
            traceback.print_exc()
            send_event(event="failed", id=request.get("id"), error=str(exc))


if __name__ == "__main__":
    main()
