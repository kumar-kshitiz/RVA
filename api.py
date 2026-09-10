#!/usr/bin/env python3
import atexit
import base64
import hashlib
import importlib.util
import json
import mimetypes
import os
import re
import runpy
import subprocess
import threading
import time
import uuid
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlparse
from urllib.request import Request, urlopen

from flask import Flask, request, jsonify

from dotenv import load_dotenv

from in_memory_workspace import InMemoryWorkspace
from pipeline_runtime import PipelineRuntime, ROOM_CLASSES

load_dotenv()

APP = Flask(__name__)


@APP.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response

API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("PORT", "5000"))
BASE_DIR = Path(__file__).resolve().parent
MATERIALS_DIR = BASE_DIR / "data" / "materials"
ROOMS_DIR = BASE_DIR / "data" / "rooms"
MAX_MATERIAL_BYTES = 20 * 1024 * 1024
MAX_CLOUDINARY_IMAGE_BYTES = 10 * 1024 * 1024
VISUALIZE_WAIT_SECONDS = int(os.getenv("VISUALIZE_WAIT_SECONDS", "1800"))

FINAL_OUTPUTS = {
    "window_blind": "output/window_blinds/02_room_mapping/00_final_room_with_blinds.png",
    "wallpaper": "output/04b_wallpaper_whole_wall/01_walls_wallpaper.png",
    "upholstery": "output/04c_sofa_material/sofa_material.jpg",
    "carpet": "output/04d_carpet_material/carpet_material.jpg",
    "curtains": "output/04h_window_curtains_natural/window_curtains.png",
    "flooring": "output/09_room_floor_render/01_room_floor_render.png",
}

ROOM_PREPROCESSING = [
    "scripts/sam3_segmentation/01_sam3_surfaces.py",
    "scripts/moge_room_depth/02_moge_geometry.py",
]

DEFAULT_WORKFLOW_PYTHON = BASE_DIR / ".venv" / "bin" / "python"
SAM3_ROOM_SCRIPT = "scripts/sam3_segmentation/01_sam3_surfaces.py"
SAM3_MATERIAL_SCRIPT = "scripts/flooring/06b_sam3_material_test.py"
SAM3_ENGINE = None
MOGE_SCRIPT = "scripts/moge_room_depth/02_moge_geometry.py"
MOGE_WORKER_SCRIPT = BASE_DIR / "scripts/moge_room_depth/moge_persistent_worker.py"
MOGE_WORKER_PYTHON = BASE_DIR / ".venv/bin/python"
MOGE_PROTOCOL_PREFIX = "__MOGE_WORKER__"

WORKFLOWS = {
    "window_blind": ROOM_PREPROCESSING + [
        "scripts/window_blinds/create_blind_patterns.py",
        "scripts/window_blinds/02_apply_blind_to_room_v2.py",
    ],
    "wallpaper": ROOM_PREPROCESSING + [
        "scripts/wallpaper/04b_wallpaper_whole_wall_repeat.py"
    ],
    "upholstery": ROOM_PREPROCESSING + [
        "scripts/upholstery/04c_sofa_material.py"
    ],
    "carpet": ROOM_PREPROCESSING + [
        "scripts/flooring/03_floor_plane.py",
        "scripts/carpet/04d_carpet_material.py",
    ],
    "curtains": [
        SAM3_ROOM_SCRIPT,
        "scripts/curtains/04e_curtains_material.py"
    ],
    "flooring": ROOM_PREPROCESSING + [
        "scripts/flooring/06b_sam3_material_test.py",
        "scripts/flooring/06d_sam3_primary_piece_extractor.py",
        "scripts/flooring/07_flooring_layout_engine_v2.py",
        "scripts/flooring/08_map_sam3_pieces_to_layout.py",
        "scripts/flooring/03_floor_plane.py",
        "scripts/flooring/09_render_textured_floor_in_room.py",
    ],
}

CATEGORY_ALIASES = {
    "artificial_green": "flooring",
    "artificialgreen": "flooring",
    "carpet_&_rugs": "carpet",
    "carpet_and_rugs": "carpet",
    "windowblind": "window_blind",
    "window_blind": "window_blind",
    "window_blinds": "window_blind",
}

JOB_STORE = {}
JOB_ARTIFACTS = {}
JOB_LOCK = threading.Lock()
WORKFLOW_RUN_LOCK = threading.Lock()
PIPELINE = PipelineRuntime(BASE_DIR)

class PersistentMogeWorker:
    def __init__(self):
        self.process = None
        self.lock = threading.Lock()

    def _read_event(self):
        if self.process is None or self.process.stdout is None:
            raise RuntimeError("Persistent MoGe worker is not running.")
        while True:
            line = self.process.stdout.readline()
            if not line:
                return_code = self.process.poll()
                raise RuntimeError(
                    f"Persistent MoGe worker stopped unexpectedly ({return_code})."
                )
            line = line.rstrip()
            if line.startswith(MOGE_PROTOCOL_PREFIX):
                return json.loads(line[len(MOGE_PROTOCOL_PREFIX):])
            print(f"[MoGe] {line}", flush=True)

    def start(self):
        with self.lock:
            if self.process is not None and self.process.poll() is None:
                return
            if not MOGE_WORKER_PYTHON.is_file():
                raise FileNotFoundError(
                    f"MoGe Python environment not found: {MOGE_WORKER_PYTHON}"
                )
            self.process = subprocess.Popen(
                [str(MOGE_WORKER_PYTHON), "-u", str(MOGE_WORKER_SCRIPT)],
                cwd=BASE_DIR,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=os.environ.copy(),
            )
            event = self._read_event()
            if event.get("event") != "ready":
                raise RuntimeError(f"Unexpected MoGe startup response: {event}")

    def estimate(self, room_image_bytes):
        if self.process is None or self.process.poll() is not None:
            self.start()
        with self.lock:
            request_id = uuid.uuid4().hex
            self.process.stdin.write(json.dumps({
                "id": request_id,
                "room_image_bytes": base64.b64encode(room_image_bytes).decode("ascii"),
            }) + "\n")
            self.process.stdin.flush()
            while True:
                event = self._read_event()
                if event.get("id") != request_id:
                    continue
                if event.get("event") == "completed":
                    return base64.b64decode(event["geometry_npz"])
                raise RuntimeError(event.get("error", "Persistent MoGe inference failed."))

    def stop(self):
        process = self.process
        if process is None or process.poll() is not None:
            return
        try:
            process.terminate()
            process.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            process.kill()


MOGE_WORKER = PersistentMogeWorker()
atexit.register(MOGE_WORKER.stop)

def utc_now():
    return datetime.now(timezone.utc).isoformat()


def get_sam3_engine():
    global SAM3_ENGINE
    if SAM3_ENGINE is not None:
        return SAM3_ENGINE

    engine_path = BASE_DIR / SAM3_ROOM_SCRIPT
    spec = importlib.util.spec_from_file_location(
        "room_visualizer_persistent_sam3",
        engine_path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load persistent SAM3 engine: {engine_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    SAM3_ENGINE = module
    return SAM3_ENGINE


def normalize_category(category):
    normalized = "_".join(str(category).strip().lower().split())
    return CATEGORY_ALIASES.get(normalized, normalized)


def create_job(
    category,
    material_path,
    room_image_path,
    room_image_url,
    room_image_hash,
    room_image_reused,
    requested_at_monotonic=None,
):
    job_id = str(uuid.uuid4())
    artifacts = InMemoryWorkspace(BASE_DIR)
    artifacts.room_bytes = Path(room_image_path).read_bytes()
    artifacts.material_bytes = Path(material_path).read_bytes()
    with JOB_LOCK:
        JOB_ARTIFACTS[job_id] = artifacts
        JOB_STORE[job_id] = {
            "id": job_id,
            "category": category,
            "material_path": str(material_path),
            "room_image_path": str(room_image_path),
            "room_image_url": room_image_url,
            "room_image_hash": room_image_hash,
            "room_image_reused": room_image_reused,
            "status": "queued",
            "scripts": WORKFLOWS[category],
            "logs": [],
            "started_at": None,
            "finished_at": None,
            "failed_script": None,
            "result_path": None,
            "cloudinary_url": None,
            "upload_error": None,
            "requested_at_monotonic": requested_at_monotonic,
            "elapsed_seconds": None,
        }
    return job_id


def append_job_log(job_id, message):
    with JOB_LOCK:
        job = JOB_STORE[job_id]
        job["logs"].append({"timestamp": utc_now(), "message": message})
        # Avoid unbounded memory growth from long-running model logs.
        job["logs"] = job["logs"][-500:]


def bytes_sha256(payload):
    digest = hashlib.sha256()
    digest.update(payload)
    return digest.hexdigest()


def cloudinary_credentials():
    cloudinary_url = os.getenv("CLOUDINARY_URL")
    if cloudinary_url:
        parsed = urlparse(cloudinary_url)
        if parsed.scheme == "cloudinary" and parsed.username and parsed.password and parsed.hostname:
            return unquote(parsed.hostname), unquote(parsed.username), unquote(parsed.password)

    cloud_name = os.getenv("CLOUDINARY_CLOUD_NAME")
    api_key = os.getenv("CLOUDINARY_API_KEY")
    api_secret = os.getenv("CLOUDINARY_API_SECRET")
    if cloud_name and api_key and api_secret:
        return cloud_name, api_key, api_secret

    raise RuntimeError(
        "Cloudinary is not configured. Set CLOUDINARY_URL or CLOUDINARY_CLOUD_NAME, "
        "CLOUDINARY_API_KEY, and CLOUDINARY_API_SECRET."
    )


def upload_to_cloudinary(image_bytes, filename, category, job_id):
    cloud_name, api_key, api_secret = cloudinary_credentials()
    boundary = f"----roomVisualizer{uuid.uuid4().hex}"
    content_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    public_id = f"room_visualizer/{category}/{job_id}"
    timestamp = int(time.time())
    signature_payload = f"public_id={public_id}&timestamp={timestamp}{api_secret}"
    signature = hashlib.sha1(signature_payload.encode("utf-8")).hexdigest()
    fields = {
        "api_key": api_key,
        "public_id": public_id,
        "signature": signature,
        "timestamp": str(timestamp),
    }
    body_parts = []

    for name, value in fields.items():
        body_parts.extend(
            [
                f"--{boundary}\r\n".encode(),
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode(),
                f"{value}\r\n".encode(),
            ]
        )

    body_parts.extend(
        [
            f"--{boundary}\r\n".encode(),
            (
                "Content-Disposition: form-data; name=\"file\"; "
                f'filename="{filename}"\r\n'
            ).encode(),
            f"Content-Type: {content_type}\r\n\r\n".encode(),
            image_bytes,
            b"\r\n",
            f"--{boundary}--\r\n".encode(),
        ]
    )

    upload_request = Request(
        f"https://api.cloudinary.com/v1_1/{cloud_name}/image/upload",
        data=b"".join(body_parts),
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
        method="POST",
    )
    try:
        with urlopen(upload_request, timeout=60) as response:
            uploaded_asset = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        response_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Cloudinary upload failed: HTTP {exc.code}: {response_body}"
        ) from exc
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(f"Cloudinary upload failed: {exc}") from exc

    secure_url = uploaded_asset.get("secure_url")
    if not secure_url:
        raise RuntimeError("Cloudinary upload did not return secure_url")
    return secure_url


def prepare_cloudinary_image(image_bytes):
    """Return an upload-safe final render without creating a temporary file."""
    if len(image_bytes) <= MAX_CLOUDINARY_IMAGE_BYTES:
        return image_bytes, None, "final.png"

    import cv2

    image = cv2.imdecode(
        __import__("numpy").frombuffer(image_bytes, dtype=__import__("numpy").uint8),
        cv2.IMREAD_COLOR,
    )
    if image is None:
        raise RuntimeError("Could not optimize final render for upload")

    for quality in (92, 88, 84, 80, 75):
        encoded_ok, encoded = cv2.imencode(
            ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality]
        )
        if encoded_ok and len(encoded) <= MAX_CLOUDINARY_IMAGE_BYTES:
            return encoded.tobytes(), quality, "final.jpg"

    raise RuntimeError("Could not reduce final render below Cloudinary's 10 MiB limit")


def run_workflow(job_id):
    WORKFLOW_RUN_LOCK.acquire()
    with JOB_LOCK:
        job = JOB_STORE[job_id]
        job["status"] = "running"
        job["started_at"] = utc_now()
        script_names = list(job["scripts"])
        artifacts = JOB_ARTIFACTS[job_id]

    try:
        with PIPELINE.session(artifacts.room_bytes, artifacts.material_bytes, workspace=artifacts):
            room_image_path = artifacts.add_input("room.png", artifacts.room_bytes)
            material_image_path = artifacts.add_input("material.png", artifacts.material_bytes)
            previous_environment = {
                "ROOM_IMAGE": os.environ.get("ROOM_IMAGE"),
                "MATERIAL_IMAGE": os.environ.get("MATERIAL_IMAGE"),
            }
            os.environ["ROOM_IMAGE"] = str(room_image_path)
            os.environ["MATERIAL_IMAGE"] = str(material_image_path)
            try:
                for script_name in script_names:
                    script_path = BASE_DIR / script_name
                    append_job_log(job_id, f"Starting {script_name} in memory")
                    try:
                        if script_name in {SAM3_ROOM_SCRIPT, SAM3_MATERIAL_SCRIPT}:
                            engine = get_sam3_engine()
                            if script_name == SAM3_ROOM_SCRIPT:
                                PIPELINE.segment_room(
                                    engine, room_image_path, classes=ROOM_CLASSES[job["category"]]
                                )
                            else:
                                PIPELINE.segment_material(
                                    engine,
                                    material_image_path,
                                    BASE_DIR / "output" / "06b_sam3_material_test",
                                )
                        elif script_name == MOGE_SCRIPT:
                            geometry_npz = PIPELINE.geometry(
                                MOGE_WORKER, artifacts.room_bytes,
                                infer=lambda: MOGE_WORKER.estimate(artifacts.room_bytes),
                            )
                            artifacts.write_bytes(
                                BASE_DIR / "output" / "02_moge" / "geometry.npz",
                                geometry_npz,
                            )
                        else:
                            PIPELINE.run_script(script_path, run_name=f"__pipeline_{job_id}__")
                    except Exception:
                        with JOB_LOCK:
                            JOB_STORE[job_id]["failed_script"] = script_name
                        raise
                    append_job_log(job_id, f"Completed {script_name}")

                with JOB_LOCK:
                    job = JOB_STORE[job_id]
                    job["status"] = "uploading"
                    result_path = BASE_DIR / FINAL_OUTPUTS[job["category"]]
                    job["result_path"] = "in-memory final render"

                if not artifacts.exists(result_path):
                    raise FileNotFoundError(f"Final render not produced: {result_path}")
                final_bytes = artifacts.read_bytes(result_path)
                with JOB_LOCK:
                    job["stage_seconds"] = dict(PIPELINE.timings)
                    job["cache_hits"] = list(PIPELINE.cache_hits)
            finally:
                for name, value in previous_environment.items():
                    if value is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = value

        upload_bytes, upload_quality, upload_name = prepare_cloudinary_image(final_bytes)
        if upload_quality is not None:
            append_job_log(
                job_id,
                "Cloudinary upload encoding: "
                f"{len(final_bytes)} -> {len(upload_bytes)} bytes "
                f"(JPEG quality {upload_quality})",
            )
        append_job_log(job_id, "Uploading final render to Cloudinary")
        cloudinary_url = upload_to_cloudinary(
            upload_bytes, upload_name, job["category"], job_id
        )
        completed_at_monotonic = time.monotonic()
        with JOB_LOCK:
            requested_at_monotonic = JOB_STORE[job_id].get("requested_at_monotonic")
            elapsed_seconds = (
                round(completed_at_monotonic - requested_at_monotonic, 2)
                if requested_at_monotonic is not None
                else None
            )
            JOB_STORE[job_id]["cloudinary_url"] = cloudinary_url
            JOB_STORE[job_id]["status"] = "uploaded"
            JOB_STORE[job_id]["elapsed_seconds"] = elapsed_seconds
        print(f"Cloudinary URL for job {job_id}: {cloudinary_url}")
        if elapsed_seconds is not None:
            print(f"Workflow completed for job {job_id} in {elapsed_seconds} seconds")
        append_job_log(job_id, "Cloudinary upload completed")
    except Exception as exc:
        append_job_log(job_id, f"Workflow failed: {exc}")
        with JOB_LOCK:
            JOB_STORE[job_id]["status"] = "failed"
            JOB_STORE[job_id]["upload_error"] = str(exc)
    finally:
        with JOB_LOCK:
            JOB_ARTIFACTS.pop(job_id, None)
            JOB_STORE[job_id]["finished_at"] = utc_now()
        append_job_log(job_id, "In-memory job artifacts released.")
        WORKFLOW_RUN_LOCK.release()


def download_remote_image(image_url, destination_dir, filename_prefix, field_name):
    """Validate and download a remote image to a unique local path."""
    parsed_url = urlparse(image_url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise ValueError(f"{field_name} must be a valid http or https URL")

    destination_dir.mkdir(parents=True, exist_ok=True)
    extension = Path(parsed_url.path).suffix.lower()
    if extension not in {".jpg", ".jpeg", ".png", ".webp"}:
        extension = ".jpg"

    safe_prefix = re.sub(r"[^A-Za-z0-9_-]", "_", str(filename_prefix))
    image_path = destination_dir / f"{safe_prefix}_{uuid.uuid4().hex}{extension}"
    temporary_path = image_path.with_suffix(f"{extension}.part")

    remote_request = Request(image_url, headers={"User-Agent": "room-visualizer/1.0"})
    try:
        with urlopen(remote_request, timeout=20) as response:
            content_type = response.headers.get_content_type()
            if not content_type.startswith("image/"):
                raise ValueError(f"{field_name} did not return an image")

            downloaded_bytes = 0
            with temporary_path.open("wb") as material_file:
                while chunk := response.read(64 * 1024):
                    downloaded_bytes += len(chunk)
                    if downloaded_bytes > MAX_MATERIAL_BYTES:
                        raise ValueError(f"{field_name} image is larger than 20 MB")
                    material_file.write(chunk)
    except (HTTPError, URLError, TimeoutError) as exc:
        temporary_path.unlink(missing_ok=True)
        raise ValueError(f"could not download {field_name}: {exc}") from exc
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    temporary_path.replace(image_path)
    return image_path


def download_material_image(image_url, product_id=None):
    return download_remote_image(
        image_url,
        MATERIALS_DIR,
        product_id or "material",
        "imageUrl",
    )


def download_room_image(room_image_url, product_id=None):
    return download_remote_image(
        room_image_url,
        ROOMS_DIR,
        f"room_{product_id or 'image'}",
        "room_image_url",
    )


def download_input_images(image_url, room_image_url, product_id):
    with ThreadPoolExecutor(max_workers=2) as downloads:
        material = downloads.submit(download_material_image, image_url, product_id)
        room = downloads.submit(download_room_image, room_image_url, product_id)
    try:
        return material.result(), room.result()
    except Exception:
        for completed in (material, room):
            if completed.exception() is None:
                completed.result().unlink(missing_ok=True)
        raise


@APP.route("/visualize", methods=["GET", "POST", "OPTIONS"])
def get_product_id():
    if request.method == "OPTIONS":
        return "", 204

    if request.method == "GET":
        return jsonify({
            "message": (
                "Send a POST request with category, imageUrl, and room_image_url."
            )
        })

    request_started_at_monotonic = time.monotonic()
    data = request.get_json(silent=True) or {}

    product_id = data.get("productId")
    category = normalize_category(data.get("category", ""))
    image_url = data.get("imageUrl")
    room_image_url = (
        data.get("room_image_url")
        or data.get("roomImageUrl")
        or data.get("roomImage")
    )

    wait_for_completion = data.get("wait_for_completion", True)
    if not category or not image_url or not room_image_url:
        print(
            "Rejected /visualize request: category, imageUrl, and room_image_url "
            f"are required (category={category!r}, "
            f"has_imageUrl={bool(image_url)}, "
            f"has_room_image_url={bool(room_image_url)})"
        )
        return jsonify({
            "error": "category, imageUrl, and room_image_url are required"
        }), 400
    if category not in WORKFLOWS:
        print(f"Rejected /visualize request: unsupported category {category!r}")
        return jsonify(
            {
                "error": "unsupported category",
                "supported_categories": list(WORKFLOWS.keys()),
            }
        ), 400

    try:
        material_path, room_image_path = download_input_images(image_url, room_image_url, product_id)
    except ValueError as exc:
        print(f"Rejected /visualize request: image download failed: {exc}")
        return jsonify({"error": str(exc)}), 400

    # Reuse preprocessing by downloaded content, so a changed image at the
    # same URL never inherits another room's masks or geometry.
    room_image_reused = False
    room_image_hash = bytes_sha256(room_image_path.read_bytes())

    job_id = create_job(
        category,
        material_path,
        room_image_path,
        room_image_url,
        room_image_hash,
        room_image_reused,
        requested_at_monotonic=request_started_at_monotonic,
    )
    worker = threading.Thread(target=run_workflow, args=(job_id,), daemon=True)
    worker.start()
    print(
        f"Workflow queued: job={job_id}, category={category}, "
        f"material={material_path}, room={room_image_path}"
    )

    response_data = {
        "message": (
            "material downloaded; previous room reused; workflow started"
            if room_image_reused
            else "material and room images downloaded; workflow started"
        ),
        "job_id": job_id,
        "productId": product_id,
        "category": category,
        "material_path": str(material_path),
        "room_image_path": str(room_image_path),
        "room_image_hash": room_image_hash,
        "room_image_reused": room_image_reused,
        "scripts": WORKFLOWS[category],
    }
    if not wait_for_completion:
        return jsonify(response_data), 202

    deadline = time.monotonic() + VISUALIZE_WAIT_SECONDS
    while time.monotonic() < deadline:
        with JOB_LOCK:
            job = JOB_STORE[job_id]
            status_value = job["status"]
            cloudinary_url = job["cloudinary_url"]
            result_path = job["result_path"]
            upload_error = job["upload_error"]
            elapsed_seconds = job["elapsed_seconds"]
            stage_seconds = dict(job.get("stage_seconds", {}))
            cache_hits = list(job.get("cache_hits", []))

        if status_value == "uploaded":
            response_data.update(
                {
                    "message": "workflow completed",
                    "status": status_value,
                    "result_path": result_path,
                    "cloudinary_url": cloudinary_url,
                    "elapsed_seconds": elapsed_seconds,
                    "stage_seconds": stage_seconds,
                    "cache_hits": cache_hits,
                }
            )
            return jsonify(response_data), 200

        if status_value == "failed":
            response_data.update(
                {
                    "message": "workflow failed",
                    "status": status_value,
                    "error": upload_error,
                }
            )
            return jsonify(response_data), 500

        time.sleep(1)

    response_data.update(
        {
            "message": "workflow is still running; check the status endpoint",
            "status": "running",
            "status_url": f"/status/{job_id}",
        }
    )
    return jsonify(response_data), 202


@APP.route("/status/<job_id>", methods=["GET"])
def job_status(job_id):
    with JOB_LOCK:
        job = JOB_STORE.get(job_id)
        if not job:
            return jsonify({"error": "unknown job_id"}), 404
        return jsonify(job)

if __name__ == "__main__":
    print("Preloading persistent SAM3 model...")
    get_sam3_engine().get_processor()
    print("Persistent SAM3 model ready.")
    print("Preloading persistent MoGe model in .venv...")
    MOGE_WORKER.start()
    print("Persistent MoGe model ready.")
    print(f"Starting Flask on {API_HOST}:{API_PORT}")
    APP.run(host="0.0.0.0", port=API_PORT, debug=False)
