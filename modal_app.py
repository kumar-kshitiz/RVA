import os
import modal

from pipeline_runtime import optimized_pipeline

APP_NAME = "room-visualizer"
MODEL_DIR = "/models"


app = modal.App(APP_NAME)


# ============================================================
# MODAL RESOURCES
# ============================================================

model_volume = modal.Volume.from_name("room-model-cache")

hf_secret = modal.Secret.from_name("huggingface-sam3")

cloudinary_secret = modal.Secret.from_name("room-cloudinary")


# ============================================================
# MODAL IMAGE
# ============================================================

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(
        "git",
        "build-essential",
        "cmake",
        "ninja-build",
        "ffmpeg",
        "libgl1",
        "libglib2.0-0",
    )
    .pip_install(
        "numpy==2.5.2",
        "scipy==1.18.1",
        "pillow==12.3.0",
        "matplotlib==3.11.1",
        "trimesh==5.0.0",
        "opencv-python-headless==5.0.0.93",
        "huggingface_hub==1.28.0",
        "timm==1.0.28",
        "ftfy==6.1.1",
        "iopath==0.1.10",
        "einops==0.8.2",
        "transformers==5.15.1",
        "requests==2.34.2",
        "tqdm==4.70.0",
        "pycocotools==2.0.11",
        "setuptools==80.10.2",
        "psutil==7.2.2",
        "fastapi==0.141.1",
    )
    .run_commands(
        # PyTorch
        (
            "pip install "
            "torch==2.10.0 torchvision==0.25.0 "
            "--index-url https://download.pytorch.org/whl/cu128"
        ),
        # utils3d
        (
            "pip install "
            "'git+https://github.com/EasternJournalist/"
            "utils3d-moge.git"
            "@62f09d58509485564e24d5d9f6aac9ee9ebc0c37'"
        ),
        # pipeline
        (
            "pip install "
            "'git+https://github.com/EasternJournalist/"
            "pipeline.git"
            "@1c511390d90226c00c101f34b84df26a0f8789b4'"
        ),
        # FlexGEMM
        (
            "pip install "
            "'git+https://github.com/JeffreyXiang/"
            "FlexGEMM.git"
            "@b2fadb29d41846c7981ade6801ffc689fae119cf'"
        ),
        # MoGe
        (
            "pip install "
            "'git+https://github.com/microsoft/MoGe.git"
            "@74fbce054ebed49800de42d0ad0e83495065719a' "
            "--no-deps"
        ),
    )
    .env(
        {
            "HF_HOME": MODEL_DIR,
            "HF_HUB_CACHE": f"{MODEL_DIR}/hub",
            "PYTHONPATH": "/root/project",
        }
    )
    # --------------------------------------------------------
    # SAM3 source
    # --------------------------------------------------------
    .add_local_dir(
        "third_party/sam3",
        "/root/project/third_party/sam3",
        copy=True,
    )
    .run_commands(
        ("cd /root/project/third_party/sam3 && " "pip install -e . --no-deps")
    )
    # --------------------------------------------------------
    # Project files
    # --------------------------------------------------------
    .add_local_dir(
        "app",
        "/root/project/app",
        copy=True,
    )
    .add_local_dir(
        "config",
        "/root/project/config",
        copy=True,
    )
    .add_local_dir(
        "scripts",
        "/root/project/scripts",
        copy=True,
    )
    .add_local_file(
        "pipeline_runtime.py",
        "/root/project/pipeline_runtime.py",
        copy=True,
    )
    .add_local_file(
        "in_memory_workspace.py",
        "/root/project/in_memory_workspace.py",
        copy=True,
    )
)

# ============================================================
# CLOUDINARY / HTTP HELPERS
# ============================================================

MAX_REMOTE_IMAGE_BYTES = 20 * 1024 * 1024
MAX_CLOUDINARY_IMAGE_BYTES = 10 * 1024 * 1024


def download_image_bytes(image_url: str, field_name: str) -> bytes:
    """Download an http/https image into memory with a size limit."""
    from urllib.error import HTTPError, URLError
    from urllib.parse import urlparse
    from urllib.request import Request, urlopen

    parsed = urlparse(str(image_url))
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"{field_name} must be a valid http or https URL")

    req = Request(
        image_url,
        headers={"User-Agent": "room-visualizer/1.0"},
    )

    try:
        with urlopen(req, timeout=30) as response:
            content_type = response.headers.get_content_type()
            if not content_type.startswith("image/"):
                raise ValueError(f"{field_name} did not return an image")

            data = bytearray()
            while True:
                chunk = response.read(64 * 1024)
                if not chunk:
                    break
                data.extend(chunk)
                if len(data) > MAX_REMOTE_IMAGE_BYTES:
                    raise ValueError(f"{field_name} image is larger than 20 MB")
            return bytes(data)
    except (HTTPError, URLError, TimeoutError) as exc:
        raise ValueError(f"could not download {field_name}: {exc}") from exc


def cloudinary_credentials():
    from urllib.parse import unquote, urlparse

    cloudinary_url = os.getenv("CLOUDINARY_URL")
    if cloudinary_url:
        parsed = urlparse(cloudinary_url)
        if (
            parsed.scheme == "cloudinary"
            and parsed.username
            and parsed.password
            and parsed.hostname
        ):
            return (
                unquote(parsed.hostname),
                unquote(parsed.username),
                unquote(parsed.password),
            )

    cloud_name = os.getenv("CLOUDINARY_CLOUD_NAME")
    api_key = os.getenv("CLOUDINARY_API_KEY")
    api_secret = os.getenv("CLOUDINARY_API_SECRET")

    if cloud_name and api_key and api_secret:
        return cloud_name, api_key, api_secret

    raise RuntimeError(
        "Cloudinary is not configured. Set CLOUDINARY_URL or "
        "CLOUDINARY_CLOUD_NAME, CLOUDINARY_API_KEY, and CLOUDINARY_API_SECRET."
    )


def prepare_cloudinary_image(image_bytes: bytes):
    """Return upload-safe image bytes and filename."""
    if len(image_bytes) <= MAX_CLOUDINARY_IMAGE_BYTES:
        return image_bytes, None, "final.png"

    import cv2
    import numpy as np

    image = cv2.imdecode(
        np.frombuffer(image_bytes, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )

    if image is None:
        raise RuntimeError("Could not optimize final render for Cloudinary upload")

    for quality in (92, 88, 84, 80, 75):
        ok, encoded = cv2.imencode(
            ".jpg",
            image,
            [cv2.IMWRITE_JPEG_QUALITY, quality],
        )
        if ok and len(encoded) <= MAX_CLOUDINARY_IMAGE_BYTES:
            return encoded.tobytes(), quality, "final.jpg"

    raise RuntimeError(
        "Could not reduce final render below Cloudinary's 10 MiB limit"
    )


def upload_to_cloudinary(
    image_bytes: bytes,
    filename: str,
    category: str,
    job_id: str,
) -> str:
    import hashlib
    import json
    import mimetypes
    import time
    import uuid
    from urllib.error import HTTPError, URLError
    from urllib.request import Request, urlopen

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
                'Content-Disposition: form-data; name="file"; '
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
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )

    try:
        with urlopen(upload_request, timeout=60) as response:
            uploaded_asset = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Cloudinary upload failed: HTTP {exc.code}: {body}"
        ) from exc
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(f"Cloudinary upload failed: {exc}") from exc

    secure_url = uploaded_asset.get("secure_url")
    if not secure_url:
        raise RuntimeError("Cloudinary upload did not return secure_url")

    return secure_url


# ============================================================
# TEST 1
# GPU ENVIRONMENT
# ============================================================


@app.function(
    image=image,
    gpu="T4",
    secrets=[hf_secret],
    volumes={MODEL_DIR: model_volume},
    timeout=600,
)
def test_gpu_environment():
    import torch
    import numpy as np

    print("Torch:", torch.__version__)
    print("NumPy:", np.__version__)
    print("CUDA:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    print("HF_TOKEN available:", bool(os.getenv("HF_TOKEN")))

    import moge

    print("MoGe import: OK")
    print("Modal GPU environment: OK")


# ============================================================
# TEST 2
# MOGE MODEL
# ============================================================


@app.function(
    image=image,
    gpu="T4",
    secrets=[hf_secret],
    volumes={MODEL_DIR: model_volume},
    timeout=900,
)
def test_moge_model():
    import torch

    print("GPU:", torch.cuda.get_device_name(0))

    print("HF_TOKEN available:", bool(os.getenv("HF_TOKEN")))

    print("Loading MoGe...")

    from moge.model import import_model_class_by_version

    MoGeModel = import_model_class_by_version("v2")

    model = MoGeModel.from_pretrained("Ruicheng/moge-2-vitb-normal").to("cuda").eval()

    print("MoGe loaded successfully")

    print(
        "Allocated VRAM:",
        round(
            torch.cuda.memory_allocated() / 1024**3,
            2,
        ),
        "GB",
    )

    print(
        "Reserved VRAM:",
        round(
            torch.cuda.memory_reserved() / 1024**3,
            2,
        ),
        "GB",
    )


# ============================================================
# TEST 3
# SAM3 IMPORT
# ============================================================


@app.function(
    image=image,
    gpu="T4",
    secrets=[hf_secret],
    volumes={MODEL_DIR: model_volume},
    timeout=900,
)
def test_sam3():
    import torch

    print("GPU:", torch.cuda.get_device_name(0))

    print("CUDA:", torch.cuda.is_available())

    print("HF_TOKEN available:", bool(os.getenv("HF_TOKEN")))

    import sam3

    print("SAM3 import: OK")

    from sam3.model_builder import build_sam3_image_model

    print("SAM3 model builder import: OK")
    print("SAM3 environment test: OK")


# ============================================================
# TEST 4
# SAM3 MODEL
# ============================================================


@app.function(
    image=image,
    gpu="T4",
    secrets=[hf_secret],
    volumes={MODEL_DIR: model_volume},
    timeout=1200,
)
def test_sam3_model():
    import torch

    print("GPU:", torch.cuda.get_device_name(0))

    print("CUDA:", torch.cuda.is_available())

    print("HF_TOKEN available:", bool(os.getenv("HF_TOKEN")))

    from sam3.model_builder import build_sam3_image_model

    print("Loading SAM3...")

    model = build_sam3_image_model()

    model = model.to("cuda").eval()

    print("SAM3 loaded successfully")

    print(
        "Allocated VRAM:",
        round(
            torch.cuda.memory_allocated() / 1024**3,
            2,
        ),
        "GB",
    )

    print(
        "Reserved VRAM:",
        round(
            torch.cuda.memory_reserved() / 1024**3,
            2,
        ),
        "GB",
    )


# ============================================================
# TEST 5
# HUGGING FACE TOKEN
# ============================================================


@app.function(
    image=image,
    secrets=[hf_secret],
)
def test_hf_token():
    from huggingface_hub import (
        whoami,
        hf_hub_download,
    )

    token = os.environ["HF_TOKEN"]

    print("Token starts with:", token[:8] + "...")

    print("Token length:", len(token))

    info = whoami(token=token)

    print("HF username:", info["name"])

    print("Testing SAM3 access " "using EXACT Modal token...")

    path = hf_hub_download(
        repo_id="facebook/sam3",
        filename="config.json",
        token=token,
    )

    print("SAM3 ACCESS OK")
    print("Downloaded:", path)


# ============================================================
# TEST 6
# BOTH MODELS
# ============================================================


@app.function(
    image=image,
    gpu="T4",
    secrets=[hf_secret],
    volumes={MODEL_DIR: model_volume},
    timeout=1200,
)
def test_both_models():
    import torch

    print("GPU:", torch.cuda.get_device_name(0))

    # --------------------------------------------------------
    # SAM3
    # --------------------------------------------------------

    from sam3.model_builder import build_sam3_image_model

    print("Loading SAM3...")

    sam3_model = build_sam3_image_model().to("cuda").eval()

    print("SAM3 loaded")

    print(
        "VRAM after SAM3:",
        round(
            torch.cuda.memory_allocated() / 1024**3,
            2,
        ),
        "GB",
    )

    # --------------------------------------------------------
    # MoGe
    # --------------------------------------------------------

    from moge.model import import_model_class_by_version

    print("Loading MoGe...")

    MoGeModel = import_model_class_by_version("v2")

    moge_model = (
        MoGeModel.from_pretrained("Ruicheng/moge-2-vitb-normal").to("cuda").eval()
    )

    print("MoGe loaded")

    print(
        "VRAM after both:",
        round(
            torch.cuda.memory_allocated() / 1024**3,
            2,
        ),
        "GB",
    )

    print(
        "Reserved VRAM:",
        round(
            torch.cuda.memory_reserved() / 1024**3,
            2,
        ),
        "GB",
    )

    print("SAM3 + MoGe loaded " "together successfully")


# ============================================================
# PERSISTENT GPU MODEL CLASS
# ============================================================


@app.cls(
    image=image,
    gpu="T4",
    secrets=[
        hf_secret,
        cloudinary_secret,
    ],
    volumes={MODEL_DIR: model_volume},
    timeout=1200,
)
class RoomModels:

    # ========================================================
    # LOAD MODELS ONCE
    # ========================================================

    @modal.enter()
    def load_models(self):
        import torch

        print("Starting RoomModels container...")

        self.device = "cuda"

        # ----------------------------------------------------
        # SAM3
        # ----------------------------------------------------

        from sam3.model_builder import build_sam3_image_model

        from sam3.model.sam3_image_processor import Sam3Processor

        print("Loading SAM3...")

        self.sam3 = build_sam3_image_model().to(self.device).eval()

        self.sam3_processor = Sam3Processor(self.sam3)

        print("SAM3 loaded")

        # ----------------------------------------------------
        # MoGe
        # ----------------------------------------------------

        from moge.model import import_model_class_by_version

        print("Loading MoGe...")

        MoGeModel = import_model_class_by_version("v2")

        self.moge = (
            MoGeModel.from_pretrained("Ruicheng/moge-2-vitb-normal")
            .to(self.device)
            .eval()
        )

        print("MoGe loaded")

        print(
            "Total allocated VRAM:",
            round(
                torch.cuda.memory_allocated() / 1024**3,
                2,
            ),
            "GB",
        )

        print("RoomModels READY")

    # ========================================================
    # STATUS
    # ========================================================

    @modal.method()
    def status(self):
        import torch

        return {
            "status": "ready",
            "gpu": (torch.cuda.get_device_name(0)),
            "cuda": (torch.cuda.is_available()),
            "vram_allocated_gb": round(
                torch.cuda.memory_allocated() / 1024**3,
                2,
            ),
        }

    # ========================================================
    # REAL ROOM PREPROCESSING
    # ========================================================

    @modal.method()
    def preprocess_room(
        self,
        room_image_bytes: bytes,
        classes=None,
    ):
        import importlib.util
        import uuid
        from pathlib import Path

        base = Path("/root/project")

        job_id = uuid.uuid4().hex

        work_dir = Path("/tmp/room_visualizer") / job_id

        work_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # ----------------------------------------------------
        # WRITE ROOM IMAGE
        # ----------------------------------------------------

        room_path = work_dir / "room.png"

        room_path.write_bytes(room_image_bytes)

        print()
        print("=" * 70)
        print("ROOM PREPROCESSING")
        print("=" * 70)

        print("Job:", job_id)

        print("Room image:", room_path)

        # ----------------------------------------------------
        # SAM3
        # ----------------------------------------------------

        sam_script = base / "scripts" / "sam3_segmentation" / "01_sam3_surfaces.py"

        if not sam_script.is_file():
            raise FileNotFoundError(f"SAM3 script not found: " f"{sam_script}")

        spec = importlib.util.spec_from_file_location(
            "sam3_room_pipeline",
            sam_script,
        )

        if spec is None or spec.loader is None:
            raise RuntimeError("Could not load " "SAM3 segmentation module.")

        sam_module = importlib.util.module_from_spec(spec)

        spec.loader.exec_module(sam_module)

        print()
        print("Running persistent SAM3...")

        sam_result = sam_module.segment_room(
            image_path=room_path,
            classes=classes,
            processor=(self.sam3_processor),
        )

        print("SAM3 preprocessing complete.")

        # ----------------------------------------------------
        # MOGE
        # ----------------------------------------------------

        from scripts.moge_room_depth.moge_persistent_worker import (
            run_geometry,
        )

        print()
        print("Running persistent MoGe...")

        geometry_npz = run_geometry(
            self.moge,
            room_image_bytes,
        )

        # ----------------------------------------------------
        # WRITE MOGE OUTPUT
        # ----------------------------------------------------

        geometry_path = base / "output" / "02_moge" / "geometry.npz"

        geometry_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        geometry_path.write_bytes(geometry_npz)

        print("MoGe geometry saved:", geometry_path)

        print()
        print("Room preprocessing complete.")

        return {
            "job_id": job_id,
            "sam3": sam_result,
            "geometry_path": str(geometry_path),
            "geometry_bytes": len(geometry_npz),
        }

    @modal.method()
    @optimized_pipeline
    def process_wallpaper(
        self,
        room_image_bytes: bytes,
        material_image_bytes: bytes,
    ):
        import importlib.util
        import os
        import runpy
        import uuid
        from pathlib import Path

        base = Path("/root/project")

        job_id = uuid.uuid4().hex

        work_dir = self._pipeline.input_dir
        work_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        room_path = work_dir / "room.png"
        material_path = work_dir / "material.png"

        # --------------------------------------------------------
        # SAVE INPUTS
        # --------------------------------------------------------

        room_path.write_bytes(room_image_bytes)
        material_path.write_bytes(material_image_bytes)

        # IMPORTANT DEBUG / VALIDATION
        room_path = room_path.resolve()
        material_path = material_path.resolve()

        print()
        print("=" * 70)
        print("WALLPAPER PIPELINE")
        print("=" * 70)

        print("Job:", job_id)

        print("Room path:", room_path)
        print("Room exists:", room_path.exists())
        print(
            "Room size:",
            room_path.stat().st_size if room_path.exists() else -1,
        )

        print("Material path:", material_path)
        print("Material exists:", material_path.exists())
        print(
            "Material size:",
            material_path.stat().st_size if material_path.exists() else -1,
        )

        if not room_path.is_file():
            raise RuntimeError(
                f"Room image disappeared after writing: {room_path}"
            )

        if not material_path.is_file():
            raise RuntimeError(
                f"Material image disappeared after writing: {material_path}"
            )

        # --------------------------------------------------------
        # REQUEST ENVIRONMENT
        # --------------------------------------------------------

        old_room = os.environ.get("ROOM_IMAGE")
        old_material = os.environ.get("MATERIAL_IMAGE")

        os.environ["ROOM_IMAGE"] = str(room_path)
        os.environ["MATERIAL_IMAGE"] = str(material_path)

        try:
            # ====================================================
            # SAM3
            # ====================================================

            sam_script = (
                base
                / "scripts"
                / "sam3_segmentation"
                / "01_sam3_surfaces.py"
            )

            print("SAM script:", sam_script)
            print("SAM script exists:", sam_script.is_file())

            if not sam_script.is_file():
                raise FileNotFoundError(
                    f"SAM3 script not found: {sam_script}"
                )

            spec = importlib.util.spec_from_file_location(
                f"sam3_wall_{job_id}",
                sam_script,
            )

            if spec is None or spec.loader is None:
                raise RuntimeError(
                    f"Could not import SAM3 module: {sam_script}"
                )

            sam_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(sam_module)

            print()
            print("Passing room to SAM3:")
            print("  path:", room_path)
            print("  exists:", room_path.exists())
            print("  type:", type(room_path))

            sam_result = self._pipeline.segment_room(sam_module,
                image_path=str(room_path),
                classes=["wall"],
                processor=self.sam3_processor,
            )

            print("SAM3 wall segmentation complete.")

            # ====================================================
            # MOGE
            # ====================================================

            from scripts.moge_room_depth.moge_persistent_worker import (
                run_geometry,
            )

            print()
            print("Running MoGe...")

            geometry_npz = self._pipeline.geometry(
                self.moge,
                room_image_bytes,
            )

            geometry_path = (
                base
                / "output"
                / "02_moge"
                / "geometry.npz"
            )

            geometry_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            geometry_path.write_bytes(
                geometry_npz
            )

            print(
                "MoGe geometry saved:",
                geometry_path,
            )

            # ====================================================
            # WALLPAPER
            # ====================================================

            wallpaper_script = (
                base
                / "scripts"
                / "wallpaper"
                / "04b_wallpaper_whole_wall_repeat.py"
            )

            if not wallpaper_script.is_file():
                raise FileNotFoundError(
                    f"Wallpaper script not found: {wallpaper_script}"
                )

            print()
            print("Running wallpaper renderer...")

            self._pipeline.run_script(
                str(wallpaper_script),
                run_name=f"__wallpaper_{job_id}__",
            )

            # ====================================================
            # OUTPUT
            # ====================================================

            final_path = (
                base
                / "output"
                / "04b_wallpaper_whole_wall"
                / "01_walls_wallpaper.png"
            )

            if not final_path.is_file():
                raise FileNotFoundError(
                    f"Wallpaper output not produced: {final_path}"
                )

            final_bytes = final_path.read_bytes()

            print()
            print("Wallpaper render complete.")
            print("Final output:", final_path)
            print("Final bytes:", len(final_bytes))

            # ====================================================
            # CLOUDINARY UPLOAD
            # ====================================================

            upload_bytes, upload_quality, upload_name = prepare_cloudinary_image(
                final_bytes
            )

            if upload_quality is not None:
                print(
                    "Cloudinary encoding:",
                    len(final_bytes),
                    "->",
                    len(upload_bytes),
                    f"bytes (JPEG quality {upload_quality})",
                )

            print("Uploading wallpaper render to Cloudinary...")

            cloudinary_url = upload_to_cloudinary(
                upload_bytes,
                upload_name,
                "wallpaper",
                job_id,
            )

            print("Cloudinary upload complete:", cloudinary_url)

            return {
                "job_id": job_id,
                "status": "completed",
                "category": "wallpaper",
                "sam3": sam_result,
                "geometry_bytes": len(geometry_npz),
                "final_path": str(final_path),
                "final_size_bytes": len(final_bytes),
                "upload_size_bytes": len(upload_bytes),
                "upload_quality": upload_quality,
                "cloudinary_url": cloudinary_url,
            }

        finally:
            if old_room is None:
                os.environ.pop("ROOM_IMAGE", None)
            else:
                os.environ["ROOM_IMAGE"] = old_room

            if old_material is None:
                os.environ.pop("MATERIAL_IMAGE", None)
            else:
                os.environ["MATERIAL_IMAGE"] = old_material

    @modal.method()
    @optimized_pipeline
    def process_upholstery(
        self,
        room_image_bytes: bytes,
        material_image_bytes: bytes,
    ):
        import importlib.util
        import io
        import os
        import runpy
        import time
        import uuid
        from pathlib import Path

        import numpy as np

        started = time.perf_counter()

        base = Path("/root/project")
        job_id = uuid.uuid4().hex

        work_dir = self._pipeline.input_dir

        work_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        room_path = (
            work_dir
            / "room.png"
        )

        material_path = (
            work_dir
            / "material.png"
        )

        room_path.write_bytes(
            room_image_bytes
        )

        material_path.write_bytes(
            material_image_bytes
        )

        room_path = room_path.resolve()
        material_path = material_path.resolve()

        print()
        print("=" * 70)
        print("UPHOLSTERY PIPELINE")
        print("=" * 70)

        print("Job:", job_id)
        print("Room:", room_path)
        print("Material:", material_path)

        if not room_path.is_file():
            raise RuntimeError(
                f"Room image not found after writing: {room_path}"
            )

        if not material_path.is_file():
            raise RuntimeError(
                f"Material image not found after writing: {material_path}"
            )

        old_room = os.environ.get(
            "ROOM_IMAGE"
        )

        old_material = os.environ.get(
            "MATERIAL_IMAGE"
        )

        os.environ[
            "ROOM_IMAGE"
        ] = str(room_path)

        os.environ[
            "MATERIAL_IMAGE"
        ] = str(material_path)

        try:

            # ====================================================
            # SAM3 - SOFA ONLY
            # ====================================================

            sam_script = (
                base
                / "scripts"
                / "sam3_segmentation"
                / "01_sam3_surfaces.py"
            )

            if not sam_script.is_file():
                raise FileNotFoundError(
                    f"SAM3 script not found: {sam_script}"
                )

            spec = (
                importlib.util
                .spec_from_file_location(
                    f"sam3_sofa_{job_id}",
                    sam_script,
                )
            )

            if (
                spec is None
                or spec.loader is None
            ):
                raise RuntimeError(
                    "Could not import SAM3 segmentation module."
                )

            sam_module = (
                importlib.util
                .module_from_spec(spec)
            )

            spec.loader.exec_module(
                sam_module
            )

            print()
            print(
                "Running SAM3 for sofa only..."
            )

            sam_result = (
                self._pipeline.segment_room(sam_module,
                    image_path=str(
                        room_path
                    ),
                    classes=[
                        "sofa"
                    ],
                    processor=(
                        self.sam3_processor
                    ),
                )
            )

            print(
                "SAM3 sofa segmentation complete."
            )

            # ====================================================
            # VERIFY SOFA MASK
            # ====================================================

            sofa_dir = (
                base
                / "output"
                / "01_sam3"
                / "sofa"
            )

            sofa_instances = sorted(
                sofa_dir.glob(
                    "instance_*.png"
                )
            )

            if not sofa_instances:
                raise RuntimeError(
                    "SAM3 did not produce any sofa instance masks."
                )

            print(
                "Sofa instances:",
                len(sofa_instances),
            )

            # ====================================================
            # MOGE
            # ====================================================

            from scripts.moge_room_depth.moge_persistent_worker import (
                run_geometry,
            )

            print()
            print("Running MoGe...")

            geometry_npz = (
                self._pipeline.geometry(
                    self.moge,
                    room_image_bytes,
                )
            )

            # ====================================================
            # VERIFY NORMALS
            # ====================================================

            with np.load(
                io.BytesIO(
                    geometry_npz
                )
            ) as geometry_test:

                keys = list(
                    geometry_test.files
                )

            print(
                "MoGe geometry keys:",
                keys,
            )

            if "normals" not in keys:
                raise RuntimeError(
                    "MoGe did not return normals. "
                    "Upholstery rendering requires normals "
                    "for triplanar texture projection."
                )

            geometry_path = (
                base
                / "output"
                / "02_moge"
                / "geometry.npz"
            )

            geometry_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            geometry_path.write_bytes(
                geometry_npz
            )

            print(
                "MoGe geometry saved:",
                geometry_path,
            )

            # ====================================================
            # UPHOLSTERY RENDER
            # ====================================================

            upholstery_script = (
                base
                / "scripts"
                / "upholstery"
                / "04c_sofa_material.py"
            )

            if not upholstery_script.is_file():
                raise FileNotFoundError(
                    f"Upholstery script not found: "
                    f"{upholstery_script}"
                )

            print()
            print(
                "Running upholstery renderer..."
            )

            self._pipeline.run_script(
                str(
                    upholstery_script
                ),
                run_name=(
                    f"__upholstery_"
                    f"{job_id}__"
                ),
            )

            # ====================================================
            # FINAL OUTPUT
            # ====================================================

            final_path = (
                base
                / "output"
                / "04c_sofa_material"
                / "sofa_material.jpg"
            )

            if not final_path.is_file():
                raise FileNotFoundError(
                    f"Upholstery output not produced: "
                    f"{final_path}"
                )

            final_bytes = (
                final_path.read_bytes()
            )

            print()
            print(
                "Upholstery render complete."
            )

            print(
                "Final output:",
                final_path,
            )

            print(
                "Final size:",
                len(final_bytes),
                "bytes",
            )

            # ====================================================
            # CLOUDINARY
            # ====================================================

            upload_bytes, (
                upload_quality
            ), upload_name = (
                prepare_cloudinary_image(
                    final_bytes
                )
            )

            print()
            print(
                "Uploading upholstery "
                "result to Cloudinary..."
            )

            cloudinary_url = (
                upload_to_cloudinary(
                    upload_bytes,
                    upload_name,
                    "upholstery",
                    job_id,
                )
            )

            elapsed = round(
                time.perf_counter()
                - started,
                2,
            )

            print()
            print(
                "Cloudinary URL:",
                cloudinary_url,
            )

            print(
                "Total upholstery time:",
                elapsed,
                "seconds",
            )

            return {
                "job_id": job_id,
                "status": "completed",
                "category": "upholstery",
                "sam3": sam_result,
                "sofa_instances": len(
                    sofa_instances
                ),
                "geometry_bytes": len(
                    geometry_npz
                ),
                "geometry_has_normals": True,
                "final_path": str(
                    final_path
                ),
                "final_size_bytes": len(
                    final_bytes
                ),
                "upload_size_bytes": len(
                    upload_bytes
                ),
                "upload_quality": (
                    upload_quality
                ),
                "cloudinary_url": (
                    cloudinary_url
                ),
                "elapsed_seconds": (
                    elapsed
                ),
            }

        finally:

            if old_room is None:
                os.environ.pop(
                    "ROOM_IMAGE",
                    None,
                )
            else:
                os.environ[
                    "ROOM_IMAGE"
                ] = old_room

            if old_material is None:
                os.environ.pop(
                    "MATERIAL_IMAGE",
                    None,
                )
            else:
                os.environ[
                    "MATERIAL_IMAGE"
                ] = old_material

    @modal.method()
    @optimized_pipeline
    def process_curtains(
        self,
        room_image_bytes: bytes,
        material_image_bytes: bytes,
    ):
        import importlib.util
        import os
        import runpy
        import time
        import uuid
        from pathlib import Path

        started = time.perf_counter()

        base = Path("/root/project")
        job_id = uuid.uuid4().hex

        work_dir = self._pipeline.input_dir

        work_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        room_path = (
            work_dir
            / "room.png"
        )

        material_path = (
            work_dir
            / "material.png"
        )

        room_path.write_bytes(
            room_image_bytes
        )

        material_path.write_bytes(
            material_image_bytes
        )

        room_path = room_path.resolve()
        material_path = material_path.resolve()

        print()
        print("=" * 70)
        print("CURTAINS PIPELINE")
        print("=" * 70)

        print("Job:", job_id)
        print("Room:", room_path)
        print("Material:", material_path)

        if not room_path.is_file():
            raise RuntimeError(
                f"Room image not found after writing: {room_path}"
            )

        if not material_path.is_file():
            raise RuntimeError(
                f"Curtain material not found after writing: {material_path}"
            )

        old_room = os.environ.get(
            "ROOM_IMAGE"
        )

        old_material = os.environ.get(
            "MATERIAL_IMAGE"
        )

        os.environ[
            "ROOM_IMAGE"
        ] = str(room_path)

        os.environ[
            "MATERIAL_IMAGE"
        ] = str(material_path)

        try:

            # ====================================================
            # SAM3 - WINDOW ONLY
            # ====================================================

            sam_script = (
                base
                / "scripts"
                / "sam3_segmentation"
                / "01_sam3_surfaces.py"
            )

            if not sam_script.is_file():
                raise FileNotFoundError(
                    f"SAM3 script not found: {sam_script}"
                )

            spec = (
                importlib.util
                .spec_from_file_location(
                    f"sam3_window_{job_id}",
                    sam_script,
                )
            )

            if (
                spec is None
                or spec.loader is None
            ):
                raise RuntimeError(
                    "Could not import SAM3 segmentation module."
                )

            sam_module = (
                importlib.util
                .module_from_spec(spec)
            )

            spec.loader.exec_module(
                sam_module
            )

            print()
            print(
                "Running SAM3 for window only..."
            )

            sam_result = (
                self._pipeline.segment_room(sam_module,
                    image_path=str(
                        room_path
                    ),
                    classes=[
                        "window"
                    ],
                    processor=(
                        self.sam3_processor
                    ),
                )
            )

            print(
                "SAM3 window segmentation complete."
            )

            # ====================================================
            # VERIFY WINDOW MASKS
            # ====================================================

            window_dir = (
                base
                / "output"
                / "01_sam3"
                / "window"
            )

            window_instances = sorted(
                window_dir.glob(
                    "instance_*.png"
                )
            )

            if not window_instances:
                raise RuntimeError(
                    "SAM3 did not produce any window instance masks."
                )

            print(
                "Window instances:",
                len(window_instances),
            )

            # ====================================================
            # CURTAIN RENDERER
            # ====================================================

            curtain_script = (
                base
                / "scripts"
                / "curtains"
                / "04e_curtains_material.py"
            )

            if not curtain_script.is_file():
                raise FileNotFoundError(
                    f"Curtain script not found: "
                    f"{curtain_script}"
                )

            print()
            print(
                "Running curtain renderer..."
            )

            self._pipeline.run_script(
                str(
                    curtain_script
                ),
                run_name=(
                    f"__curtains_"
                    f"{job_id}__"
                ),
            )

            # ====================================================
            # FINAL OUTPUT
            # ====================================================

            final_path = (
                base
                / "output"
                / "04h_window_curtains_natural"
                / "window_curtains.png"
            )

            if not final_path.is_file():
                raise FileNotFoundError(
                    f"Curtain output not produced: "
                    f"{final_path}"
                )

            final_bytes = (
                final_path.read_bytes()
            )

            print()
            print(
                "Curtain render complete."
            )

            print(
                "Final output:",
                final_path,
            )

            print(
                "Final size:",
                len(final_bytes),
                "bytes",
            )

            # ====================================================
            # CLOUDINARY
            # ====================================================

            (
                upload_bytes,
                upload_quality,
                upload_name,
            ) = prepare_cloudinary_image(
                final_bytes
            )

            print()
            print(
                "Uploading curtain result to Cloudinary..."
            )

            cloudinary_url = (
                upload_to_cloudinary(
                    upload_bytes,
                    upload_name,
                    "curtains",
                    job_id,
                )
            )

            elapsed = round(
                time.perf_counter()
                - started,
                2,
            )

            print()
            print(
                "Cloudinary URL:",
                cloudinary_url,
            )

            print(
                "Total curtain time:",
                elapsed,
                "seconds",
            )

            return {
                "job_id": job_id,
                "status": "completed",
                "category": "curtains",
                "sam3": sam_result,
                "window_instances": len(
                    window_instances
                ),
                "final_path": str(
                    final_path
                ),
                "final_size_bytes": len(
                    final_bytes
                ),
                "upload_size_bytes": len(
                    upload_bytes
                ),
                "upload_quality": (
                    upload_quality
                ),
                "cloudinary_url": (
                    cloudinary_url
                ),
                "elapsed_seconds": (
                    elapsed
                ),
            }

        finally:

            if old_room is None:
                os.environ.pop(
                    "ROOM_IMAGE",
                    None,
                )
            else:
                os.environ[
                    "ROOM_IMAGE"
                ] = old_room

            if old_material is None:
                os.environ.pop(
                    "MATERIAL_IMAGE",
                    None,
                )
            else:
                os.environ[
                    "MATERIAL_IMAGE"
                ] = old_material

    @modal.method()
    @optimized_pipeline
    def process_carpet(
        self,
        room_image_bytes: bytes,
        material_image_bytes: bytes,
    ):
        import importlib.util
        import os
        import runpy
        import shutil
        import time
        import uuid
        from pathlib import Path

        started = time.perf_counter()

        base = Path("/root/project")
        job_id = uuid.uuid4().hex

        work_dir = self._pipeline.input_dir

        work_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        room_path = (
            work_dir
            / "room.png"
        )

        material_path = (
            work_dir
            / "material.png"
        )

        room_path.write_bytes(
            room_image_bytes
        )

        material_path.write_bytes(
            material_image_bytes
        )

        room_path = room_path.resolve()
        material_path = material_path.resolve()

        print()
        print("=" * 70)
        print("CARPET PIPELINE")
        print("=" * 70)

        print("Job:", job_id)
        print("Room:", room_path)
        print("Material:", material_path)

        if not room_path.is_file():
            raise RuntimeError(
                f"Room image not found after writing: "
                f"{room_path}"
            )

        if not material_path.is_file():
            raise RuntimeError(
                f"Carpet material not found after writing: "
                f"{material_path}"
            )

        # ====================================================
        # REMOVE OLD OUTPUTS FOR THIS WORKFLOW
        # ====================================================

        for path in [
            base / "output" / "01_sam3" / "floor",
            base / "output" / "01_sam3" / "carpet",
            base / "output" / "01_sam3" / "sofa",
            base / "output" / "03_floor_plane",
            base / "output" / "04d_carpet_material",
        ]:
            if path.exists():
                shutil.rmtree(
                    path,
                    ignore_errors=True,
                )

        old_room = os.environ.get(
            "ROOM_IMAGE"
        )

        old_material = os.environ.get(
            "MATERIAL_IMAGE"
        )

        os.environ[
            "ROOM_IMAGE"
        ] = str(room_path)

        os.environ[
            "MATERIAL_IMAGE"
        ] = str(material_path)

        try:

            # ====================================================
            # SAM3
            # FLOOR + CARPET + SOFA
            # ====================================================

            sam_script = (
                base
                / "scripts"
                / "sam3_segmentation"
                / "01_sam3_surfaces.py"
            )

            if not sam_script.is_file():
                raise FileNotFoundError(
                    f"SAM3 script not found: "
                    f"{sam_script}"
                )

            spec = (
                importlib.util
                .spec_from_file_location(
                    f"sam3_carpet_{job_id}",
                    sam_script,
                )
            )

            if (
                spec is None
                or spec.loader is None
            ):
                raise RuntimeError(
                    "Could not import SAM3 "
                    "segmentation module."
                )

            sam_module = (
                importlib.util
                .module_from_spec(spec)
            )

            spec.loader.exec_module(
                sam_module
            )

            print()
            print(
                "Running SAM3 for "
                "floor + carpet + sofa..."
            )

            sam_result = (
                self._pipeline.segment_room(sam_module,
                    image_path=str(
                        room_path
                    ),
                    classes=[
                        "floor",
                        "carpet",
                        "sofa",
                    ],
                    processor=(
                        self.sam3_processor
                    ),
                )
            )

            print(
                "SAM3 carpet preprocessing complete."
            )

            # ====================================================
            # VERIFY REQUIRED MASKS
            # ====================================================

            floor_mask = (
                base
                / "output"
                / "01_sam3"
                / "floor"
                / "union.png"
            )

            carpet_mask = (
                base
                / "output"
                / "01_sam3"
                / "carpet"
                / "union.png"
            )

            if not floor_mask.is_file():
                raise RuntimeError(
                    "SAM3 did not produce "
                    "the required floor mask."
                )

            if not carpet_mask.is_file():
                raise RuntimeError(
                    "SAM3 did not produce "
                    "the required carpet mask."
                )

            print(
                "Floor mask:",
                floor_mask,
            )

            print(
                "Carpet mask:",
                carpet_mask,
            )

            # ====================================================
            # MOGE
            # ====================================================

            from scripts.moge_room_depth.moge_persistent_worker import (
                run_geometry,
            )

            print()
            print("Running MoGe...")

            geometry_npz = (
                self._pipeline.geometry(
                    self.moge,
                    room_image_bytes,
                )
            )

            geometry_path = (
                base
                / "output"
                / "02_moge"
                / "geometry.npz"
            )

            geometry_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            geometry_path.write_bytes(
                geometry_npz
            )

            print(
                "MoGe geometry saved:",
                geometry_path,
            )

            # ====================================================
            # FLOOR PLANE
            # ====================================================

            floor_plane_script = (
                base
                / "scripts"
                / "flooring"
                / "03_floor_plane.py"
            )

            if not floor_plane_script.is_file():
                raise FileNotFoundError(
                    f"Floor-plane script not found: "
                    f"{floor_plane_script}"
                )

            print()
            print(
                "Calculating floor plane..."
            )

            self._pipeline.run_script(
                str(
                    floor_plane_script
                ),
                run_name=(
                    f"__floor_plane_"
                    f"{job_id}__"
                ),
            )

            floor_plane_path = (
                base
                / "output"
                / "03_floor_plane"
                / "floor_plane.json"
            )

            if not floor_plane_path.is_file():
                raise RuntimeError(
                    "Floor-plane stage did not "
                    "produce floor_plane.json."
                )

            print(
                "Floor plane ready:",
                floor_plane_path,
            )

            # ====================================================
            # CARPET RENDERER
            # ====================================================

            carpet_script = (
                base
                / "scripts"
                / "carpet"
                / "04d_carpet_material.py"
            )

            if not carpet_script.is_file():
                raise FileNotFoundError(
                    f"Carpet script not found: "
                    f"{carpet_script}"
                )

            print()
            print(
                "Running carpet renderer..."
            )

            self._pipeline.run_script(
                str(
                    carpet_script
                ),
                run_name=(
                    f"__carpet_"
                    f"{job_id}__"
                ),
            )

            # ====================================================
            # FINAL OUTPUT
            # ====================================================

            final_path = (
                base
                / "output"
                / "04d_carpet_material"
                / "carpet_material.jpg"
            )

            if not final_path.is_file():
                raise FileNotFoundError(
                    f"Carpet output not produced: "
                    f"{final_path}"
                )

            final_bytes = (
                final_path.read_bytes()
            )

            print()
            print(
                "Carpet render complete."
            )

            print(
                "Final output:",
                final_path,
            )

            print(
                "Final size:",
                len(final_bytes),
                "bytes",
            )

            # ====================================================
            # CLOUDINARY
            # ====================================================

            (
                upload_bytes,
                upload_quality,
                upload_name,
            ) = prepare_cloudinary_image(
                final_bytes
            )

            print()
            print(
                "Uploading carpet result "
                "to Cloudinary..."
            )

            cloudinary_url = (
                upload_to_cloudinary(
                    upload_bytes,
                    upload_name,
                    "carpet",
                    job_id,
                )
            )

            elapsed = round(
                time.perf_counter()
                - started,
                2,
            )

            print()
            print(
                "Cloudinary URL:",
                cloudinary_url,
            )

            print(
                "Total carpet time:",
                elapsed,
                "seconds",
            )

            return {
                "job_id": job_id,
                "status": "completed",
                "category": "carpet",
                "sam3": sam_result,
                "geometry_bytes": len(
                    geometry_npz
                ),
                "floor_plane_path": str(
                    floor_plane_path
                ),
                "final_path": str(
                    final_path
                ),
                "final_size_bytes": len(
                    final_bytes
                ),
                "upload_size_bytes": len(
                    upload_bytes
                ),
                "upload_quality": (
                    upload_quality
                ),
                "cloudinary_url": (
                    cloudinary_url
                ),
                "elapsed_seconds": (
                    elapsed
                ),
            }

        finally:

            if old_room is None:
                os.environ.pop(
                    "ROOM_IMAGE",
                    None,
                )
            else:
                os.environ[
                    "ROOM_IMAGE"
                ] = old_room

            if old_material is None:
                os.environ.pop(
                    "MATERIAL_IMAGE",
                    None,
                )
            else:
                os.environ[
                    "MATERIAL_IMAGE"
                ] = old_material

    @modal.method()
    @optimized_pipeline
    def process_window_blind(
        self,
        room_image_bytes: bytes,
        material_image_bytes: bytes,
    ):
        import importlib.util
        import os
        import runpy
        import shutil
        import time
        import uuid
        from pathlib import Path

        started = time.perf_counter()

        base = Path("/root/project")
        job_id = uuid.uuid4().hex

        work_dir = self._pipeline.input_dir

        work_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        room_path = (
            work_dir
            / "room.png"
        )

        material_path = (
            work_dir
            / "blind_material.png"
        )

        room_path.write_bytes(
            room_image_bytes
        )

        material_path.write_bytes(
            material_image_bytes
        )

        room_path = room_path.resolve()
        material_path = material_path.resolve()

        print()
        print("=" * 70)
        print("WINDOW BLIND PIPELINE")
        print("=" * 70)

        print("Job:", job_id)
        print("Room:", room_path)
        print("Blind material:", material_path)

        if not room_path.is_file():
            raise RuntimeError(
                f"Room image not found: {room_path}"
            )

        if not material_path.is_file():
            raise RuntimeError(
                f"Blind material not found: {material_path}"
            )

        # ====================================================
        # CLEAN OLD REQUEST OUTPUTS
        # ====================================================

        paths_to_clean = [
            base / "output" / "01_sam3" / "window",
            base / "output" / "01_sam3" / "curtain",
            base / "output" / "window_blinds" / "01_pattern",
            base / "output" / "window_blinds" / "02_room_mapping",
        ]

        for path in paths_to_clean:
            if path.exists():
                shutil.rmtree(
                    path,
                    ignore_errors=True,
                )

        old_room = os.environ.get(
            "ROOM_IMAGE"
        )

        old_material = os.environ.get(
            "MATERIAL_IMAGE"
        )

        os.environ[
            "ROOM_IMAGE"
        ] = str(room_path)

        os.environ[
            "MATERIAL_IMAGE"
        ] = str(material_path)

        try:

            # ====================================================
            # SAM3
            # ====================================================

            sam_script = (
                base
                / "scripts"
                / "sam3_segmentation"
                / "01_sam3_surfaces.py"
            )

            spec = (
                importlib.util
                .spec_from_file_location(
                    f"sam3_blinds_{job_id}",
                    sam_script,
                )
            )

            if (
                spec is None
                or spec.loader is None
            ):
                raise RuntimeError(
                    "Could not load SAM3 segmentation module."
                )

            sam_module = (
                importlib.util
                .module_from_spec(spec)
            )

            spec.loader.exec_module(
                sam_module
            )

            print()
            print(
                "Running SAM3 for window + curtain + plant..."
            )

            sam_result = (
                self._pipeline.segment_room(sam_module,
                    image_path=str(
                        room_path
                    ),
                    classes=[
                        "window",
                        "curtain",
                        "plant",
                    ],
                    processor=(
                        self.sam3_processor
                    ),
                )
            )

            window_union = (
                base
                / "output"
                / "01_sam3"
                / "window"
                / "union.png"
            )

            if not window_union.is_file():
                raise RuntimeError(
                    "SAM3 did not produce "
                    "output/01_sam3/window/union.png"
                )

            print(
                "Window mask ready:",
                window_union,
            )

            # ====================================================
            # MOGE
            # ====================================================

            from scripts.moge_room_depth.moge_persistent_worker import (
                run_geometry,
            )

            print()
            print("Running MoGe...")

            geometry_npz = (
                self._pipeline.geometry(
                    self.moge,
                    room_image_bytes,
                )
            )

            geometry_path = (
                base
                / "output"
                / "02_moge"
                / "geometry.npz"
            )

            geometry_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            geometry_path.write_bytes(
                geometry_npz
            )

            print(
                "MoGe geometry saved:",
                geometry_path,
            )

            # ====================================================
            # STAGE 1
            # CREATE MASTER BLIND PATTERN
            # ====================================================

            pattern_script = (
                base
                / "scripts"
                / "window_blinds"
                / "create_blind_patterns.py"
            )

            if not pattern_script.is_file():
                raise FileNotFoundError(
                    f"Blind pattern script not found: "
                    f"{pattern_script}"
                )

            print()
            print(
                "Creating master blind pattern..."
            )

            self._pipeline.run_script(
                str(pattern_script),
                run_name=(
                    f"__blind_pattern_{job_id}__"
                ),
            )

            master_blind = (
                base
                / "output"
                / "window_blinds"
                / "01_pattern"
                / "02_master_blind_rgba.png"
            )

            if not master_blind.is_file():
                raise RuntimeError(
                    "Blind pattern builder did not "
                    "produce 02_master_blind_rgba.png"
                )

            print(
                "Master blind:",
                master_blind,
            )

            # ====================================================
            # STAGE 2
            # MAP BLIND TO ROOM
            # ====================================================

            #
            # IMPORTANT:
            # use the exact filename present in your project.
            #
            mapping_script = (
                base
                / "scripts"
                / "window_blinds"
                / "02_apply_blind_to_room_v2.py"
            )

            # Support your alternate filename too.
            if not mapping_script.is_file():
                mapping_script = (
                    base
                    / "scripts"
                    / "window_blinds"
                    / "02_apply_blind_to_room.py"
                )

            if not mapping_script.is_file():
                raise FileNotFoundError(
                    "Could not find either:\n"
                    "02_apply_blind_to_room_v2.py\n"
                    "or\n"
                    "02_apply_blind_to_room.py"
                )

            print()
            print(
                "Running blind room mapping:"
            )

            print(
                mapping_script,
            )

            self._pipeline.run_script(
                str(mapping_script),
                run_name=(
                    f"__blind_mapping_{job_id}__"
                ),
            )

            # ====================================================
            # FINAL RESULT
            # ====================================================

            final_path = (
                base
                / "output"
                / "window_blinds"
                / "02_room_mapping"
                / "00_final_room_with_blinds.png"
            )

            if not final_path.is_file():
                raise RuntimeError(
                    "Window blind renderer did not "
                    "produce the expected final image:\n"
                    f"{final_path}"
                )

            final_bytes = (
                final_path.read_bytes()
            )

            print()
            print(
                "Window blind rendering complete."
            )

            print(
                "Final:",
                final_path,
            )

            print(
                "Final bytes:",
                len(final_bytes),
            )

            # ====================================================
            # CLOUDINARY
            # ====================================================

            (
                upload_bytes,
                upload_quality,
                upload_name,
            ) = prepare_cloudinary_image(
                final_bytes
            )

            print()
            print(
                "Uploading blind render to Cloudinary..."
            )

            cloudinary_url = (
                upload_to_cloudinary(
                    upload_bytes,
                    upload_name,
                    "window_blind",
                    job_id,
                )
            )

            elapsed = round(
                time.perf_counter()
                - started,
                2,
            )

            print()
            print(
                "Cloudinary URL:",
                cloudinary_url,
            )

            print(
                "Total window blind time:",
                elapsed,
                "seconds",
            )

            return {
                "job_id": job_id,
                "status": "completed",
                "category": "window_blind",

                "sam3": sam_result,

                "geometry_bytes": len(
                    geometry_npz
                ),

                "master_blind_path": str(
                    master_blind
                ),

                "final_path": str(
                    final_path
                ),

                "final_size_bytes": len(
                    final_bytes
                ),

                "upload_size_bytes": len(
                    upload_bytes
                ),

                "upload_quality": (
                    upload_quality
                ),

                "cloudinary_url": (
                    cloudinary_url
                ),

                "elapsed_seconds": (
                    elapsed
                ),
            }

        finally:

            if old_room is None:
                os.environ.pop(
                    "ROOM_IMAGE",
                    None,
                )
            else:
                os.environ[
                    "ROOM_IMAGE"
                ] = old_room

            if old_material is None:
                os.environ.pop(
                    "MATERIAL_IMAGE",
                    None,
                )
            else:
                os.environ[
                    "MATERIAL_IMAGE"
                ] = old_material

    @modal.method()
    @optimized_pipeline
    def process_flooring(
        self,
        room_image_bytes: bytes,
        material_image_bytes: bytes,
    ):
        import importlib.util
        import os
        import runpy
        import shutil
        import time
        import uuid
        from pathlib import Path

        started = time.perf_counter()

        base = Path("/root/project")
        job_id = uuid.uuid4().hex

        work_dir = self._pipeline.input_dir

        work_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        room_path = (
            work_dir
            / "room.png"
        )

        material_path = (
            work_dir
            / "floor_material.png"
        )

        room_path.write_bytes(
            room_image_bytes
        )

        material_path.write_bytes(
            material_image_bytes
        )

        room_path = room_path.resolve()
        material_path = material_path.resolve()

        print()
        print("=" * 74)
        print("FULL FLOORING PIPELINE")
        print("=" * 74)

        print("Job:", job_id)
        print("Room:", room_path)
        print("Floor material:", material_path)

        if not room_path.is_file():
            raise RuntimeError(
                f"Room image not found: "
                f"{room_path}"
            )

        if not material_path.is_file():
            raise RuntimeError(
                f"Floor material not found: "
                f"{material_path}"
            )

        # ====================================================
        # CLEAN OLD PIPELINE OUTPUTS
        # ====================================================

        outputs_to_clean = [
            base / "output" / "01_sam3" / "floor",
            base / "output" / "01_sam3" / "carpet",
            base / "output" / "01_sam3" / "sofa",

            base / "output" / "02_moge",
            base / "output" / "03_floor_plane",

            base / "output" / "06b_sam3_material_test",
            base / "output" / "06d_sam3_primary_pieces",
            base / "output" / "07_flooring_layout_v2",
            base / "output" / "08_sam3_textured_flooring_v2",
            base / "output" / "09_room_floor_render",
        ]

        for path in outputs_to_clean:
            if path.exists():
                shutil.rmtree(
                    path,
                    ignore_errors=True,
                )

        old_room = os.environ.get(
            "ROOM_IMAGE"
        )

        old_material = os.environ.get(
            "MATERIAL_IMAGE"
        )

        os.environ[
            "ROOM_IMAGE"
        ] = str(room_path)

        os.environ[
            "MATERIAL_IMAGE"
        ] = str(material_path)

        try:

            # ====================================================
            # LOAD SAM3 ENGINE
            # ====================================================

            sam_script = (
                base
                / "scripts"
                / "sam3_segmentation"
                / "01_sam3_surfaces.py"
            )

            if not sam_script.is_file():
                raise FileNotFoundError(
                    f"SAM3 engine not found: "
                    f"{sam_script}"
                )

            spec = (
                importlib.util
                .spec_from_file_location(
                    f"sam3_flooring_{job_id}",
                    sam_script,
                )
            )

            if (
                spec is None
                or spec.loader is None
            ):
                raise RuntimeError(
                    "Could not import SAM3 engine."
                )

            sam_module = (
                importlib.util
                .module_from_spec(spec)
            )

            spec.loader.exec_module(
                sam_module
            )

            # ====================================================
            # STEP 1
            # ROOM SAM3
            # ====================================================

            print()
            print(
                "[1/7] SAM3 room segmentation..."
            )

            room_sam_result = (
                self._pipeline.segment_room(sam_module,
                    image_path=str(
                        room_path
                    ),
                    classes=[
                        "floor",
                        "carpet",
                        "sofa",
                    ],
                    processor=(
                        self.sam3_processor
                    ),
                )
            )

            floor_union = (
                base
                / "output"
                / "01_sam3"
                / "floor"
                / "union.png"
            )

            if not floor_union.is_file():
                raise RuntimeError(
                    "SAM3 did not produce "
                    "floor/union.png"
                )

            print(
                "Floor mask ready:",
                floor_union,
            )

            # ====================================================
            # STEP 2
            # MOGE
            # ====================================================

            from scripts.moge_room_depth.moge_persistent_worker import (
                run_geometry,
            )

            print()
            print(
                "[2/7] MoGe room geometry..."
            )

            geometry_npz = (
                self._pipeline.geometry(
                    self.moge,
                    room_image_bytes,
                )
            )

            geometry_path = (
                base
                / "output"
                / "02_moge"
                / "geometry.npz"
            )

            geometry_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            geometry_path.write_bytes(
                geometry_npz
            )

            print(
                "Geometry ready:",
                geometry_path,
            )

            # ====================================================
            # STEP 3
            # FLOOR PLANE
            # ====================================================

            print()
            print(
                "[3/7] Floor-plane calculation..."
            )

            floor_plane_script = (
                base
                / "scripts"
                / "flooring"
                / "03_floor_plane.py"
            )

            if not floor_plane_script.is_file():
                raise FileNotFoundError(
                    f"Missing floor-plane script: "
                    f"{floor_plane_script}"
                )

            self._pipeline.run_script(
                str(
                    floor_plane_script
                ),
                run_name=(
                    f"__floor_plane_"
                    f"{job_id}__"
                ),
            )

            floor_plane_json = (
                base
                / "output"
                / "03_floor_plane"
                / "floor_plane.json"
            )

            clean_floor_mask = (
                base
                / "output"
                / "03_floor_plane"
                / "clean_floor_mask.png"
            )

            if not floor_plane_json.is_file():
                raise RuntimeError(
                    "floor_plane.json was not created."
                )

            if not clean_floor_mask.is_file():
                raise RuntimeError(
                    "clean_floor_mask.png "
                    "was not created."
                )

            print(
                "Floor plane ready:",
                floor_plane_json,
            )

            # ====================================================
            # STEP 4
            # SAM3 MATERIAL SEGMENTATION
            # ====================================================

            print()
            print(
                "[4/7] SAM3 flooring material segmentation..."
            )

            material_output_dir = (
                base
                / "output"
                / "06b_sam3_material_test"
            )

            material_output_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            material_sam_result = (
                self._pipeline.segment_material(sam_module,
                    image_path=str(
                        material_path
                    ),
                    output_dir=(
                        material_output_dir
                    ),
                    processor=(
                        self.sam3_processor
                    ),
                )
            )

            summary_path = (
                material_output_dir
                / "summary.json"
            )

            if not summary_path.is_file():
                raise RuntimeError(
                    "SAM3 material segmentation "
                    "did not produce summary.json"
                )

            print(
                "Material segmentation ready:",
                summary_path,
            )

            # ====================================================
            # STEP 5
            # PRIMARY PIECE EXTRACTION
            # ====================================================

            print()
            print(
                "[5/7] Extracting SAM3 flooring pieces..."
            )

            piece_script = (
                base
                / "scripts"
                / "flooring"
                / "06d_sam3_primary_piece_extractor.py"
            )

            if not piece_script.is_file():
                raise FileNotFoundError(
                    f"Missing 06d script: "
                    f"{piece_script}"
                )

            self._pipeline.run_script(
                str(piece_script),
                run_name=(
                    f"__floor_piece_"
                    f"{job_id}__"
                ),
            )

            piece_layout = (
                base
                / "output"
                / "06d_sam3_primary_pieces"
                / "piece_layout.json"
            )

            if not piece_layout.is_file():
                raise RuntimeError(
                    "06d did not produce "
                    "piece_layout.json"
                )

            print(
                "Piece layout ready:",
                piece_layout,
            )

            # ====================================================
            # STEP 6
            # FLOORING INSTALLER LAYOUT
            # ====================================================

            print()
            print(
                "[6/7] Building installer flooring layout..."
            )

            layout_script = (
                base
                / "scripts"
                / "flooring"
                / "07_flooring_layout_engine_v2.py"
            )

            if not layout_script.is_file():
                raise FileNotFoundError(
                    f"Missing Phase 07 script: "
                    f"{layout_script}"
                )

            self._pipeline.run_script(
                str(layout_script),
                run_name=(
                    f"__floor_layout_"
                    f"{job_id}__"
                ),
            )

            flooring_layout = (
                base
                / "output"
                / "07_flooring_layout_v2"
                / "flooring_layout.json"
            )

            if not flooring_layout.is_file():
                raise RuntimeError(
                    "Phase 07 did not produce "
                    "flooring_layout.json"
                )

            print(
                "Flooring layout ready:",
                flooring_layout,
            )

            # ====================================================
            # STEP 7A
            # MAP REAL PIECES TO LAYOUT
            # ====================================================

            print()
            print(
                "[7/7] Creating textured tile..."
            )

            texture_script = (
                base
                / "scripts"
                / "flooring"
                / "08_map_sam3_pieces_to_layout.py"
            )

            if not texture_script.is_file():
                raise FileNotFoundError(
                    f"Missing Phase 08 script: "
                    f"{texture_script}"
                )

            self._pipeline.run_script(
                str(texture_script),
                run_name=(
                    f"__floor_texture_"
                    f"{job_id}__"
                ),
            )

            textured_tile = (
                base
                / "output"
                / "08_sam3_textured_flooring_v2"
                / "01_textured_tile.png"
            )

            if not textured_tile.is_file():
                raise RuntimeError(
                    "Phase 08 did not produce "
                    "01_textured_tile.png"
                )

            print(
                "Textured tile ready:",
                textured_tile,
            )

            # ====================================================
            # STEP 7B
            # MAP TILE ONTO ROOM FLOOR
            # ====================================================

            print()
            print(
                "Rendering flooring into room..."
            )

            render_script = (
                base
                / "scripts"
                / "flooring"
                / "09_render_textured_floor_in_room.py"
            )

            if not render_script.is_file():
                raise FileNotFoundError(
                    f"Missing Phase 09 script: "
                    f"{render_script}"
                )

            self._pipeline.run_script(
                str(render_script),
                run_name=(
                    f"__floor_render_"
                    f"{job_id}__"
                ),
            )

            final_path = (
                base
                / "output"
                / "09_room_floor_render"
                / "01_room_floor_render.png"
            )

            if not final_path.is_file():
                raise RuntimeError(
                    "Phase 09 did not produce "
                    "01_room_floor_render.png"
                )

            final_bytes = (
                final_path.read_bytes()
            )

            print()
            print(
                "Flooring render complete."
            )

            print(
                "Final:",
                final_path,
            )

            print(
                "Final bytes:",
                len(final_bytes),
            )

            # ====================================================
            # CLOUDINARY
            # ====================================================

            (
                upload_bytes,
                upload_quality,
                upload_name,
            ) = prepare_cloudinary_image(
                final_bytes
            )

            print()
            print(
                "Uploading flooring result "
                "to Cloudinary..."
            )

            cloudinary_url = (
                upload_to_cloudinary(
                    upload_bytes,
                    upload_name,
                    "flooring",
                    job_id,
                )
            )

            elapsed = round(
                time.perf_counter()
                - started,
                2,
            )

            print()
            print(
                "Cloudinary URL:",
                cloudinary_url,
            )

            print(
                "Total flooring time:",
                elapsed,
                "seconds",
            )

            return {
                "job_id": job_id,
                "status": "completed",
                "category": "flooring",

                "room_sam3": (
                    room_sam_result
                ),

                "material_sam3": (
                    material_sam_result
                ),

                "geometry_bytes": len(
                    geometry_npz
                ),

                "floor_plane_path": str(
                    floor_plane_json
                ),

                "piece_layout_path": str(
                    piece_layout
                ),

                "flooring_layout_path": str(
                    flooring_layout
                ),

                "textured_tile_path": str(
                    textured_tile
                ),

                "final_path": str(
                    final_path
                ),

                "final_size_bytes": len(
                    final_bytes
                ),

                "upload_size_bytes": len(
                    upload_bytes
                ),

                "upload_quality": (
                    upload_quality
                ),

                "cloudinary_url": (
                    cloudinary_url
                ),

                "elapsed_seconds": (
                    elapsed
                ),
            }

        finally:

            if old_room is None:
                os.environ.pop(
                    "ROOM_IMAGE",
                    None,
                )
            else:
                os.environ[
                    "ROOM_IMAGE"
                ] = old_room

            if old_material is None:
                os.environ.pop(
                    "MATERIAL_IMAGE",
                    None,
                )
            else:
                os.environ[
                    "MATERIAL_IMAGE"
                ] = old_material
# ============================================================
# LOCAL TEST
# STATUS
# ============================================================


@app.local_entrypoint()
def test_pipeline():
    result = RoomModels().status.remote()

    print(result)


# ============================================================
# PROJECT FILE TEST
# ============================================================


@app.function(
    image=image,
    secrets=[
        hf_secret,
        cloudinary_secret,
    ],
)
def test_project_files():
    from pathlib import Path

    base = Path("/root/project")

    paths = [
        base / "app",
        base / "config",
        base / "scripts",
        base / "in_memory_workspace.py",
        (base / "scripts" / "sam3_segmentation" / "01_sam3_surfaces.py"),
        (base / "scripts" / "moge_room_depth" / "02_moge_geometry.py"),
        (base / "scripts" / "moge_room_depth" / "moge_persistent_worker.py"),
    ]

    print("Checking project files...\n")

    for path in paths:
        print(
            "OK" if path.exists() else "MISSING",
            path,
        )

    print()
    print("Environment:")

    print(
        "HF_TOKEN:",
        bool(os.getenv("HF_TOKEN")),
    )

    print(
        "CLOUDINARY_CLOUD_NAME:",
        bool(os.getenv("CLOUDINARY_CLOUD_NAME")),
    )

    print(
        "CLOUDINARY_API_KEY:",
        bool(os.getenv("CLOUDINARY_API_KEY")),
    )

    print(
        "CLOUDINARY_API_SECRET:",
        bool(os.getenv("CLOUDINARY_API_SECRET")),
    )


# ============================================================
# REAL ROOM TEST
# ============================================================


@app.local_entrypoint()
def test_real_room(
    image_path: str,
):
    from pathlib import Path

    image_file = Path(image_path)

    if not image_file.is_file():
        raise FileNotFoundError(f"Room image does not exist: " f"{image_file}")

    print("Reading room image:", image_file)

    room_bytes = image_file.read_bytes()

    print("Image bytes:", len(room_bytes))

    result = RoomModels().preprocess_room.remote(
        room_bytes,
        [
            "wall",
        ],
    )

    print()
    print("=" * 70)
    print("RESULT")
    print("=" * 70)
    print(result)


@app.local_entrypoint()
def test_wallpaper(
    room_image_path: str,
    material_image_path: str,
):
    from pathlib import Path

    room_file = Path(room_image_path)

    material_file = Path(material_image_path)

    if not room_file.is_file():
        raise FileNotFoundError(f"Room image not found: " f"{room_file}")

    if not material_file.is_file():
        raise FileNotFoundError(f"Material image not found: " f"{material_file}")

    result = RoomModels().process_wallpaper.remote(
        room_file.read_bytes(),
        material_file.read_bytes(),
    )

    print(result)

# ============================================================
# PUBLIC /VISUALIZE WEB ENDPOINT
# ============================================================

@app.function(
    image=image,
    timeout=1800,
)
@modal.fastapi_endpoint(
    method="POST",
    label="visualize",
)
def visualize(data: dict):
    return _visualize(data)


def _visualize(data: dict):
    from fastapi import HTTPException

    product_id = data.get("productId")

    normalized = "_".join(
        str(
            data.get("category", "")
        )
        .strip()
        .lower()
        .split()
    )

    image_url = data.get("imageUrl")

    room_image_url = (
        data.get("room_image_url")
        or data.get("roomImageUrl")
        or data.get("roomImage")
    )

    # --------------------------------------------------------
    # NORMALIZE CATEGORY NAMES
    # --------------------------------------------------------

    aliases = {
        "wallpapers": "wallpaper",
        "wall_paper": "wallpaper",

        "upholstery": "upholstery",
        "sofa": "upholstery",
        "sofa_material": "upholstery",

        "curtain": "curtains",
        "curtains": "curtains",

        "carpet": "carpet_&_rugs",
        "rug": "carpet_&_rugs",
        "carpet_and_rugs": "carpet_&_rugs",

        "window_blind": "window_blind",
        "window_blinds": "window_blind",
        "blind": "window_blind",
        "blinds": "window_blind",

        "floor": "flooring",
        "flooring": "flooring",
    }

    category = aliases.get(
        normalized,
        normalized,
    )

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    if (
        not category
        or not image_url
        or not room_image_url
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                "category, imageUrl, and "
                "room_image_url are required"
            ),
        )

    supported_categories = [
        "wallpaper",
        "upholstery",
        "curtains",
        "carpet_&_rugs",
        "window_blind",
        "flooring",
    ]

    if category not in supported_categories:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "unsupported category",
                "received_category": category,
                "supported_categories": (
                    supported_categories
                ),
            },
        )

    try:

        # --------------------------------------------------------
        # DOWNLOAD INPUT IMAGES
        # --------------------------------------------------------

        from concurrent.futures import ThreadPoolExecutor
        import time

        request_started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=2) as downloads:
            material_future = downloads.submit(download_image_bytes, image_url, "imageUrl")
            room_future = downloads.submit(download_image_bytes, room_image_url, "room_image_url")
            material_bytes = material_future.result()
            room_bytes = room_future.result()
        download_seconds = time.perf_counter() - request_started

        # --------------------------------------------------------
        # ROUTE TO CORRECT PIPELINE
        # --------------------------------------------------------

        models = RoomModels()

        if category == "wallpaper":

            result = (
                models
                .process_wallpaper
                .remote(
                    room_bytes,
                    material_bytes,
                )
            )

        elif category == "upholstery":

            result = (
                models
                .process_upholstery
                .remote(
                    room_bytes,
                    material_bytes,
                )
            )

        elif category == "curtains":

            result = (
                models
                .process_curtains
                .remote(
                    room_bytes,
                    material_bytes,
                )
            )

        elif category == "carpet_&_rugs":

            result = (
                models
                .process_carpet
                .remote(
                    room_bytes,
                    material_bytes,
                )
            )

        elif category == "window_blind":

            result = (
                models
                .process_window_blind
                .remote(
                    room_bytes,
                    material_bytes,
                )
            )

        elif category == "flooring":

            result = (
                models
                .process_flooring
                .remote(
                    room_bytes,
                    material_bytes,
                )
            )

        else:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unsupported category: "
                    f"{category}"
                ),
            )

        # --------------------------------------------------------
        # RESPONSE
        # --------------------------------------------------------

        return {
            "stage_seconds": {"download": round(download_seconds, 4), **result.get("stage_seconds", {})},
            "cache_hits": result.get("cache_hits", []),
            "total_seconds": round(time.perf_counter() - request_started, 3),
            "message": "workflow completed",
            "status": result.get(
                "status",
                "completed",
            ),
            "job_id": result.get(
                "job_id"
            ),
            "productId": product_id,
            "category": category,
            "cloudinary_url": (
                result.get(
                    "cloudinary_url"
                )
            ),
            "final_size_bytes": (
                result.get(
                    "final_size_bytes"
                )
            ),
            "upload_size_bytes": (
                result.get(
                    "upload_size_bytes"
                )
            ),
            "upload_quality": (
                result.get(
                    "upload_quality"
                )
            ),
            "elapsed_seconds": (
                result.get(
                    "elapsed_seconds"
                )
            ),
        }

    except HTTPException:
        raise

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc),
        ) from exc

@app.function(
    image=image,
    gpu="T4",
    secrets=[hf_secret],
    volumes={MODEL_DIR: model_volume},
)

def test_moge_production():
    import sys
    import os
    import moge

    print("MoGe module:", moge)
    print("MoGe file:", getattr(moge, "__file__", None))

    from moge.model import import_model_class_by_version

    MoGeModel = import_model_class_by_version("v2")

    print("MoGe import: OK")
    print("MoGeModel:", MoGeModel)

    print(
        "/root/project/third_party/MoGe exists:",
        os.path.exists("/root/project/third_party/MoGe"),
    )

    print("Python:", sys.executable)


@app.local_entrypoint()
def test_upholstery(
    room_image_path: str,
    material_image_path: str,
):
    from pathlib import Path

    room_file = Path(
        room_image_path
    )

    material_file = Path(
        material_image_path
    )

    if not room_file.is_file():
        raise FileNotFoundError(
            f"Room image not found: "
            f"{room_file}"
        )

    if not material_file.is_file():
        raise FileNotFoundError(
            f"Material image not found: "
            f"{material_file}"
        )

    print(
        "Room:",
        room_file,
    )

    print(
        "Material:",
        material_file,
    )

    result = (
        RoomModels()
        .process_upholstery
        .remote(
            room_file.read_bytes(),
            material_file.read_bytes(),
        )
    )

    print()
    print("=" * 70)
    print("UPHOLSTERY RESULT")
    print("=" * 70)

    print(result)


@app.local_entrypoint()
def test_curtains(
    room_image_path: str,
    material_image_path: str,
):
    from pathlib import Path

    room_file = Path(
        room_image_path
    )

    material_file = Path(
        material_image_path
    )

    if not room_file.is_file():
        raise FileNotFoundError(
            f"Room image not found: "
            f"{room_file}"
        )

    if not material_file.is_file():
        raise FileNotFoundError(
            f"Curtain material not found: "
            f"{material_file}"
        )

    print(
        "Room:",
        room_file,
    )

    print(
        "Curtain material:",
        material_file,
    )

    result = (
        RoomModels()
        .process_curtains
        .remote(
            room_file.read_bytes(),
            material_file.read_bytes(),
        )
    )

    print()
    print("=" * 70)
    print("CURTAINS RESULT")
    print("=" * 70)

    print(result)


@app.local_entrypoint()
def test_carpet(
    room_image_path: str,
    material_image_path: str,
):
    from pathlib import Path

    room_file = Path(
        room_image_path
    )

    material_file = Path(
        material_image_path
    )

    if not room_file.is_file():
        raise FileNotFoundError(
            f"Room image not found: "
            f"{room_file}"
        )

    if not material_file.is_file():
        raise FileNotFoundError(
            f"Carpet material not found: "
            f"{material_file}"
        )

    print(
        "Room:",
        room_file,
    )

    print(
        "Carpet material:",
        material_file,
    )

    result = (
        RoomModels()
        .process_carpet
        .remote(
            room_file.read_bytes(),
            material_file.read_bytes(),
        )
    )

    print()
    print("=" * 70)
    print("CARPET RESULT")
    print("=" * 70)

    print(result)


@app.local_entrypoint()
def test_window_blind(
    room_image_path: str,
    material_image_path: str,
):
    from pathlib import Path

    room_file = Path(
        room_image_path
    )

    material_file = Path(
        material_image_path
    )

    if not room_file.is_file():
        raise FileNotFoundError(
            f"Room image not found: "
            f"{room_file}"
        )

    if not material_file.is_file():
        raise FileNotFoundError(
            f"Blind material not found: "
            f"{material_file}"
        )

    print(
        "Room:",
        room_file,
    )

    print(
        "Blind material:",
        material_file,
    )

    result = (
        RoomModels()
        .process_window_blind
        .remote(
            room_file.read_bytes(),
            material_file.read_bytes(),
        )
    )

    print()
    print("=" * 70)
    print("WINDOW BLIND RESULT")
    print("=" * 70)

    print(result)


@app.local_entrypoint()
def test_flooring(
    room_image_path: str,
    material_image_path: str,
):
    from pathlib import Path

    room_file = Path(
        room_image_path
    )

    material_file = Path(
        material_image_path
    )

    if not room_file.is_file():
        raise FileNotFoundError(
            f"Room image not found: "
            f"{room_file}"
        )

    if not material_file.is_file():
        raise FileNotFoundError(
            f"Floor material not found: "
            f"{material_file}"
        )

    print(
        "Room:",
        room_file,
    )

    print(
        "Floor material:",
        material_file,
    )

    result = (
        RoomModels()
        .process_flooring
        .remote(
            room_file.read_bytes(),
            material_file.read_bytes(),
        )
    )

    print()
    print("=" * 74)
    print("FLOORING RESULT")
    print("=" * 74)

    print(result)


# Short HTTP requests keep the studio responsive during long GPU runs.
@app.function(image=image, timeout=1800)
def render_job(data: dict):
    try:
        return _visualize(data)
    except Exception:
        import logging
        logging.exception("Studio render failed")
        return {"status": "failed", "error": "This room could not be rendered. Try a clear photo with the selected surface visible."}


@app.function(image=image)
@modal.fastapi_endpoint(method="POST", label="visualize-start")
def visualize_start(data: dict):
    from fastapi import HTTPException
    if not all(data.get(key) for key in ("category", "imageUrl", "room_image_url")):
        raise HTTPException(400, "category, imageUrl and room_image_url are required")
    call = render_job.spawn(data)
    return {"call_id": call.object_id, "status": "queued"}


@app.function(image=image)
@modal.fastapi_endpoint(method="GET", label="visualize-status")
def visualize_status(call_id: str):
    import re
    from fastapi import HTTPException
    from fastapi.responses import JSONResponse
    if not re.fullmatch(r"fc-[A-Za-z0-9_-]{1,150}", call_id):
        raise HTTPException(400, "Invalid call ID")
    try:
        return modal.FunctionCall.from_id(call_id).get(timeout=0)
    except TimeoutError:
        return JSONResponse({"status": "running", "call_id": call_id}, status_code=202)
    except Exception:
        return JSONResponse({"status": "failed", "error": "The render is unavailable or has expired. Please try again."}, status_code=200)
