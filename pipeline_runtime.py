"""Quality-preserving reuse for serialized room visualization workers.

Only preprocessing is cached, keyed by input content and pipeline settings.
Renderers still run at their original resolution and search budgets. Cache
entries live on the worker CPU, have a byte limit, and disappear on restart.
"""

from collections import OrderedDict
from contextlib import contextmanager
from functools import wraps
import ast
import hashlib
import os
from pathlib import Path
import runpy
import threading
import tempfile
import time

# The scripts and workspace temporarily alter process-global state.
# Do not run multiple renders concurrently inside one Python process.
PIPELINE_LOCK = threading.RLock()

ROOM_CLASSES = {
    "wallpaper": ("wall",),
    "upholstery": ("sofa",),
    "curtains": ("window",),
    "carpet": ("floor", "carpet", "sofa"),
    "flooring": ("floor", "carpet", "sofa"),
    "window_blind": ("window", "curtain", "plant"),
}

# All dependencies of these stages are either the room or material. Final
# compositors are deliberately excluded. Blind patterns can use an external
# tape image and are excluded to avoid reusing a stale auxiliary asset.
CACHEABLE_SCRIPTS = {
    "03_floor_plane.py": ("room", "03_floor_plane"),
    "06d_sam3_primary_piece_extractor.py": ("material", "06d_sam3_primary_pieces"),
    "07_flooring_layout_engine_v2.py": ("material", "07_flooring_layout_v2"),
    "08_map_sam3_pieces_to_layout.py": ("material", "08_sam3_textured_flooring_v2"),
}


def payload_size(value):
    if isinstance(value, dict):
        return sum(payload_size(v) for v in value.values())
    if isinstance(value, bytes):
        return len(value)
    return value.nbytes


class ArtifactCache:
    def __init__(self, max_bytes):
        self.max_bytes = max(0, max_bytes)
        self.size_bytes = 0
        self.entries = OrderedDict()

    def get(self, key):
        entry = self.entries.get(key)
        if entry is None:
            return None
        self.entries.move_to_end(key)
        return entry[0]

    def put(self, key, value):
        size = payload_size(value)
        previous = self.entries.pop(key, None)
        if previous is not None:
            self.size_bytes -= previous[1]
        if size > self.max_bytes or self.max_bytes == 0:
            return
        while self.entries and (self.size_bytes + size > self.max_bytes or len(self.entries) >= 128):
            _, (_, evicted_size) = self.entries.popitem(last=False)
            self.size_bytes -= evicted_size
        self.entries[key] = (value, size)
        self.size_bytes += size


class PipelineRuntime:
    def __init__(self, root, cache_bytes=None):
        self.root = Path(root).resolve()
        if cache_bytes is None:
            cache_bytes = int(os.getenv("PIPELINE_CACHE_MB", "512")) * 1024**2
        self.cache = ArtifactCache(cache_bytes)
        self.workspace = None

    @contextmanager
    def session(self, room_bytes, material_bytes, workspace=None):
        from in_memory_workspace import InMemoryWorkspace

        with PIPELINE_LOCK:
            # File content invalidation also supports local development without
            # a process restart. Environment contains render configuration;
            # request-specific paths must not invalidate content-based reuse.
            digest = hashlib.sha256()
            for directory in ("scripts", "config"):
                for path in sorted((self.root / directory).rglob("*.py")):
                    digest.update(str(path.relative_to(self.root)).encode())
                    digest.update(path.read_bytes())
            settings = sorted((key, value) for key, value in os.environ.items()
                              if key not in {"ROOM_IMAGE", "MATERIAL_IMAGE"})
            digest.update(repr(settings).encode())
            self.version = digest.digest()
            self.identities = {
                "room": hashlib.sha256(room_bytes).digest(),
                "material": hashlib.sha256(material_bytes).digest(),
            }
            self.timings = {}
            self.cache_hits = []
            self.workspace = workspace or InMemoryWorkspace(self.root)
            previous_debug = os.environ.get("PIPELINE_SAVE_DEBUG")
            os.environ.setdefault("PIPELINE_SAVE_DEBUG", "0")
            try:
                with self.workspace:
                    yield self
            finally:
                self.workspace = None
                if previous_debug is None:
                    os.environ.pop("PIPELINE_SAVE_DEBUG", None)

    def _snapshot(self, directory):
        directory = Path(directory)
        return {path: data for path, data in self.workspace.files.items()
                if directory in path.parents}

    def _restore(self, directory, artifacts):
        # Remove old instances too: a room with fewer objects must not inherit
        # masks from the previous stage or request.
        for path in list(self.workspace.files):
            if directory in path.parents:
                del self.workspace.files[path]
        self.workspace.files.update(artifacts)

    def segment_room(self, engine, image_path, classes=None, processor=None):
        if self.workspace is None:
            return engine.segment_room(image_path, classes=classes, processor=processor)
        started = time.perf_counter()
        classes = list(dict.fromkeys(classes or engine.get_requested_classes()))
        missing = []
        keys = {}
        for name in classes:
            key = (self.version, "sam3", self.identities["room"], name, id(processor))
            keys[name] = key
            cached = self.cache.get(key)
            directory = engine.OUTPUT_DIR / name
            if cached is None:
                missing.append(name)
            else:
                self._restore(directory, cached)
                self.cache_hits.append(f"sam3:{name}")
        if missing:
            # Encode once for all missing prompts, preserving every requested
            # prompt, threshold and per-instance mask from the original path.
            engine.segment_room(image_path, classes=missing, processor=processor)
            for name in missing:
                self.cache.put(keys[name], self._snapshot(engine.OUTPUT_DIR / name))
        self.timings["sam3_room"] = round(time.perf_counter() - started, 4)
        return {"cached": not missing, "classes": classes,
                "output_dir": str(engine.OUTPUT_DIR), "seconds": self.timings["sam3_room"]}

    def geometry(self, model, image_bytes, infer=None):
        if infer is None:
            from scripts.moge_room_depth.moge_persistent_worker import run_geometry
            infer = lambda: run_geometry(model, image_bytes)
        started = time.perf_counter()
        key = (self.version, "moge", self.identities["room"], id(model))
        payload = self.cache.get(key)
        if payload is None:
            payload = infer()
            self.cache.put(key, payload)
        else:
            self.cache_hits.append("moge")
        self.timings["moge"] = round(time.perf_counter() - started, 4)
        return payload

    def segment_material(self, engine, image_path, output_dir=None, processor=None):
        directory = Path(output_dir or self.root / "output/06b_sam3_material_test")
        key = (self.version, "sam3_material", self.identities["material"], id(processor))
        started = time.perf_counter()
        cached = self.cache.get(key)
        if cached is None:
            # 06d reads exactly one named prompt. The other four original
            # prompts produced diagnostics only, never pieces used to render.
            # Read the selector rather than duplicating a mutable setting.
            extractor = self.root / "scripts/flooring/06d_sam3_primary_piece_extractor.py"
            selected = None
            for node in ast.parse(extractor.read_text()).body:
                if isinstance(node, ast.Assign) and any(
                    isinstance(target, ast.Name) and target.id == "BEST_PROMPT_TEXT"
                    for target in node.targets
                ):
                    selected = ast.literal_eval(node.value)
                    break
            if not isinstance(selected, str) or not selected:
                raise RuntimeError("Flooring extractor has no literal BEST_PROMPT_TEXT")
            result = engine.segment_material(
                image_path, output_dir=directory, processor=processor, prompts=[selected]
            )
            self.cache.put(key, self._snapshot(directory))
        else:
            import json
            self._restore(directory, cached)
            result = json.loads((directory / "summary.json").read_text())
            self.cache_hits.append("sam3_material")
        self.timings["sam3_material"] = round(time.perf_counter() - started, 4)
        return result

    def run_script(self, path, run_name=None):
        path = Path(path)
        stage = CACHEABLE_SCRIPTS.get(path.name)
        started = time.perf_counter()
        if stage:
            identity, output = stage
            key = (self.version, path.name, self.identities[identity])
            directory = self.root / "output" / output
            cached = self.cache.get(key)
            if cached is not None:
                self._restore(directory, cached)
                self.cache_hits.append(path.name)
                self.timings[path.name] = round(time.perf_counter() - started, 4)
                return
        runpy.run_path(str(path), run_name=run_name)
        if stage:
            self.cache.put(key, self._snapshot(directory))
        self.timings[path.name] = round(time.perf_counter() - started, 4)


def optimized_pipeline(function):
    """Retain the category's validation, rendering and upload response."""
    @wraps(function)
    def wrapped(self, room_image_bytes, material_image_bytes):
        if not hasattr(self, "_pipeline"):
            self._pipeline = PipelineRuntime("/root/project")
        started = time.perf_counter()
        with self._pipeline.session(room_image_bytes, material_image_bytes):
            with tempfile.TemporaryDirectory(prefix="room_visualizer_") as input_directory:
                self._pipeline.input_dir = Path(input_directory)
                result = function(self, room_image_bytes, material_image_bytes)
                result["stage_seconds"] = dict(self._pipeline.timings)
                result["cache_hits"] = list(self._pipeline.cache_hits)
        result["elapsed_seconds"] = round(time.perf_counter() - started, 3)
        return result
    return wrapped
