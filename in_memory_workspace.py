"""Memory-only compatibility layer for the legacy image pipeline.

The visualizer scripts were written as standalone programs that exchange PNG,
JSON, and NPZ files.  This module presents an in-memory workspace at those
same paths while a job is running, so the scripts do not need to persist any
intermediate artifacts to disk.
"""

from __future__ import annotations

import builtins
import io
import os
from contextlib import AbstractContextManager
from pathlib import Path

import cv2
import numpy as np


class InMemoryWorkspace(AbstractContextManager):
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.output_root = (self.root / "output").resolve()
        self.input_root = (self.root / ".memory-inputs").resolve()
        self.files: dict[Path, bytes] = {}
        self._originals = {}

    def _path(self, value) -> Path:
        return Path(value).expanduser().resolve()

    def owns(self, value) -> bool:
        path = self._path(value)
        return path == self.output_root or self.output_root in path.parents or path == self.input_root or self.input_root in path.parents

    def add_input(self, name: str, payload: bytes) -> Path:
        path = self.input_root / name
        self.files[path] = bytes(payload)
        return path

    def read_bytes(self, path) -> bytes:
        return self.files[self._path(path)]

    def write_bytes(self, path, payload: bytes) -> None:
        self.files[self._path(path)] = bytes(payload)

    def exists(self, path) -> bool:
        path = self._path(path)
        return path in self.files or any(path in item.parents for item in self.files)

    def glob(self, directory, pattern: str):
        directory = self._path(directory)
        return sorted(
            path for path in self.files
            if path.parent == directory and path.match(str(directory / pattern))
        )

    def _open(self, file, mode="r", *args, **kwargs):
        if not self.owns(file):
            return self._originals["open"](file, mode, *args, **kwargs)
        path = self._path(file)
        binary = "b" in mode
        writing = any(flag in mode for flag in ("w", "a", "x", "+"))
        if not writing:
            if path not in self.files:
                raise FileNotFoundError(path)
            stream = io.BytesIO(self.files[path])
            return stream if binary else io.TextIOWrapper(stream, encoding=kwargs.get("encoding", "utf-8"))

        workspace = self
        initial = self.files.get(path, b"") if "a" in mode else b""

        class PersistingBytesIO(io.BytesIO):
            def close(self_inner):
                if not self_inner.closed:
                    workspace.files[path] = self_inner.getvalue()
                super().close()

        stream = PersistingBytesIO(initial)
        if "a" in mode:
            stream.seek(0, io.SEEK_END)
        return stream if binary else io.TextIOWrapper(stream, encoding=kwargs.get("encoding", "utf-8"))

    def __enter__(self):
        self._originals = {
            "open": builtins.open,
            "path_exists": Path.exists,
            "path_is_file": Path.is_file,
            "path_mkdir": Path.mkdir,
            "path_glob": Path.glob,
            "path_unlink": Path.unlink,
            "path_open": Path.open,
            "path_read_bytes": Path.read_bytes,
            "path_write_bytes": Path.write_bytes,
            "path_read_text": Path.read_text,
            "path_write_text": Path.write_text,
            "imread": cv2.imread,
            "imwrite": cv2.imwrite,
            "np_load": np.load,
            "np_savez_compressed": np.savez_compressed,
        }
        workspace = self

        builtins.open = self._open
        Path.open = lambda path, mode="r", *a, **k: workspace._open(path, mode, *a, **k)
        Path.exists = lambda path: workspace.exists(path) if workspace.owns(path) else workspace._originals["path_exists"](path)
        Path.is_file = lambda path: workspace._path(path) in workspace.files if workspace.owns(path) else workspace._originals["path_is_file"](path)
        Path.mkdir = lambda path, *a, **k: None if workspace.owns(path) else workspace._originals["path_mkdir"](path, *a, **k)
        Path.glob = lambda path, pattern: workspace.glob(path, pattern) if workspace.owns(path) else workspace._originals["path_glob"](path, pattern)
        Path.unlink = lambda path, *a, **k: workspace.files.pop(workspace._path(path), None) if workspace.owns(path) else workspace._originals["path_unlink"](path, *a, **k)
        Path.read_bytes = lambda path: workspace.read_bytes(path) if workspace.owns(path) else workspace._originals["path_read_bytes"](path)
        Path.write_bytes = lambda path, data: workspace.write_bytes(path, data) if workspace.owns(path) else workspace._originals["path_write_bytes"](path, data)
        Path.read_text = lambda path, *a, **k: workspace.read_bytes(path).decode(k.get("encoding", "utf-8")) if workspace.owns(path) else workspace._originals["path_read_text"](path, *a, **k)
        Path.write_text = lambda path, data, *a, **k: workspace.write_bytes(path, str(data).encode(k.get("encoding", "utf-8"))) if workspace.owns(path) else workspace._originals["path_write_text"](path, data, *a, **k)

        def imread(path, flags=cv2.IMREAD_COLOR):
            if not workspace.owns(path):
                return workspace._originals["imread"](str(path), flags)
            payload = workspace.files.get(workspace._path(path))
            # OpenCV returns None for a missing file. Several existing stages
            # rely on that to treat optional SAM3 masks as absent.
            if payload is None:
                return None
            data = np.frombuffer(payload, dtype=np.uint8)
            return cv2.imdecode(data, flags)

        def imwrite(path, image, params=None):
            if not workspace.owns(path):
                return workspace._originals["imwrite"](str(path), image, params or [])
            extension = workspace._path(path).suffix or ".png"
            ok, encoded = cv2.imencode(extension, image, params or [])
            if ok:
                workspace.write_bytes(path, encoded.tobytes())
            return bool(ok)

        def np_load(file, *a, **k):
            if workspace.owns(file):
                return workspace._originals["np_load"](io.BytesIO(workspace.read_bytes(file)), *a, **k)
            return workspace._originals["np_load"](file, *a, **k)

        def savez_compressed(file, *a, **k):
            if workspace.owns(file):
                stream = io.BytesIO()
                np.savez_compressed = workspace._originals["np_savez_compressed"]
                np.savez_compressed(stream, *a, **k)
                workspace.write_bytes(file, stream.getvalue())
                return
            return workspace._originals["np_savez_compressed"](file, *a, **k)

        cv2.imread = imread
        cv2.imwrite = imwrite
        np.load = np_load
        np.savez_compressed = savez_compressed
        return self

    def __exit__(self, exc_type, exc, traceback):
        builtins.open = self._originals["open"]
        Path.exists = self._originals["path_exists"]
        Path.is_file = self._originals["path_is_file"]
        Path.mkdir = self._originals["path_mkdir"]
        Path.glob = self._originals["path_glob"]
        Path.unlink = self._originals["path_unlink"]
        Path.open = self._originals["path_open"]
        Path.read_bytes = self._originals["path_read_bytes"]
        Path.write_bytes = self._originals["path_write_bytes"]
        Path.read_text = self._originals["path_read_text"]
        Path.write_text = self._originals["path_write_text"]
        cv2.imread = self._originals["imread"]
        cv2.imwrite = self._originals["imwrite"]
        np.load = self._originals["np_load"]
        np.savez_compressed = self._originals["np_savez_compressed"]
