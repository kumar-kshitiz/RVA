import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MATERIAL_IMAGE = Path(
    os.getenv("MATERIAL_IMAGE", ROOT / "data" / "materials" / "floor_material8.png")
)
OUTPUT_DIR = ROOT / "output" / "06b_sam3_material_test"
SAM3_ENGINE_PATH = ROOT / "scripts" / "sam3_segmentation" / "01_sam3_surfaces.py"


def load_sam3_engine():
    spec = importlib.util.spec_from_file_location(
        "room_visualizer_sam3_engine",
        SAM3_ENGINE_PATH,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load SAM3 engine: {SAM3_ENGINE_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    engine = load_sam3_engine()
    engine.segment_material(MATERIAL_IMAGE, OUTPUT_DIR)


if __name__ == "__main__":
    main()
