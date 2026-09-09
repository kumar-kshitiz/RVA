import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

ROOM_IMAGE = Path(
    os.getenv("ROOM_IMAGE", ROOT / "data" / "rooms" / "room.webp")
)

MATERIAL_IMAGE = (
    ROOT
    / "data"
    / "materials"
    / "floor_material7.jpeg"
)
