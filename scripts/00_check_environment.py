import platform
import sys

import torch


print("=" * 60)
print("ROOM VISUALIZER ENVIRONMENT")
print("=" * 60)

print("Python:", sys.version)
print("OS:", platform.platform())

print()
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available.")

print("GPU:", torch.cuda.get_device_name(0))
print("CUDA runtime:", torch.version.cuda)

props = torch.cuda.get_device_properties(0)

print(
    "VRAM:",
    round(props.total_memory / 1024**3, 2),
    "GB",
)

print()
print("Environment OK")