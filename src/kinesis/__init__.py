import importlib.util
import os
import sys
from pathlib import Path

from gymnasium import register

# Share the bundled Cocoa GLFW even when MuJoCo is imported first.
if sys.platform == "darwin":
    spec = importlib.util.find_spec("imgui_bundle")
    if spec and spec.origin:
        lib = Path(spec.origin).with_name("libglfw.3.dylib")
        if lib.exists():
            os.environ.setdefault("PYGLFW_LIBRARY", str(lib))

for kind in ("Planar", "Humanoid"):
    register(
        id=f"Kinesis{kind}Walk-v0", entry_point="kinesis.env:Walker", kwargs={"body": kind.lower()}
    )
