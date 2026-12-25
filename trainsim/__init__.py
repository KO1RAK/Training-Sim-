import ctypes.util
import os
import sys

# MuJoCo picks its renderer when first imported, so choose one before that.
if "MUJOCO_GL" not in os.environ and not os.environ.get("DISPLAY") and sys.platform == "linux":
    os.environ["MUJOCO_GL"] = "egl" if ctypes.util.find_library("EGL") else "osmesa"
