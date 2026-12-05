"""Shared path helpers and safe conditional stubs for offline unit tests.

Real `cv2` and `maa` packages are used whenever available (e.g., inside the bundled
MaaPetit runtime); lightweight stubs are installed only when absent so `python -m unittest`
runs cleanly on minimal development hosts as well.
"""
from __future__ import annotations

from pathlib import Path
import sys
import types
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
AGENT_DIR = ROOT / "agent"
SCRIPTS_DIR = ROOT / "scripts"


def ensure_paths() -> None:
    for path in (str(AGENT_DIR), str(SCRIPTS_DIR)):
        if path not in sys.path:
            sys.path.insert(0, path)


def ensure_runtime_stubs() -> None:
    """Install minimal `cv2` / `maa` stubs only if the real modules cannot be imported."""
    ensure_paths()

    if "cv2" not in sys.modules:
        try:
            import cv2  # noqa: F401
        except Exception:
            cv2_stub = types.ModuleType("cv2")
            cv2_stub.IMREAD_COLOR = 1
            cv2_stub.IMREAD_GRAYSCALE = 0
            cv2_stub.IMREAD_UNCHANGED = -1
            cv2_stub.TM_CCOEFF_NORMED = 5
            cv2_stub.TM_SQDIFF_NORMED = 1
            cv2_stub.NORM_HAMMING = 6
            cv2_stub.KeyPoint = object
            cv2_stub.ORB_create = lambda **kwargs: SimpleNamespace()
            cv2_stub.BFMatcher = lambda *args, **kwargs: SimpleNamespace()
            cv2_stub.imdecode = lambda *args, **kwargs: None
            sys.modules["cv2"] = cv2_stub

    if "maa" not in sys.modules:
        try:
            import maa.custom_action  # noqa: F401
            import maa.agent.agent_server  # noqa: F401
        except Exception:
            # Clean any half-imported real `maa` package before installing offline stubs.
            for mod_name in list(sys.modules):
                if mod_name == "maa" or mod_name.startswith("maa."):
                    sys.modules.pop(mod_name, None)
            maa_pkg = types.ModuleType("maa")
            maa_pkg.__path__ = []
            maa_agent = types.ModuleType("maa.agent")
            maa_agent.__path__ = []
            maa_as = types.ModuleType("maa.agent.agent_server")
            maa_as.AgentServer = SimpleNamespace(
                custom_action=lambda name: (lambda cls: cls),
                custom_recognition=lambda name: (lambda cls: cls),
            )
            maa_ca = types.ModuleType("maa.custom_action")
            maa_cr = types.ModuleType("maa.custom_recognition")
            maa_ca.CustomAction = object
            maa_cr.CustomRecognition = object
            sys.modules["maa"] = maa_pkg
            sys.modules["maa.agent"] = maa_agent
            sys.modules["maa.agent.agent_server"] = maa_as
            sys.modules["maa.custom_action"] = maa_ca
            sys.modules["maa.custom_recognition"] = maa_cr
