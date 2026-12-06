# coding: utf-8
"""
Semantic ROI-aware neural video conference.

Every participant sends ordinary video, coded by the ROI codec (DCVC-UF low delay
with a per-block quantisation-step map that gives faces and people more bits than
the background). Video rides an unreliable WebRTC datachannel as the same 12-byte-header
packets, XOR parity and refresh requests as the roi-stream sender/receiver. Signaling,
Opus audio through the translation server, A/V sync and the call window are the
ones of the FOMM conference, vendored here.

    python -m roi_conference.signaling                      # once, anywhere reachable
    python -m roi_conference.client --room demo --name Alice

The ROI codec itself and its compiled extensions are in ./engine.
"""

import os as _os
import sys as _sys

# onnxruntime / torch each ship their own Intel OpenMP runtime; on Windows the
# second one to load aborts the process. Must be set before either import.
_os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

__version__ = "0.1.0"

HERE = _os.path.dirname(_os.path.abspath(__file__))
# Everything the codec needs ships in ./engine: the codec, semantic and stream packages, the models and
# checkpoints, DCVC's Python sources and the extensions compiled for Windows (MSVC, CUDA 12.6, Python 3.10).
ROI_ROOT = _os.path.join(HERE, "engine")


def _setup_paths():
    for sub in ("", "build/ext_uf", "build/ext_roi"):
        path = _os.path.normpath(_os.path.join(ROI_ROOT, sub))
        if path not in _sys.path:
            _sys.path.insert(0, path)
    if _sys.platform == "win32" and hasattr(_os, "add_dll_directory"):
        for root in (_os.environ.get("CUDA_PATH"),
                     r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"):
            if root and _os.path.isdir(_os.path.join(root, "bin")):
                try:
                    _os.add_dll_directory(_os.path.join(root, "bin"))
                except OSError:
                    pass


_setup_paths()


def require_roi_stack():
    """Import the ROI codec stack or explain what is missing."""
    if not _os.path.isdir(_os.path.join(ROI_ROOT, "codec")):
        raise RuntimeError(f"the codec files are missing: {ROI_ROOT}")
    import torch  # noqa: F401  (before the compiled extensions, so their DLLs resolve)
    import codec.env  # noqa: F401
