# coding: utf-8
"""
Semantic ROI-aware neural video conference.

Every participant sends ordinary video, coded by the ROI codec (DCVC-UF low delay
with a per-block quantisation-step map that gives faces and people more bits than
the background). Video rides an unreliable WebRTC datachannel as the same 12-byte-header
packets, XOR parity and refresh requests as the roi-stream sender/receiver. Signaling,
Opus audio through the translation server, A/V sync and the call window are the
ones of ../fomm_conference.

    python -m roi_conference.signaling                      # once, anywhere reachable
    python -m roi_conference.client --room demo --name Alice

The ROI codec itself (codec/, semantic/, stream/ and its compiled extensions) lives in
the roi-stream project; set ROI_STREAM_DIR if it is not in ./roi-stream or
C:\\dcvc_win\\roi-stream.
"""

import os as _os
import sys as _sys

# onnxruntime / torch each ship their own Intel OpenMP runtime; on Windows the
# second one to load aborts the process. Must be set before either import.
_os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

__version__ = "0.1.0"

HERE = _os.path.dirname(_os.path.abspath(__file__))
REPO = _os.path.dirname(HERE)


def find_roi_root():
    candidates = [_os.environ.get("ROI_STREAM_DIR"),
                  _os.path.join(REPO, "roi-stream"),
                  r"C:\dcvc_win\roi-stream"]
    for path in candidates:
        if path and _os.path.isdir(_os.path.join(path, "codec")):
            return _os.path.abspath(path)
    return None


ROI_ROOT = find_roi_root()


def _setup_paths():
    if ROI_ROOT is None:
        return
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
    if ROI_ROOT is None:
        raise RuntimeError("roi-stream not found: set ROI_STREAM_DIR to the folder with codec/, "
                           "semantic/, stream/ and build/ (see scripts/windows/README.md there)")
    import torch  # noqa: F401  (before the compiled extensions, so their DLLs resolve)
    import codec.env  # noqa: F401
