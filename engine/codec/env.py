"""Process-wide setup: paths to the DCVC build copy and deterministic CUDA settings."""
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / 'build'
CHECKPOINTS = ROOT / 'checkpoints'

for _p in (BUILD / 'ext_roi', BUILD / 'ext_uf', BUILD / 'dcvc_uf'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

_ready = False


def init_torch(mem_fraction=None):
    """Settings the DCVC test script uses, plus the 4 GB cap that mimics the RTX 2050.

    mem_fraction defaults to $ROI_GPU_MEM_FRACTION; it is applied only on GPUs with
    more than 5 GB, so on the target itself nothing is capped.
    """
    global _ready
    if _ready:
        return
    from src.utils.common import set_torch_env
    set_torch_env()
    if not torch.cuda.is_available():
        raise RuntimeError('a CUDA GPU is required')
    if mem_fraction is None:
        mem_fraction = float(os.environ.get('ROI_GPU_MEM_FRACTION', '0'))
    total = torch.cuda.get_device_properties(0).total_memory
    if 0 < mem_fraction < 1 and total > 5 * 1024 ** 3:
        torch.cuda.set_per_process_memory_fraction(mem_fraction, 0)
    _ready = True
