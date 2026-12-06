"""DCVC-UF LD behind a frame-by-frame API (Phase 1).

    codec = DCVCUFLD(qp=32)
    payload = codec.encode(frame)          # one self-contained coded frame
    frame_hat = codec2.decode(payload)     # a second instance holds decoder state

One instance keeps the state of one direction (an encoder or a decoder). The
networks, CUDA kernels and rANS coder are DCVC's own, used as they are.
"""
import threading
from contextlib import contextmanager

import numpy as np
import torch

from .bitstream import INTER, INTRA, REFRESH, EncodedFrame
from .env import CHECKPOINTS, init_torch
from .frames import Frame, from_tensor, to_tensor

SKIP_THRESHOLD = 0.15   # value of the authors' README test command
RESET_INTERVAL = 128    # likewise

# DCVC's kernels share scratch buffers between all proxies of a process (one global
# tensor pool). So every codec instance in a process must run on the same CUDA
# stream, one call at a time.
_gpu_lock = threading.RLock()
_gpu_stream = None


def codec_stream():
    global _gpu_stream
    if _gpu_stream is None:
        _gpu_stream = torch.cuda.Stream(priority=0)  # CUDA graphs need a non-default stream
    return _gpu_stream


def load_networks(image_ckpt=None, video_ckpt=None, skip_thres=SKIP_THRESHOLD, video_state=None,
                  image_state=None):
    """DCVC-UF intra and LD video networks, fp16 and channels-last as in test_video.py."""
    init_torch()
    from src.models.image_model import DMCI
    from src.models.video_model_ld import DMC
    from src.utils.common import get_state_dict

    nets = []
    for net, path, state in ((DMCI(), image_ckpt or CHECKPOINTS / 'cvpr2026_image.pth.tar', image_state),
                             (DMC(), video_ckpt or CHECKPOINTS / 'cvpr2026_video_ld.pth.tar',
                              video_state)):
        net.load_state_dict(state if state is not None else get_state_dict(str(path)))
        net.eval()
        net.update(skip_thres)
        nets.append(net.half().to('cuda').to(memory_format=torch.channels_last))
    return nets[0], nets[1]


class DCVCUFLD:
    """Plain DCVC-UF low delay: one intra frame, then inter frames."""

    name = 'dcvc-uf-ld'

    def __init__(self, qp=32, skip_thres=SKIP_THRESHOLD, reset_interval=RESET_INTERVAL,
                 image_ckpt=None, video_ckpt=None):
        init_torch()
        self.qp = qp
        self.skip_thres = skip_thres
        self.reset_interval = reset_interval
        self.stream = codec_stream()
        with self._gpu():
            self._load(image_ckpt, video_ckpt)
        self.reset()

    def _load(self, image_ckpt, video_ckpt):
        from inference_extensions_cuda import DMCIProxy

        self.i_net, self.p_net = load_networks(image_ckpt, video_ckpt, self.skip_thres)
        # DMCI builds its proxy only inside compress(); a pure decoder needs it too
        self.i_net.proxy = DMCIProxy()
        self.i_net.proxy.set_param(self.i_net.add_cdf_to_state_dict(self.i_net.state_dict()),
                                   self.i_net.gaussian_encoder.skip_thres)

    @contextmanager
    def _gpu(self):
        with _gpu_lock, torch.inference_mode(), torch.cuda.stream(self.stream):
            yield

    def reset(self):
        """Start a new stream: the next frame is coded intra."""
        self.frame_index = 0
        self.has_reference = False

    @staticmethod
    def padding(height, width):
        return (-width) % 16, (-height) % 16  # right, bottom

    # ---------------------------------------------------------------- encoder
    def encode_frame(self, frame, qp=None, intra=False, **kwargs):
        qp = int(self.qp if qp is None else qp)
        intra = intra or not self.has_reference
        pad_r, pad_b = self.padding(frame.height, frame.width)
        with self._gpu():
            x = to_tensor(frame)
            if intra:
                frame_type = INTRA if self.frame_index == 0 else REFRESH
                reset = False
                data, ec = self._compress_intra(x, qp, pad_b, pad_r, **kwargs)
                self.has_reference = True
            else:
                frame_type = INTER
                reset = self.reset_interval > 0 and (self.frame_index + 1) % self.reset_interval == 1
                data, ec = self._compress_inter(x, qp, reset, pad_b, pad_r, **kwargs)
        self.frame_index += 1
        return EncodedFrame(frame_type, qp, ec, reset, frame.width, frame.height, data)

    def _compress_intra(self, x, qp, pad_b, pad_r):
        out = self.i_net.compress(x, qp, pad_b, pad_r)
        self.p_net.clear_dpb()
        self.p_net.add_ref_feature_from_frame(out['x_hat'])
        return out['bit_stream'], out['ec_parallel']

    def _compress_inter(self, x, qp, reset, pad_b, pad_r):
        out = self.p_net.compress(x, qp, reset, pad_b, pad_r)
        return out['bit_stream'], out['ec_parallel']

    # ---------------------------------------------------------------- decoder
    def decode_frame(self, enc, **kwargs):
        if not enc.is_intra and not self.has_reference:
            raise RuntimeError('inter frame without a reference: wait for an intra frame')
        with self._gpu():
            if enc.is_intra:
                x_hat = self._decompress_intra(enc, **kwargs)
                self.has_reference = True
            else:
                x_hat = self._decompress_inter(enc, **kwargs)
            frame = from_tensor(x_hat, enc.width, enc.height)
        self.frame_index += 1
        self._last_size = (enc.width, enc.height)
        return frame

    def _decompress_intra(self, enc):
        sps = {'height': enc.height, 'width': enc.width}
        x_hat = self.i_net.decompress(enc.data, sps, enc.qp, enc.ec_parallel)['x_hat']
        self.p_net.clear_dpb()
        self.p_net.add_ref_feature_from_frame(x_hat, apply_feature_adaptor=False)
        return x_hat

    def _decompress_inter(self, enc):
        sps = {'height': enc.height, 'width': enc.width}
        return self.p_net.decompress(enc.data, sps, enc.qp, enc.ec_parallel, enc.reset_memory)['x_hat']

    # ---------------------------------------------------------------- bytes API
    def encode(self, frame, qp=None, intra=False):
        return self.encode_frame(frame, qp=qp, intra=intra).tobytes()

    def decode(self, payload):
        size = getattr(self, '_last_size', (None, None))
        return self.decode_frame(EncodedFrame.frombytes(payload, *size))

    def warmup(self, width, height, decoder=False):
        """Build buffers and CUDA graphs for this size before timing or streaming."""
        grey = Frame(np.full((height, width), 128, np.uint8),
                     np.full((height // 2, width // 2), 128, np.uint8),
                     np.full((height // 2, width // 2), 128, np.uint8))
        self.reset()
        coded = [self.encode_frame(grey) for _ in range(3)]
        if decoder:
            self.reset()
            for enc in coded:
                self.decode_frame(enc)
        self.reset()
