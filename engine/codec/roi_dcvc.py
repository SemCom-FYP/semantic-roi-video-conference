"""ROI-aware DCVC-UF LD (Phase 3).

    enc, dec = RoiDCVC(qp=32), RoiDCVC(qp=32)
    payload = enc.encode(frame, roi_map)       # roi_map: latent grid, values 0/1/2
    frame_hat = dec.decode(payload, roi_map)   # the same map at the receiver

Each 16x16 block gets a quantization step according to its importance: the
background (0) a coarse one, the person (1) a medium one, faces (2) the finest.
The steps of the three levels form a "profile"; encoder and decoder must use the
same profile and map. A fine-tuned checkpoint adds a learned per-channel factor
for each level (see codec/finetune.py).

With roi_map=None, profile 0, or a map of a single level, the bitstream is
identical to plain DCVC-UF LD. Intra frames are coded uniformly by default
(roi_intra=False): a coarse background there is inherited by every following frame
and the sweep found it costs far more than it saves.
"""
from pathlib import Path

import numpy as np
import torch

from .bitstream import EncodedFrame
from .dcvc import DCVCUFLD, SKIP_THRESHOLD, load_networks

LEVELS = 3
CH_VIDEO = 128
CH_IMAGE = 256
BLOCK = 16  # pixels per latent position

# step multipliers (background, person, face); index = profile id sent with the map.
# Chosen on tuning clips by eval/sweep.py: making blocks finer at a fixed quality
# index buys little, coarsening outside the face and raising the index buys more.
PROFILES = (
    (1.0, 1.0, 1.0),    # 0: uniform = plain DCVC-UF LD
    (2.0, 1.0, 1.0),    # 1: background only: small gain, never costs the people
    (2.0, 1.25, 0.85),  # 2: face priority (default)
    (2.0, 1.5, 0.85),   # 3: strong face priority, used at very low bandwidth
)
DEFAULT_PROFILE = 2


def grid_shape(height, width):
    """Shape (rows, cols) of the latent grid that a ROI map must have."""
    return (height + BLOCK - 1) // BLOCK, (width + BLOCK - 1) // BLOCK


class RoiDCVC(DCVCUFLD):

    name = 'roi-dcvc'

    def __init__(self, qp=32, profile=DEFAULT_PROFILE, finetuned=None, roi_intra=False,
                 profiles=PROFILES, **kwargs):
        self.profiles = tuple(tuple(float(v) for v in p) for p in profiles)
        self.profile = profile
        self.roi_intra = roi_intra
        self.finetuned = Path(finetuned) if finetuned else None
        super().__init__(qp=qp, **kwargs)

    def _load(self, image_ckpt, video_ckpt):
        import inference_extensions_cuda  # noqa: F401  (must be loaded first on Windows)
        from dcvc_roi_ext import RoiImageProxy, RoiVideoProxy

        video_state = None
        learned = {}
        if self.finetuned:
            ckpt = torch.load(self.finetuned, map_location='cpu', weights_only=True)
            video_state = ckpt['video']
            learned['video'] = ckpt['roi_log_step']
            # the step corrections were trained on top of this profile
            self.profile = ckpt.get('profile', self.profile)
        i_net, p_net = load_networks(image_ckpt, video_ckpt, self.skip_thres, video_state=video_state)
        self.i_proxy, self.p_proxy = RoiImageProxy(), RoiVideoProxy()
        for net, proxy in ((i_net, self.i_proxy), (p_net, self.p_proxy)):
            proxy.set_param(net.add_cdf_to_state_dict(net.state_dict()), net.gaussian_encoder.skip_thres)
        # keep the networks alive: the proxies reference their weight tensors
        self.i_net, self.p_net = i_net, p_net

        self.tables = {}
        for kind, channels in (('video', CH_VIDEO), ('image', CH_IMAGE)):
            per_channel = learned.get(kind)
            if per_channel is None:
                factor = torch.ones(LEVELS, channels)
            else:
                factor = torch.exp(per_channel.float())
            self.tables[kind] = torch.stack(
                [torch.tensor(p)[:, None] * factor for p in self.profiles]).to('cuda').half()
        self._uniform = {}

    def step_tensor(self, kind, roi_map, profile, height, width):
        """1 x C x rows x cols step map for one frame."""
        rows, cols = grid_shape(height, width)
        channels = CH_VIDEO if kind == 'video' else CH_IMAGE
        if roi_map is not None:
            roi_map = np.asarray(roi_map)
            if roi_map.shape != (rows, cols):
                raise ValueError(f'roi_map is {roi_map.shape}, the latent grid is {(rows, cols)}')
        # a map with a single level holds no region of interest: code uniformly
        if (roi_map is None or (profile == 0 and not self.finetuned)
                or roi_map.min() == roi_map.max()):
            key = (kind, rows, cols)
            if key not in self._uniform:
                self._uniform[key] = torch.ones((1, channels, rows, cols), device='cuda',
                                                dtype=torch.half).contiguous(
                                                    memory_format=torch.channels_last)
            return self._uniform[key]
        index = torch.from_numpy(roi_map.astype(np.int64)).to('cuda')
        step = self.tables[kind][profile][index]                    # rows x cols x C
        return step.permute(2, 0, 1)[None].contiguous(memory_format=torch.channels_last)

    def _compress_intra(self, x, qp, pad_b, pad_r, roi_map=None, profile=None):
        profile = self.profile if profile is None else profile
        h, w = x.shape[2], x.shape[3]
        step = self.step_tensor('image', roi_map if self.roi_intra else None, profile, h, w)
        bits, x_hat, ec = self.i_proxy.compress(x, step, qp, pad_b, pad_r)
        self.p_proxy.add_ref_feature_from_frame(x_hat, True)
        return bits.tobytes(), ec

    def _compress_inter(self, x, qp, reset, pad_b, pad_r, roi_map=None, profile=None):
        profile = self.profile if profile is None else profile
        step = self.step_tensor('video', roi_map, profile, x.shape[2], x.shape[3])
        bits, ec = self.p_proxy.compress(x, step, qp, reset, pad_b, pad_r)
        return bits.tobytes(), ec

    def _decompress_intra(self, enc, roi_map=None, profile=None):
        profile = self.profile if profile is None else profile
        step = self.step_tensor('image', roi_map if self.roi_intra else None, profile,
                                enc.height, enc.width)
        x_hat = self.i_proxy.decompress(np.frombuffer(enc.data, np.uint8), step, enc.qp,
                                        enc.height, enc.width, enc.ec_parallel)
        self.p_proxy.add_ref_feature_from_frame(x_hat, False)
        return x_hat

    def _decompress_inter(self, enc, roi_map=None, profile=None):
        profile = self.profile if profile is None else profile
        step = self.step_tensor('video', roi_map, profile, enc.height, enc.width)
        return self.p_proxy.decompress(np.frombuffer(enc.data, np.uint8), step, enc.qp,
                                       enc.height, enc.width, enc.ec_parallel, enc.reset_memory)

    # plan API
    def encode(self, frame, roi_map=None, qp=None, intra=False, profile=None):
        return self.encode_frame(frame, qp=qp, intra=intra, roi_map=roi_map, profile=profile).tobytes()

    def decode(self, payload, roi_map=None, profile=None):
        size = getattr(self, '_last_size', (None, None))
        return self.decode_frame(EncodedFrame.frombytes(payload, *size), roi_map=roi_map,
                                 profile=profile)
