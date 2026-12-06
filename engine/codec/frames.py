"""YUV420 frames and the conversions to and from the codec's tensors."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class Frame:
    """8-bit YUV 4:2:0 picture. y: HxW, u and v: (H/2)x(W/2)."""
    y: np.ndarray
    u: np.ndarray
    v: np.ndarray

    @property
    def height(self):
        return self.y.shape[0]

    @property
    def width(self):
        return self.y.shape[1]

    def tobytes(self):
        return self.y.tobytes() + self.u.tobytes() + self.v.tobytes()

    @classmethod
    def from_buffer(cls, buf, width, height):
        data = np.frombuffer(buf, dtype=np.uint8, count=width * height * 3 // 2)
        n, c = width * height, width * height // 4
        return cls(data[:n].reshape(height, width),
                   data[n:n + c].reshape(height // 2, width // 2),
                   data[n + c:].reshape(height // 2, width // 2))

    @classmethod
    def from_bgr(cls, bgr):
        """BT.601 video range (OpenCV's I420), the inverse of to_bgr()."""
        h, w = bgr.shape[0] // 2 * 2, bgr.shape[1] // 2 * 2
        i420 = cv2.cvtColor(bgr[:h, :w], cv2.COLOR_BGR2YUV_I420)
        return cls.from_buffer(i420.tobytes(), w, h)

    def to_bgr(self):
        i420 = np.concatenate([self.y.ravel(), self.u.ravel(), self.v.ravel()])
        i420 = i420.reshape(self.height * 3 // 2, self.width)
        return cv2.cvtColor(i420, cv2.COLOR_YUV2BGR_I420)


def to_tensor(frame, device='cuda'):
    """Frame -> 1x3xHxW fp16 in [-0.5, 0.5], YUV444 with nearest chroma (as DCVC)."""
    y = torch.from_numpy(np.require(frame.y, requirements=['C', 'W'])).to(device, non_blocking=True)
    uv = torch.from_numpy(np.stack((frame.u, frame.v))).to(device, non_blocking=True)
    uv = uv.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)
    x = torch.cat((y[None], uv), dim=0)[None]
    x = x.half() / 255.0 - 0.5
    return x.contiguous(memory_format=torch.channels_last)


def from_tensor(x_hat, width, height):
    """Codec reconstruction (padded, [-0.5, 0.5]) -> Frame, rounded to 8 bit."""
    x = x_hat[:, :, :height, :width].float() + 0.5
    y = torch.clamp(x[0, 0] * 255.0, 0, 255).round_().byte()
    uv = F.avg_pool2d(x[:, 1:], 2)[0]
    uv = torch.clamp(uv * 255.0, 0, 255).round_().byte()
    flat = torch.cat((y.reshape(-1), uv.reshape(-1))).cpu().numpy()
    return Frame.from_buffer(flat.data, width, height)


class YUVReader:
    """Random access to a raw .yuv (4:2:0) or .y4m file."""

    def __init__(self, path, width=None, height=None, fps=30.0):
        self.path = Path(path)
        self.fps = fps
        if self.path.suffix == '.y4m':
            with open(self.path, 'rb') as fp:
                header = fp.readline()
                first = fp.readline()
            tags = header.decode().split()
            width = int(next(t[1:] for t in tags if t.startswith('W')))
            height = int(next(t[1:] for t in tags if t.startswith('H')))
            rate = next(t[1:] for t in tags if t.startswith('F')).split(':')
            self.fps = int(rate[0]) / int(rate[1])
            self._offset = len(header) + len(first)
            self._gap = len(first)
        else:
            if width is None:
                raise ValueError('raw YUV needs width and height')
            self._offset, self._gap = 0, 0
        self.width, self.height = width, height
        self.frame_size = width * height * 3 // 2
        self._stride = self.frame_size + self._gap
        self._data = np.memmap(self.path, dtype=np.uint8, mode='r')
        self.count = (len(self._data) - self._offset + self._gap) // self._stride

    def __len__(self):
        return self.count

    def __getitem__(self, i):
        if not 0 <= i < self.count:
            raise IndexError(i)
        start = self._offset + i * self._stride
        return Frame.from_buffer(self._data[start:start + self.frame_size], self.width, self.height)

    def __iter__(self):
        for i in range(self.count):
            yield self[i]
