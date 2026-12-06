"""Where the sender's pictures come from.

    synthetic                      moving test pattern
    camera[:N]                     local webcam through OpenCV
    path.yuv | path.y4m            raw clip (--size for .yuv)
    anything else                  handed to ffmpeg as an input: a video file, or a
                                   URL such as tcp://0.0.0.0:6000?listen (used by
                                   scripts/webcam_bridge.ps1 to bring a Windows
                                   webcam into WSL)
"""
import subprocess

import cv2
import numpy as np

from codec.frames import Frame, YUVReader


def _fit(bgr, width, height):
    """Centre crop to the target shape, then resize."""
    h, w = bgr.shape[:2]
    if w * height > h * width:
        crop = int(h * width / height) // 2 * 2
        bgr = bgr[:, (w - crop) // 2:(w - crop) // 2 + crop]
    elif w * height < h * width:
        crop = int(w * height / width) // 2 * 2
        bgr = bgr[(h - crop) // 2:(h - crop) // 2 + crop]
    return cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)


class Synthetic:
    live = True

    def __init__(self, width, height):
        rng = np.random.default_rng(1)
        noise = rng.integers(60, 190, (height // 8, width // 8, 3), np.uint8)
        self.background = cv2.resize(noise, (width, height), interpolation=cv2.INTER_CUBIC)
        self.width, self.height, self.i = width, height, 0

    def read(self):
        image = self.background.copy()
        x = int(self.width * (0.5 + 0.3 * np.sin(self.i / 23)))
        y = int(self.height * 0.45)
        cv2.ellipse(image, (x, y), (self.height // 7, self.height // 5), 0, 0, 360, (150, 180, 225), -1)
        cv2.putText(image, f'frame {self.i}', (12, self.height - 16), 0, 0.8, (255, 255, 255), 2)
        self.i += 1
        return Frame.from_bgr(image)

    def close(self):
        pass


class RawClip:
    live = False

    def __init__(self, path, width, height, loop=False, frames=None):
        self.reader = YUVReader(path, width, height)
        if (self.reader.width, self.reader.height) != (width, height) and path.endswith('.yuv'):
            raise ValueError('raw clip size must match --size')
        self.width, self.height, self.loop = width, height, loop
        self.count = min(len(self.reader), frames or len(self.reader))
        self.i = 0

    def read(self):
        if self.i >= self.count and not self.loop:
            return None
        # loop forwards and backwards so that there is no scene cut at the seam
        n = self.count
        k = self.i % max(1, 2 * n - 2)
        frame = self.reader[k if k < n else 2 * n - 2 - k]
        self.i += 1
        if (frame.width, frame.height) != (self.width, self.height):
            frame = Frame.from_bgr(_fit(frame.to_bgr(), self.width, self.height))
        return frame

    def close(self):
        pass


class Camera:
    live = True

    def __init__(self, index, width, height, fps):
        self.capture = cv2.VideoCapture(index)
        if not self.capture.isOpened():
            raise RuntimeError(f'camera {index} did not open. WSL has no webcam by default: '
                               'see scripts/webcam_bridge.ps1')
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.capture.set(cv2.CAP_PROP_FPS, fps)
        self.width, self.height = width, height

    def read(self):
        ok, image = self.capture.read()
        return Frame.from_bgr(_fit(image, self.width, self.height)) if ok else None

    def close(self):
        self.capture.release()


class FFmpeg:
    def __init__(self, url, width, height, fps, loop=False):
        self.live = '://' in url
        vf = (f'scale={width}:{height}:force_original_aspect_ratio=increase,'
              f'crop={width}:{height},fps={fps}')
        cmd = ['ffmpeg', '-v', 'error', '-nostdin']
        if self.live:
            cmd += ['-fflags', 'nobuffer', '-flags', 'low_delay']
        elif loop:
            cmd += ['-stream_loop', '-1']
        cmd += ['-i', url, '-vf', vf, '-pix_fmt', 'yuv420p', '-f', 'rawvideo', '-']
        self.process = subprocess.Popen(cmd, stdout=subprocess.PIPE)
        self.width, self.height = width, height

    def read(self):
        size = self.width * self.height * 3 // 2
        data = self.process.stdout.read(size)
        if len(data) < size:
            return None
        return Frame.from_buffer(data, self.width, self.height)

    def close(self):
        self.process.kill()


def open_source(spec, width, height, fps=30, loop=False, frames=None):
    if spec == 'synthetic':
        return Synthetic(width, height)
    if spec == 'camera' or spec.startswith('camera:'):
        return Camera(int(spec.partition(':')[2] or 0), width, height, fps)
    if spec.endswith(('.yuv', '.y4m')):
        return RawClip(spec, width, height, loop, frames)
    return FFmpeg(spec, width, height, fps, loop)
