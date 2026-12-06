"""Semantic region-of-interest layer (Phase 2).

    from semantic.roi import importance, encode_map, decode_map
    roi_map = importance(frame)            # rows x cols latent grid: 2 face, 1 person, 0 rest
    payload = encode_map(roi_map)          # what travels to the receiver
    decode_map(payload)

SemanticROI is the stateful version: it runs the models only every `interval`
frames (and at scene cuts) and smooths the map over time.
"""
from collections import deque

import cv2
import numpy as np

from codec.frames import Frame
from codec.roi_dcvc import grid_shape

from .mapcode import decode_map, encode_map
from .models import make_face_model, make_person_model

__all__ = ['SemanticROI', 'importance', 'encode_map', 'decode_map']

BACKGROUND, PERSON, FACE = 0, 1, 2
SUB = 4  # mask samples per block side when measuring coverage


class SemanticROI:
    def __init__(self, person='selfie', face='yunet', interval=2, smooth=3, dilate=1,
                 seg_size=(320, 180), person_threshold=0.5, block_person=0.25, block_face=0.15,
                 face_margin=0.15, scene_cut=28.0, imgsz=320):
        self.person_model = make_person_model(person, imgsz=imgsz)
        self.face_model = make_face_model(face)
        self.interval = max(1, interval)
        self.smooth = max(1, smooth)
        self.dilate = dilate
        self.seg_size = seg_size
        self.person_threshold = person_threshold
        self.block_person = block_person
        self.block_face = block_face
        self.face_margin = face_margin
        self.scene_cut = scene_cut
        self.reset()

    def reset(self):
        self.history = deque(maxlen=self.smooth)
        self.count = 0
        self.current = None
        self.thumb = None
        self.runs = 0

    def _small_bgr(self, frame):
        """Frame at segmentation size; resizing the planes first is cheaper than after."""
        w, h = self.seg_size
        if frame.width <= w:
            w, h = frame.width, frame.height
        else:
            h = round(frame.height * w / frame.width / 2) * 2
        y = cv2.resize(frame.y, (w, h), interpolation=cv2.INTER_LINEAR)
        u = cv2.resize(frame.u, (w // 2, h // 2), interpolation=cv2.INTER_LINEAR)
        v = cv2.resize(frame.v, (w // 2, h // 2), interpolation=cv2.INTER_LINEAR)
        return Frame(y, u, v).to_bgr()

    def masks(self, frame):
        """(person mask, face mask) as booleans at frame resolution / SUB."""
        bgr = self._small_bgr(frame)
        out = (max(1, round(frame.width / SUB)), max(1, round(frame.height / SUB)))
        person = np.zeros(out[::-1], bool)
        face = np.zeros(out[::-1], bool)
        if self.person_model is not None:
            mask = cv2.resize(self.person_model(bgr), out, interpolation=cv2.INTER_LINEAR)
            person = mask > self.person_threshold
        if self.face_model is not None:
            sx, sy = out[0] / bgr.shape[1], out[1] / bgr.shape[0]
            for x, y, w, h in self.face_model(bgr):
                mx, my = w * self.face_margin, h * self.face_margin
                x0, x1 = int(max(0, (x - mx) * sx)), int(np.ceil(min(out[0], (x + w + mx) * sx)))
                y0, y1 = int(max(0, (y - my) * sy)), int(np.ceil(min(out[1], (y + h + my) * sy)))
                face[y0:y1, x0:x1] = True
        return person, face

    def to_grid(self, person, face, height, width):
        """Pixel masks -> latent-grid levels, dilated by `dilate` blocks."""
        rows, cols = grid_shape(height, width)

        def coverage(mask):
            pad = ((0, max(0, rows * SUB - mask.shape[0])), (0, max(0, cols * SUB - mask.shape[1])))
            full = np.pad(mask, pad, mode='edge')[:rows * SUB, :cols * SUB]
            return full.reshape(rows, SUB, cols, SUB).mean(axis=(1, 3))

        grid = np.zeros((rows, cols), np.uint8)
        grid[coverage(person) > self.block_person] = PERSON
        grid[coverage(face) > self.block_face] = FACE
        if self.dilate > 0:
            kernel = np.ones((2 * self.dilate + 1,) * 2, np.uint8)
            grid = cv2.dilate(grid, kernel)
        return grid

    def _is_cut(self, frame):
        thumb = cv2.resize(frame.y, (64, 36), interpolation=cv2.INTER_AREA).astype(np.int16)
        cut = self.thumb is not None and np.abs(thumb - self.thumb).mean() > self.scene_cut
        if cut or self.thumb is None or self.count % self.interval == 0:
            self.thumb = thumb
        return cut

    def __call__(self, frame):
        """Importance map for this frame. All zeros means: nothing found, code uniformly."""
        cut = self._is_cut(frame)
        if cut:
            self.history.clear()
            self.count = 0
        if self.current is None or cut or self.count % self.interval == 0:
            person, face = self.masks(frame)
            self.history.append(self.to_grid(person, face, frame.height, frame.width))
            # majority vote (the median level) over the last maps
            stack = np.sort(np.stack(self.history), axis=0)
            self.current = stack[len(self.history) // 2]
            self.runs += 1
        self.count += 1
        return self.current


_default = None


def importance(frame):
    """Block-level importance map of one frame with the default models (keeps state)."""
    global _default
    if _default is None:
        _default = SemanticROI()
    return _default(frame)
