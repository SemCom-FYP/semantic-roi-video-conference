# coding: utf-8
"""Drawing helpers shared by the lobby and the call window."""
from typing import Optional

import numpy as np


def draw_roi(bgr: np.ndarray, roi_map: Optional[np.ndarray]) -> np.ndarray:
    """Outline the ROI levels (orange: person, green: face) on a copy of the picture.
    `roi_map` is the codec's latent grid, one cell per 16x16 pixels of the coded picture."""
    if roi_map is None or roi_map.size == 0:
        return bgr
    import cv2
    out = bgr.copy()
    levels = cv2.resize(roi_map, (roi_map.shape[1] * 16, roi_map.shape[0] * 16),
                        interpolation=cv2.INTER_NEAREST)[:out.shape[0], :out.shape[1]]
    for level, colour in ((1, (0, 200, 255)), (2, (60, 220, 60))):
        contours, _ = cv2.findContours((levels >= level).astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, colour, 2)
    return out
