"""When the ROI map travels, and what the receiver currently holds."""
import numpy as np

from semantic.mapcode import decode_map, encode_map


class MapSender:
    """Decides when a new map is worth its bytes. One is sent
      * with every intra/refresh frame, complete, so that a refresh is self-contained,
      * when the profile changes,
      * when enough blocks need MORE quality than the receiver's map gives them,
      * when many blocks need less (bits are being wasted),
      * or when a small difference has persisted for `max_age` frames.
    Between updates the receiver keeps using the last map; the one-block dilation
    of the importance map covers the small movements in between.
    """

    def __init__(self, upgrade=0.01, downgrade=0.05, max_age=30, delta=True):
        self.upgrade, self.downgrade = upgrade, downgrade
        self.max_age, self.delta = max_age, delta
        self.map = None
        self.profile = 0
        self.age = 0

    def _worth_sending(self, new, profile):
        if self.map is None or self.map.shape != new.shape or profile != self.profile:
            return True
        up = int((new > self.map).sum())
        down = int((new < self.map).sum())
        return (up >= max(1, round(self.upgrade * new.size))
                or down >= max(1, round(self.downgrade * new.size))
                or (up + down > 0 and self.age >= self.max_age))

    def __call__(self, roi_map, profile, intra):
        """-> (roi tuple for the packetizer or None, profile, map to code with)."""
        new = np.asarray(roi_map, np.uint8)
        self.age += 1
        wire = None
        if intra or self._worth_sending(new, profile):
            previous = self.map if self.delta and not intra else None
            wire = (profile, encode_map(new, previous))
            self.map = new.copy()
            self.profile = profile
            self.age = 0
        return wire, self.profile, self.map


class MapReceiver:
    def __init__(self):
        self.map = None
        self.profile = 0

    def __call__(self, wire):
        """-> (profile, map) to decode this frame with."""
        if wire is not None:
            self.profile = wire[0]
            self.map = decode_map(wire[1], self.map)
        return self.profile, self.map
