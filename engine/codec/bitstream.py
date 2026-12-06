"""Serialisation of one coded frame.

Layout: flags (1 byte) | qp (1) | [width, height (2 + 2), intra only] | rANS data
flags: bits 0-1 frame type, bit 2 reset feature memory, bits 3-5 EC streams - 1
"""
import struct
from dataclasses import dataclass

INTRA, INTER, REFRESH = 0, 1, 2


@dataclass
class EncodedFrame:
    frame_type: int
    qp: int
    ec_parallel: int
    reset_memory: bool
    width: int
    height: int
    data: bytes

    @property
    def is_intra(self):
        return self.frame_type in (INTRA, REFRESH)

    def tobytes(self):
        flags = self.frame_type | (int(self.reset_memory) << 2) | ((self.ec_parallel - 1) << 3)
        head = struct.pack('>BB', flags, self.qp)
        if self.is_intra:
            head += struct.pack('>HH', self.width, self.height)
        return head + self.data

    @classmethod
    def frombytes(cls, buf, width=None, height=None):
        flags, qp = struct.unpack_from('>BB', buf)
        frame_type = flags & 3
        offset = 2
        if frame_type in (INTRA, REFRESH):
            width, height = struct.unpack_from('>HH', buf, offset)
            offset += 4
        return cls(frame_type, qp, ((flags >> 3) & 7) + 1, bool(flags & 4), width, height,
                   bytes(buf[offset:]))
