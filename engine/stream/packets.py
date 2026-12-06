"""Wire format (Phase 4). No GPU or model code here.

Media packet header, 12 bytes, big endian:

    seq 16 | frame 16 | fragment index 8 | fragment count 8 | timestamp 32 (ms)
    frame type 2 | quality index 6
    ROI map flag 1 | reset memory 1 | rANS streams-1 3 | reserved 3

A frame's payload, split over its fragments:

    [width 16, height 16]                       intra and refresh frames only
    [map length 16, profile 8, coded ROI map]   only when the ROI map flag is set
    rANS data

Frame type 3 marks an FEC parity packet: fragment index = first fragment of its
group, and the 3-bit field holds (group size - 1). Its payload is the XOR of
[length 16, header bytes 10-11, payload] of the group's packets.
"""
import struct
from dataclasses import dataclass

import numpy as np

from codec.bitstream import INTER, INTRA, REFRESH, EncodedFrame

PARITY = 3
HEADER = struct.Struct('>HHBBIBB')
MTU = 1200
FEC_PREFIX = 4                                   # length + two header bytes
MAX_PAYLOAD = MTU - HEADER.size - FEC_PREFIX     # so that parity also fits the MTU


@dataclass
class Packet:
    seq: int
    frame: int
    index: int
    count: int
    timestamp: int
    frame_type: int
    qp: int
    roi_flag: bool
    reset: bool
    ec: int
    payload: bytes

    def tobytes(self):
        return HEADER.pack(self.seq & 0xffff, self.frame & 0xffff, self.index, self.count,
                           self.timestamp & 0xffffffff, (self.frame_type << 6) | self.qp,
                           self._flags()) + self.payload

    def _flags(self):
        return (int(self.roi_flag) << 7) | (int(self.reset) << 6) | ((self.ec - 1) << 3)

    @classmethod
    def frombytes(cls, data):
        if len(data) < HEADER.size:
            raise ValueError('short packet')
        seq, frame, index, count, ts, b10, b11 = HEADER.unpack_from(data)
        return cls(seq, frame, index, count, ts, b10 >> 6, b10 & 63, bool(b11 & 0x80),
                   bool(b11 & 0x40), ((b11 >> 3) & 7) + 1, bytes(data[HEADER.size:]))


def frame_payload(enc, roi=None):
    """roi: None, or (profile, coded map) when a new map travels with this frame."""
    parts = []
    if enc.is_intra:
        parts.append(struct.pack('>HH', enc.width, enc.height))
    if roi is not None:
        profile, coded = roi
        parts.append(struct.pack('>HB', len(coded), profile) + coded)
    parts.append(enc.data)
    return b''.join(parts)


def parse_frame_payload(head, payload, size=(0, 0)):
    """head: any data packet of the frame. Returns (EncodedFrame, roi or None)."""
    offset = 0
    width, height = size
    if head.frame_type in (INTRA, REFRESH):
        width, height = struct.unpack_from('>HH', payload, offset)
        offset += 4
    roi = None
    if head.roi_flag:
        length, profile = struct.unpack_from('>HB', payload, offset)
        offset += 3
        roi = (profile, bytes(payload[offset:offset + length]))
        offset += length
    enc = EncodedFrame(head.frame_type, head.qp, head.ec, head.reset, width, height,
                       bytes(payload[offset:]))
    return enc, roi


def _xor(blocks):
    size = max(len(b) for b in blocks)
    acc = np.zeros(size, np.uint8)
    for b in blocks:
        acc[:len(b)] ^= np.frombuffer(b, np.uint8)
    return acc.tobytes()


def _fec_block(packet):
    return struct.pack('>HBB', len(packet.payload), (packet.frame_type << 6) | packet.qp,
                       packet._flags()) + packet.payload


class Packetizer:
    """Splits frames into packets and adds one XOR parity packet per group.

    fec_group=0 disables FEC. Groups never span frames, so a recovered packet
    never has to wait for a later frame; a one-packet frame gets its copy.
    """

    def __init__(self, fec_group=0, max_payload=MAX_PAYLOAD):
        if not (fec_group == 0 or 1 <= fec_group <= 8):
            raise ValueError('fec_group must be 0 or 1..8')
        self.fec_group = fec_group
        self.max_payload = max_payload
        self.seq = 0

    def __call__(self, frame_number, timestamp, enc, roi=None):
        data = frame_payload(enc, roi)
        count = max(1, -(-len(data) // self.max_payload))
        if count > 255:
            raise ValueError(f'frame of {len(data)} bytes needs more than 255 fragments')
        step = -(-len(data) // count) if data else 0   # even sizes make parity cheap
        out, group = [], []
        for i in range(count):
            packet = Packet(self.seq, frame_number, i, count, timestamp, enc.frame_type, enc.qp,
                            roi is not None, enc.reset_memory, enc.ec_parallel,
                            data[i * step:(i + 1) * step])
            self.seq = (self.seq + 1) & 0xffff
            out.append(packet)
            group.append(packet)
            if self.fec_group and (len(group) == self.fec_group or i == count - 1):
                parity = Packet(self.seq, frame_number, group[0].index, count, timestamp, PARITY,
                                enc.qp, False, False, len(group),
                                _xor([_fec_block(p) for p in group]))
                self.seq = (self.seq + 1) & 0xffff
                out.append(parity)
                group = []
        return out


def recover(parity, received):
    """Rebuild the single missing packet of a parity group.

    received: {fragment index: Packet} of the frame. Returns the packet or None.
    """
    first, size = parity.index, parity.ec
    members = range(first, first + size)
    missing = [i for i in members if i not in received]
    if len(missing) != 1:
        return None
    block = _xor([parity.payload] + [_fec_block(received[i]) for i in members if i in received])
    length, b10, b11 = struct.unpack_from('>HBB', block)
    if length > len(block) - FEC_PREFIX:
        return None
    return Packet(parity.seq, parity.frame, missing[0], parity.count, parity.timestamp, b10 >> 6,
                  b10 & 63, bool(b11 & 0x80), bool(b11 & 0x40), ((b11 >> 3) & 7) + 1,
                  block[FEC_PREFIX:FEC_PREFIX + length])


def wire_bytes(enc, roi=None, fec_group=0):
    """Bytes this frame costs on the wire: all packet headers, ROI map and parity."""
    return sum(len(p.tobytes()) for p in Packetizer(fec_group)(0, 0, enc, roi))


__all__ = ['Packet', 'Packetizer', 'recover', 'frame_payload', 'parse_frame_payload', 'wire_bytes',
           'HEADER', 'MTU', 'MAX_PAYLOAD', 'PARITY', 'INTRA', 'INTER', 'REFRESH']
