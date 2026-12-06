"""Coding of the importance map that travels with the video (no GPU or model needed).

    byte 0: mode (0 = run-length, 1 = packed 2 bits per block, 2 = changes only)
    byte 1: rows        byte 2: cols
    mode 0: one byte per run: value in bits 6-7, run length - 1 in bits 0-5
    mode 1: four blocks per byte
    mode 2: against the previous map, per changed run: number of unchanged blocks
            to skip (7 bits per byte, high bit = more), then one run byte as in
            mode 0. Blocks after the last run are unchanged.
The shortest is used, so a map never costs more than 2 bits per block. Mode 2 is
only offered when the caller passes the previous map; the receiver must hold that
same map, which the transport guarantees (after a loss nothing is decoded until a
refresh, and a refresh carries a full map).
"""
import numpy as np

RLE, PACKED, DELTA = 0, 1, 2
MAX_RUN = 64


def _runs(flat):
    """(start, value, length) of every run, split so that length <= MAX_RUN."""
    starts = np.flatnonzero(np.diff(flat, prepend=int(flat[0]) + 1))
    lengths = np.diff(np.append(starts, flat.size))
    for start, length in zip(starts, lengths):
        for offset in range(0, int(length), MAX_RUN):
            yield int(start) + offset, int(flat[start]), min(int(length) - offset, MAX_RUN)


def _varint(n):
    out = bytearray()
    while n > 127:
        out.append(128 | (n & 127))
        n >>= 7
    out.append(n)
    return out


def _delta(flat, previous):
    changed = np.where(flat != previous, flat, 255).astype(np.int16)
    out, done = bytearray(), 0
    for start, value, length in _runs(changed):
        if value == 255:
            continue
        out += _varint(start - done)
        out.append((value << 6) | (length - 1))
        done = start + length
    return out


def encode_map(roi_map, previous=None):
    roi_map = np.asarray(roi_map, np.uint8)
    rows, cols = roi_map.shape
    if rows > 255 or cols > 255:
        raise ValueError('map too large')
    if roi_map.max(initial=0) > 3:
        raise ValueError('levels must fit in 2 bits')
    flat = roi_map.ravel()
    runs = bytearray((value << 6) | (length - 1) for _, value, length in _runs(flat))
    padded = np.zeros((flat.size + 3) // 4 * 4, np.uint8)
    padded[:flat.size] = flat
    quad = padded.reshape(-1, 4)
    packed = (quad[:, 0] | (quad[:, 1] << 2) | (quad[:, 2] << 4) | (quad[:, 3] << 6)).tobytes()
    best = (RLE, bytes(runs)) if len(runs) <= len(packed) else (PACKED, packed)
    if previous is not None and np.shape(previous) == roi_map.shape:
        delta = _delta(flat, np.asarray(previous, np.uint8).ravel())
        if len(delta) < len(best[1]):
            best = (DELTA, bytes(delta))
    return bytes((best[0], rows, cols)) + best[1]


def decode_map(payload, previous=None):
    mode, rows, cols = payload[0], payload[1], payload[2]
    body = np.frombuffer(payload, np.uint8, offset=3)
    if mode == RLE:
        flat = np.repeat(body >> 6, (body & 63).astype(np.int64) + 1)
    elif mode == PACKED:
        flat = np.stack([(body >> s) & 3 for s in (0, 2, 4, 6)], axis=1).ravel()[:rows * cols]
    elif mode == DELTA:
        if previous is None or np.shape(previous) != (rows, cols):
            raise ValueError('map changes received without the map they refer to')
        flat = np.array(previous, np.uint8).ravel()
        pos = i = 0
        data = payload[3:]
        while i < len(data):
            skip = shift = 0
            while i < len(data) and data[i] & 128:
                skip |= (data[i] & 127) << shift
                shift += 7
                i += 1
            if i + 1 >= len(data):
                raise ValueError('corrupt map')
            skip |= data[i] << shift
            run = data[i + 1]
            i += 2
            pos += skip
            length = (run & 63) + 1
            if pos + length > flat.size:
                raise ValueError('corrupt map')
            flat[pos:pos + length] = run >> 6
            pos += length
    else:
        raise ValueError('unknown map coding')
    if flat.size != rows * cols:
        raise ValueError('corrupt map')
    return flat.reshape(rows, cols).astype(np.uint8)
