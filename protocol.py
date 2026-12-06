# coding: utf-8
"""
Wire format of the ROI conference datachannels.

  id 1  ctrl   reliable, ordered      JSON control messages
  id 3  video  unreliable, unordered  one roi-stream packet per message (stream/packets.py:
                                      12-byte header, <= 1200 bytes, XOR parity, ROI map
                                      inside the frame payload). Lost packets are not resent;
                                      the receiver asks for a refresh frame instead.

Control messages (all JSON objects with a "type"):

  hello    {name, client, size: [w, h]}              first message in each direction
  ping     {t1}          receiver -> sender          clock sync, t1 in receiver ms
  pong     {t1, t2}      sender -> receiver          t2 = sender's capture clock (ms, 32 bit)
  report   {kbps, loss, queue}  receiver -> sender   what the link delivers, every ~150 ms
  refresh  {lost}        receiver -> sender          please send an intra frame
  bye      {}

Timestamps in video packets and in Opus voice packets are the same clock, the
sender's `time.monotonic()` in ms modulo 2**32, so video renders against the voice
that was heard (see client.py).
"""

import time


CH_CTRL, CH_VIDEO = 1, 3
CLIENT_ID = "roi-conf"


def diff_t_ms(a: int, b: int) -> int:
    """a - b for two 32-bit ms clocks, assuming the true gap is under ~24 days."""
    d = (a - b) & 0xFFFFFFFF
    return d - 0x100000000 if d >= 0x80000000 else d


def stamp_ms() -> int:
    """The conference clock: 32-bit milliseconds of this machine's monotonic clock."""
    return int(time.monotonic() * 1000) & 0xFFFFFFFF


def hello(name: str, size) -> dict:
    return {"type": "hello", "name": name, "client": CLIENT_ID, "size": list(size)}
