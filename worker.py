# coding: utf-8
"""
Decoder worker process (see video.DecoderWorker).

Receives ("attach", size) / ("packet", bytes) / ("pong", t1, t2) / ("detach",) / ("stop",),
runs a RemoteVideo (jitter buffer, loss policy, ROI decoder), and sends back
("ready",), ("ctrl", message for the sender), ("picture", ...) and ("stats", {...}).
"""
import logging
import queue
import time

log = logging.getLogger("worker")
STATS_EVERY_S = 0.2


def worker_main(inq, outq, size, finetuned, jitter_ms):
    from . import require_roi_stack
    require_roi_stack()
    from .video import RemoteVideo
    try:
        from stream.codecs import make_receiver
        receiver = make_receiver("roi", size[0], size[1], finetuned=finetuned)
        receiver.warmup()
    except Exception as exc:                                    # noqa: BLE001
        outq.put(("failed", f"decoder failed: {exc}"))
        return
    outq.put(("ready",))

    def on_picture(pic):
        f = pic.frame
        outq.put(("picture", pic.t_ms, pic.capture, f.tobytes(), f.width, f.height, pic.roi, pic.intra))

    video = None
    next_stats = 0.0
    while True:
        try:
            msg = inq.get(timeout=0.002)
        except queue.Empty:
            msg = None
        while msg is not None:
            kind = msg[0]
            if kind == "stop":
                return
            if kind == "attach":
                video = RemoteVideo(msg[1], lambda m: outq.put(("ctrl", m)), jitter_ms=jitter_ms,
                                    finetuned=finetuned)
                video.adopt(receiver)
                video.on_picture = on_picture
            elif kind == "detach":
                if video is not None:
                    receiver = video.receiver or receiver
                video = None
            elif video is not None and kind == "packet":
                video.on_packet(msg[1])
            elif video is not None and kind == "pong":
                video.on_pong(msg[1], msg[2])
            try:
                msg = inq.get_nowait()
            except queue.Empty:
                msg = None
        if video is not None:
            try:
                video.pump()
            except Exception:                                   # noqa: BLE001
                log.exception("decode loop")
            now = time.monotonic()
            if now >= next_stats:
                next_stats = now + STATS_EVERY_S
                outq.put(("stats", video.snapshot()))
