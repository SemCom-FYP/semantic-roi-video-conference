# coding: utf-8
"""
Sending your video: camera (or a test source) -> ROI analysis -> ROI codec -> packets
-> every peer.

One coded stream serves the whole room, the same bytes to everyone, so the encoder state
is single and every receiver holds a matching decoder. Pipeline, one thread each:

    capture -> analyse (semantic ROI, CPU) -> encode + packetise + broadcast (GPU)

Control: the slowest/lossiest peer drives the rate (reports are merged: lowest received
rate, highest loss and queueing delay), any peer's refresh request makes the next frame
an intra frame, and so does a newcomer. A safety intra frame goes out every few seconds.
Parity is added automatically while any peer reports loss.
"""

import logging
import queue
import threading
import time
from typing import Callable, Optional

import numpy as np

from fomm_conference.peer import RateMeter

from . import protocol as P

log = logging.getLogger("sender")

END = object()
REPORT_FRESH_MS = 1500.0


class CameraSource:
    """Webcam, newest frame only, fitted to the coded size (centre crop + resize)."""

    live = True

    def __init__(self, index: int, width: int, height: int):
        from fomm_conference.media import CameraReader
        self.reader = CameraReader(index, 1280 if width > 640 else 640, 720 if width > 640 else 480)
        self.width, self.height = width, height
        self.last_bgr: Optional[np.ndarray] = None

    def read(self):
        from codec.frames import Frame
        from stream.sources import _fit
        bgr = self.reader.read()
        if bgr is None:
            return None
        self.last_bgr = bgr
        return Frame.from_bgr(_fit(bgr, self.width, self.height))

    def close(self):
        self.reader.close()


class StreamSource:
    """Any roi-stream source (synthetic, clip, ffmpeg input), remembering the last picture."""

    def __init__(self, spec: str, width: int, height: int, fps: int):
        from stream.sources import open_source
        self.inner = open_source(spec, width, height, fps, loop=True, frames=None)
        self.live = self.inner.live
        self.last_bgr: Optional[np.ndarray] = None

    def read(self):
        frame = self.inner.read()
        if frame is not None:
            self.last_bgr = frame.to_bgr()
        return frame

    def close(self):
        self.inner.close()


def open_source(args):
    width, height = args.size
    if args.source in ("camera", None) or str(args.source).startswith("camera:"):
        index = int(str(args.source).partition(":")[2] or args.camera)
        return CameraSource(index, width, height)
    return StreamSource(args.source, width, height, args.fps)


class VideoSender:
    def __init__(self, args, source, broadcast: Callable[[list, bool], None]):
        """broadcast(packets: list[bytes], intra: bool) is called from the encode thread."""
        from codec.roi_dcvc import grid_shape
        from stream import net
        from stream.codecs import make_sender
        from stream.packets import Packetizer
        from stream.rate import RateController
        self.net = net
        self.args, self.source, self.broadcast = args, source, broadcast
        self.width, self.height = args.size
        self.codec = make_sender("roi", self.width, self.height, finetuned=args.finetuned,
                                 person=args.person, interval=args.roi_interval)
        self.rate = RateController(args.kbps, qp=args.qp, fps=args.fps, adaptive=args.adaptive,
                                   max_kbps=args.max_kbps)
        if self.rate.estimator is not None:
            # A quiet picture delivers few bits however good the link is; without a floor a
            # congestion false alarm would pin the estimate to that trickle.
            self.rate.estimator.low = min(args.min_kbps, args.kbps)
        self.hold_until = 0.0                   # ignore reports until then (after a stall)
        self.last_sent = None
        self.packetizer = Packetizer(0)
        self.zero_map = np.zeros(grid_shape(self.height, self.width), np.uint8)
        self.roi_on = not getattr(args, 'no_roi', False)   # off = plain DCVC through the same pipeline

        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.threads: list = []
        self.reports: dict = {}                 # peer id -> (time ms, kbps, loss, queue)
        self.loss = 0.0
        self.number = 0
        self.last_intra = -1
        self.refresh_for: Optional[int] = None
        self.requests = 0
        self.dropped = 0
        self.tx = RateMeter()
        self.last_qp = args.qp
        self.last_profile = 0
        self.roi_ms = self.encode_ms = 0.0
        self.last_roi_map: Optional[np.ndarray] = None
        self.intra_count = 0
        self.peers_seen = 0

    # ── lifecycle ────────────────────────────────────────────────────────────

    def warmup(self):
        self.codec.warmup()

    def start(self):
        raw, analysed = queue.Queue(maxsize=1), queue.Queue(maxsize=1)
        for target, args in ((self._capture_loop, (raw,)), (self._analyse_loop, (raw, analysed)),
                             (self._encode_loop, (analysed,))):
            t = threading.Thread(target=target, args=args, daemon=True)
            t.start()
            self.threads.append(t)

    def close(self):
        self.stop.set()
        for t in self.threads:
            t.join(timeout=2.0)
        try:
            self.source.close()
        except Exception:
            pass

    # ── control input (any thread) ───────────────────────────────────────────

    def peer_report(self, peer_id: str, kbps: float, loss: float, queue_ms: float):
        now = self.net.now_ms()
        with self.lock:
            self.reports[peer_id] = (now, kbps, loss, queue_ms)
            if time.monotonic() < self.hold_until:
                return                          # we were not sending: the numbers say nothing about the link
            fresh = [r for r in self.reports.values() if now - r[0] <= REPORT_FRESH_MS]
            if not fresh:
                return
            worst_loss = max(r[2] for r in fresh)
            self.loss = 0.7 * self.loss + 0.3 * worst_loss
            self.rate.report(now, min(r[1] for r in fresh), worst_loss, max(r[3] for r in fresh))

    def request_refresh(self, lost16: int):
        with self.lock:
            lost = self.net.unwrap(lost16, self.number, 1 << 16)
            self.requests += 1
            if lost >= self.last_intra:     # an older loss is already being repaired
                self.refresh_for = lost

    def force_intra(self):
        """A new peer needs a picture it can start from."""
        with self.lock:
            self.refresh_for = self.number
            self.peers_seen += 1

    def drop_peer(self, peer_id: str):
        with self.lock:
            self.reports.pop(peer_id, None)

    def set_roi(self, on: bool):
        self.roi_on = on

    # ── threads ──────────────────────────────────────────────────────────────

    def _capture_loop(self, out):
        period = 1.0 / self.args.fps
        due = time.monotonic()
        while not self.stop.is_set():
            now = time.monotonic()
            if now < due:
                time.sleep(min(period, due - now))
                continue
            due = max(due + period, now - period)
            frame = self.source.read()
            if frame is None:
                continue
            item = (P.stamp_ms(), frame)
            while True:
                try:
                    out.put_nowait(item)
                    break
                except queue.Full:                      # stay live: drop the oldest picture
                    try:
                        out.get_nowait()
                        self.dropped += 1
                    except queue.Empty:
                        pass
        out.put(END)

    def _analyse_loop(self, source, out):
        while not self.stop.is_set():
            try:
                item = source.get(timeout=0.2)
            except queue.Empty:
                continue
            if item is END:
                break
            stamp, frame = item
            t0 = time.perf_counter()
            roi_map = self.codec.analyse(frame) if self.roi_on else self.zero_map
            if roi_map is None:
                roi_map = self.zero_map
            out.put((stamp, frame, roi_map, (time.perf_counter() - t0) * 1000))
        out.put(END)

    def _fec_group(self):
        return self.args.fec_size if self.loss > 0.005 else 0

    def _encode_loop(self, source):
        args = self.args
        last_intra_time = None
        index = 0
        while not self.stop.is_set():
            try:
                item = source.get(timeout=0.2)
            except queue.Empty:
                continue
            if item is END:
                break
            stamp, frame, roi_map, roi_ms = item
            index += 1
            now = time.monotonic()
            with self.lock:
                intra = (last_intra_time is None or self.refresh_for is not None
                         or (args.intra_seconds and now - last_intra_time >= args.intra_seconds))
                qp, profile = self.rate.qp, self.rate.profile
                skip = self.rate.skip_alternate and index % 2 == 1 and not intra
            if skip:
                continue
            if not self.roi_on:
                profile, roi_map = 0, self.zero_map
            try:
                t0 = time.perf_counter()
                enc, wire = self.codec.encode(frame, roi_map, qp, profile, bool(intra))
                encode_ms = (time.perf_counter() - t0) * 1000
            except Exception:                           # noqa: BLE001 - never kill the sender
                log.exception("encode failed; sending an intra frame next")
                with self.lock:
                    self.refresh_for = self.number
                continue
            with self.lock:
                if enc.is_intra:
                    self.last_intra = self.number
                    self.refresh_for = None
                    last_intra_time = now
                    self.intra_count += 1
                self.packetizer.fec_group = self._fec_group()
                number = self.number
                self.number += 1
            packets = [p.tobytes() for p in self.packetizer(number, stamp, enc, wire)]
            total = sum(len(p) for p in packets)
            parity = sum(len(p) for p in packets if (p[10] >> 6) == 3)   # frame type 3 = parity
            with self.lock:
                self.rate.parity_share = 0.9 * self.rate.parity_share + 0.1 * parity / max(1, total - parity)
                self.rate.frame(self.net.now_ms(), total - parity, enc.is_intra)
            self.tx.add(total)
            self.last_qp, self.last_profile = qp, profile if self.roi_on else 0
            self.roi_ms = 0.9 * self.roi_ms + 0.1 * roi_ms
            self.encode_ms = 0.9 * self.encode_ms + 0.1 * encode_ms
            self.last_roi_map = roi_map
            self.broadcast(packets, bool(enc.is_intra))
            sent_at = time.monotonic()
            if self.last_sent is not None and sent_at - self.last_sent > 0.4:
                self.hold_until = sent_at + 1.5     # e.g. a new decoder held the GPU
                log.info("video stalled for %.1f s; ignoring reports for 1.5 s", sent_at - self.last_sent)
            self.last_sent = sent_at

    # ── numbers for the tile ─────────────────────────────────────────────────

    def stats(self) -> dict:
        budget = self.rate.budget_kbps
        return {"fps": self.tx.pps(), "kbps": self.tx.kbps(), "qp": self.last_qp,
                "profile": self.last_profile if self.roi_on else 0,
                "budget": budget, "roi_ms": self.roi_ms, "encode_ms": self.encode_ms,
                "loss": self.loss, "intra": self.intra_count, "requests": self.requests,
                "dropped": self.dropped, "fec": self.packetizer.fec_group,
                "halved": self.rate.skip_alternate}
