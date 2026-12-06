# coding: utf-8
"""
Receiving one participant's ROI video.

Per remote: packets -> jitter buffer / loss policy (roi-stream's Playout) -> ROI decoder
-> PictureBuffer, from which the render loop takes the picture whose capture instant has
reached the remote's audio playhead (lip sync), or the newest one when there is no audio.

Loss policy, as in roi-stream: XOR parity repairs one missing packet per group; a frame
still incomplete `jitter_ms` after a later one began to arrive is lost; from then on inter
frames are skipped, the last picture stays on screen and a refresh is requested (again
every 120 ms) until an intra or refresh frame arrives.

`pump()` runs on the shared decode thread, `on_packet()` on the event loop, the rest on
the render thread.
"""

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from . import protocol as P

log = logging.getLogger("video")

# The face waits for the voice it belongs to, but only so long: a translated voice can
# run seconds behind the picture, and past this the picture is shown live instead.
SYNC_MAX_HOLD_MS = 5000
PICTURE_KEEP = 160
REPORT_MS = 150.0


@dataclass
class Picture:
    t_ms: int                       # sender's capture clock (32-bit ms)
    frame: object                   # codec.frames.Frame
    capture: Optional[float]        # capture time on this machine's clock (ms), if known
    roi: Optional[np.ndarray]
    intra: bool


class PictureBuffer:
    """Decoded pictures waiting for their moment on the peer's audio playhead."""

    def __init__(self, maxlen: int = PICTURE_KEEP):
        self._q: "deque[Picture]" = deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self._released: Optional[int] = None

    def put(self, pic: Picture) -> None:
        with self._lock:
            if self._released is not None and P.diff_t_ms(pic.t_ms, self._released) <= 0:
                return
            self._q.append(pic)

    def take_due(self, playhead_t_ms: Optional[float], slack_ms: float,
                 max_hold_ms: float = SYNC_MAX_HOLD_MS) -> Optional[Picture]:
        """The newest picture the playhead has reached, else None. With no audio (or audio
        far behind the video) the newest picture is always due."""
        with self._lock:
            if not self._q:
                return None
            due = None
            if playhead_t_ms is None or P.diff_t_ms(self._q[-1].t_ms, int(playhead_t_ms)) > max_hold_ms:
                due = self._q[-1]
                self._q.clear()
            else:
                mark = int(playhead_t_ms)
                while self._q and P.diff_t_ms(self._q[0].t_ms, mark) <= slack_ms:
                    pic = self._q.popleft()
                    if due is None or P.diff_t_ms(pic.t_ms, due.t_ms) > 0:
                        due = pic
            if due is not None:
                self._released = due.t_ms
            return due

    def __len__(self):
        with self._lock:
            return len(self._q)


class RemoteVideo:
    def __init__(self, size, send_ctrl: Callable[[dict], None], jitter_ms: float = 40.0,
                 retry_ms: float = 120.0, finetuned=None):
        from stream import net
        from stream.jitter import Playout
        from stream.receiver import Stats
        self.net = net
        self.size = tuple(size)
        self.finetuned = finetuned
        self.send_ctrl = send_ctrl
        self.jitter_ms = jitter_ms
        self.playout = Playout(jitter_ms, retry_ms)
        self.stats = Stats()
        self.clock = net.ClockSync()
        self.buffer = PictureBuffer()
        self.lock = threading.Lock()
        self.decode_lock = threading.Lock()     # held while the decoder is in use
        self.receiver = None
        self.ready = False
        self.failed: Optional[str] = None
        self.last_packet: Optional[float] = None
        self.last_ping = 0.0
        self.last_report = 0.0
        self.decoded = 0
        self.decode_ms = 0.0
        self.frames_in = 0              # decoded pictures, for the fps figure
        self.roi_map: Optional[np.ndarray] = None
        self.size_seen: Optional[tuple] = None
        self.errors = 0
        self.on_picture = None          # worker processes hand pictures on instead of buffering
        self._fps = deque(maxlen=64)

    # ── setup (worker thread) ────────────────────────────────────────────────

    def adopt(self, receiver):
        """Use a decoder built earlier (no GPU stall now). Its state is reset by the first
        intra frame, which carries a complete ROI map."""
        self.receiver = receiver
        self.ready = True

    def load(self):
        """Build and warm up the decoder (a few seconds, GPU)."""
        try:
            from stream.codecs import make_receiver
            receiver = make_receiver("roi", self.size[0], self.size[1], finetuned=self.finetuned)
            receiver.warmup()
            self.receiver = receiver
            self.ready = True
        except Exception as exc:                       # noqa: BLE001
            self.failed = f"decoder failed: {exc}"
            log.exception("could not build the decoder")

    # ── input (event-loop thread) ────────────────────────────────────────────

    def on_packet(self, data: bytes):
        from stream.packets import Packet
        if not self.ready:
            return                      # nothing could be decoded yet; refresh asked for later
        try:
            packet = Packet.frombytes(data)
        except ValueError:
            return
        now = self.net.now_ms()
        transit = (now - self.clock.to_local(packet.timestamp, now)) if self.clock.ready else None
        self.stats.packet(now, packet, len(data), transit)
        with self.lock:
            self.last_packet = now
            self.playout.add(packet, now)

    def on_pong(self, t1: float, t2: int):
        now = self.net.now_ms()
        self.clock.add(t1, self.net.unwrap(t2, now, self.net.WRAP), now)

    # ── decode thread ────────────────────────────────────────────────────────

    def pump(self) -> bool:
        """Run the loss policy, decode whatever is due, keep the sender informed.
        Returns True if a picture was decoded."""
        from stream.jitter import DECODE
        from stream.packets import parse_frame_payload
        now = self.net.now_ms()
        self._housekeeping(now)
        if not self.ready:
            return False
        with self.decode_lock:
            return self._pump(now, DECODE, parse_frame_payload)

    def _pump(self, now, DECODE, parse_frame_payload) -> bool:
        if not self.ready:
            return False
        with self.lock:
            actions = self.playout.poll(now)
            request = self.playout.refresh_request(now)
        if request is not None:
            self.send_ctrl({"type": "refresh", "lost": request & 0xFFFF})
        worked = False
        for kind, item in actions:
            if kind != DECODE:
                continue
            t0 = self.net.now_ms()
            try:
                enc, wire = parse_frame_payload(item.head(), item.payload(), self.size)
                if (enc.width, enc.height) != self.size:
                    if not enc.is_intra:
                        raise RuntimeError("stream size changed without an intra frame")
                    self._resize((enc.width, enc.height))
                frame = self.receiver.decode(enc, wire)
            except Exception as exc:                   # noqa: BLE001 - lost frame; resynchronise
                self.errors += 1
                log.warning("frame %s: %s", item.number, exc)
                with self.lock:
                    self.playout.waiting = True
                    self.playout.lost_at = item.number
                continue
            self.decode_ms = 0.9 * self.decode_ms + 0.1 * (self.net.now_ms() - t0)
            capture = (self.clock.to_local(item.timestamp, item.completed)
                       if self.clock.ready else None)
            roi = self.receiver.roi_map
            self.roi_map = None if roi is None else roi.copy()
            pic = Picture(item.timestamp, frame, capture, self.roi_map, enc.is_intra)
            (self.on_picture or self.buffer.put)(pic)
            self.decoded += 1
            self._fps.append(time.monotonic())
            worked = True
        return worked

    def _resize(self, size):
        from stream.codecs import make_receiver
        log.info("stream is now %dx%d, rebuilding the decoder", *size)
        self.size = tuple(size)
        self.receiver = make_receiver("roi", size[0], size[1], finetuned=self.finetuned)
        self.receiver.warmup()

    def _housekeeping(self, now: float):
        if now - self.last_ping >= (500 if len(self.clock.samples) >= 5 else 100):
            self.last_ping = now
            self.send_ctrl({"type": "ping", "t1": now})
        if self.last_packet is not None and now - self.last_report >= REPORT_MS:
            self.last_report = now
            kbps, loss, queue_ms = self.stats.report(now)
            self.send_ctrl({"type": "report", "kbps": kbps, "loss": loss, "queue": queue_ms})

    # ── numbers for the tile ─────────────────────────────────────────────────

    def fps(self) -> float:
        now = time.monotonic()
        return sum(1 for t in self._fps if now - t <= 2.0) / 2.0

    def kbps(self) -> float:
        return self.stats.report(self.net.now_ms())[0] if self.last_packet else 0.0

    @property
    def frozen(self) -> bool:
        from stream.jitter import LOST  # noqa: F401
        return self.ready and self.playout.waiting and self.decoded > 0

    def counts(self) -> dict:
        return dict(self.playout.counts)

    def snapshot(self) -> dict:
        return {"decoded": self.decoded, "decode_ms": self.decode_ms, "fps": self.fps(),
                "kbps": self.kbps(), "frozen": self.frozen, "counts": self.counts(),
                "errors": self.errors}


# ── decoders in worker processes ─────────────────────────────────────────────
#
# This build of DCVC's CUDA extension crashes (access violation, intermittently, within seconds)
# once a process holds more than two codec instances, so the main process holds only the
# encoder and every remote participant is decoded in a process of its own. That also takes the
# decode work off the main process's GIL, and building a decoder can no longer freeze your video.

class DecoderWorker:
    """One worker process with a warmed-up decoder, reused from call partner to call partner."""

    def __init__(self, size, finetuned=None, jitter_ms=40.0):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        self.size = tuple(size)
        self.inq, self.outq = ctx.Queue(), ctx.Queue()
        self.ready = False
        self.failed: Optional[str] = None
        self.proxy: Optional["RemoteProxy"] = None
        self.alive = True
        from .worker import worker_main
        self.process = ctx.Process(target=worker_main, args=(self.inq, self.outq, self.size,
                                                             finetuned, jitter_ms), daemon=True)
        self.process.start()
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        import queue
        while self.alive:
            try:
                msg = self.outq.get(timeout=0.2)
            except queue.Empty:
                if not self.process.is_alive() and self.alive:
                    self.failed = self.failed or "decoder process died"
                    self.ready = False
                    log.error("decoder worker exited with code %s", self.process.exitcode)
                    return
                continue
            except (EOFError, OSError):
                return
            kind = msg[0]
            if kind == "ready":
                self.ready = True
            elif kind == "failed":
                self.failed = msg[1]
            elif self.proxy is not None:
                self.proxy.handle(msg)

    def close(self):
        self.alive = False
        try:
            self.inq.put(("stop",))
        except Exception:
            pass
        self.process.join(timeout=3.0)
        if self.process.is_alive():
            self.process.terminate()


class RemoteProxy:
    """The main process's view of a RemoteVideo that runs in a worker. Same surface the
    call window uses."""

    def __init__(self, worker: DecoderWorker, send_ctrl: Callable[[dict], None], size):
        self.worker, self.send_ctrl, self.size = worker, send_ctrl, tuple(size)
        self.buffer = PictureBuffer()
        self.stats: dict = {}
        self.decoded = 0
        self.decode_ms = 0.0
        worker.proxy = self
        worker.inq.put(("attach", self.size))

    # network side (event-loop thread)
    def on_packet(self, data: bytes):
        if self.worker.ready:
            self.worker.inq.put(("packet", data))

    def on_pong(self, t1: float, t2: int):
        self.worker.inq.put(("pong", t1, t2))

    # results from the worker (reader thread)
    def handle(self, msg):
        from codec.frames import Frame
        kind = msg[0]
        if kind == "ctrl":
            self.send_ctrl(msg[1])
        elif kind == "picture":
            _, t_ms, capture, data, w, h, roi, intra = msg
            self.buffer.put(Picture(t_ms, Frame.from_buffer(data, w, h), capture, roi, intra))
        elif kind == "stats":
            self.stats = msg[1]
            self.decoded = self.stats.get("decoded", 0)
            self.decode_ms = self.stats.get("decode_ms", 0.0)

    # for the tile
    @property
    def ready(self) -> bool:
        return self.worker.ready

    @property
    def failed(self) -> Optional[str]:
        return self.worker.failed

    def fps(self) -> float:
        return self.stats.get("fps", 0.0)

    def kbps(self) -> float:
        return self.stats.get("kbps", 0.0)

    @property
    def frozen(self) -> bool:
        return bool(self.stats.get("frozen"))

    def counts(self) -> dict:
        return self.stats.get("counts") or {"decode": 0, "lost": 0, "skipped": 0, "repaired": 0,
                                            "requests": 0}

    def close(self):
        """Give the worker back (it keeps its decoder for the next participant)."""
        self.worker.proxy = None
        try:
            self.worker.inq.put(("detach",))
        except Exception:
            pass


class WorkerPool:
    def __init__(self, size, finetuned=None, jitter_ms=40.0, prebuild=1):
        self.size, self.finetuned, self.jitter_ms = tuple(size), finetuned, jitter_ms
        self.workers: list = []
        self.lock = threading.Lock()
        for _ in range(prebuild):
            self.workers.append(DecoderWorker(self.size, finetuned, jitter_ms))

    def attach(self, send_ctrl: Callable[[dict], None]) -> RemoteProxy:
        with self.lock:
            worker = next((w for w in self.workers if w.proxy is None and w.failed is None
                           and w.process.is_alive()), None)
            if worker is None:
                worker = DecoderWorker(self.size, self.finetuned, self.jitter_ms)
                self.workers.append(worker)
            return RemoteProxy(worker, send_ctrl, self.size)

    def close(self):
        for w in self.workers:
            w.close()
