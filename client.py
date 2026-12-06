# coding: utf-8
"""
Conference participant using the semantic ROI video codec.

    python -m roi_conference.client --room demo --name Alice
    python -m roi_conference.client --room demo --name Bob --source clip.yuv --size 832x480

Threading mirrors fomm_conference: aiortc owns an asyncio loop on a background thread, Qt
(PySide6) owns the main thread, and torch work never touches the loop:

    capture -> ROI analysis -> encode+packetise ........ VideoSender threads
    decode thread  : every remote's loss policy and ROI decoder (one GPU, taken in turns)
    render thread  : picks the picture whose capture instant has reached that peer's audio
    event loop     : signaling, WebRTC datachannels, Opus relay

A/V sync: audio is the master clock. Video packets and voice packets carry the sender's
capture time (same clock), so a decoded picture waits in a per-peer buffer until the moment
it was captured comes up on that peer's audio playhead.
"""

import argparse
import asyncio
import logging
import os
import queue
import signal
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from aiortc import RTCIceServer

from . import protocol as P
from .overlay import draw_roi
from .peer import DEFAULT_STUN, RateMeter, RoiPeer, build_ice_servers
from .signaling import DEFAULT_PORT, SignalingClient

log = logging.getLogger("client")

WINDOW_TITLE = "ROI Neural Video Conference"
DEFAULT_SIGNALING = f"ws://127.0.0.1:{DEFAULT_PORT}/ws"
AV_SYNC_SLACK_MS = 10
VOICE_BUFFER_S = 30.0
MIC_CHUNK_MS = 20
CAPTION_HOLD_S = 5.0
CAPTION_KEEP = 3
NO_VIDEO_TIMEOUT_S = 2.0         # a peer whose video stops is marked, not left frozen silently


class CaptionTrack:
    """The translated text of one participant's recent speech."""

    def __init__(self):
        self._lock = threading.Lock()
        self._parts: dict = {}
        self._until = 0.0

    def update(self, utterance: int, text: str):
        with self._lock:
            now = time.monotonic()
            if now > self._until:
                self._parts.clear()
            self._parts[utterance] = text.strip()
            while len(self._parts) > CAPTION_KEEP:
                del self._parts[next(iter(self._parts))]
            self._until = now + CAPTION_HOLD_S

    def keep_alive(self):
        with self._lock:
            now = time.monotonic()
            if now <= self._until:
                self._until = now + CAPTION_HOLD_S

    def text(self) -> str:
        with self._lock:
            return "" if time.monotonic() > self._until else " ".join(self._parts.values())


@dataclass
class RemoteState:
    peer_id: str
    name: str
    video: object = None                       # video.RemoteVideo
    status: str = "connecting…"
    av_sync: object = None
    voice_translated: bool = False
    captions: CaptionTrack = field(default_factory=CaptionTrack)
    last_bgr: Optional[np.ndarray] = None
    last_roi: Optional[np.ndarray] = None
    last_shown: float = 0.0                    # perf_counter of the newest picture shown
    latency_ms: Optional[float] = None
    sync_drift_ms: float = 0.0
    frames_rendered: int = 0


class ConferenceApp:
    def __init__(self, args):
        from . import require_roi_stack
        require_roi_stack()
        self.args = args
        self.running = True
        self.started = time.monotonic()
        self.peers: dict[str, RoiPeer] = {}
        self.remotes: dict[str, RemoteState] = {}
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.signaling: Optional[SignalingClient] = None
        self._relay_task = None
        self._tx_audio = RateMeter()
        self._notices: "queue.Queue[str]" = queue.Queue()
        self.show_roi = args.show_roi
        self.self_view = "decoded"
        self.snapshot_done = False

        self.ice_servers = _ice_servers(args)
        print(f"  ICE: {_describe_ice(self.ice_servers)}")

        from stream import net
        self.net = net
        self.sender = None
        if args.camera >= 0 or args.source != "camera":
            from .sender import VideoSender, open_source
            print(f"Loading the ROI codec at {args.size[0]}x{args.size[1]} ...")
            source = open_source(args)
            self.sender = VideoSender(args, source, self._broadcast)
            self.sender.warmup()
        else:
            print("  listen-only: no camera, nothing is sent")

        # Every remote participant is decoded in a worker process of its own (see video.py for why).
        from .video import WorkerPool
        print(f"  starting {args.prebuild} decoder process(es) ...")
        self.pool = WorkerPool(args.size, args.finetuned, args.jitter, prebuild=args.prebuild)
        self.loopback = None                            # your own stream, decoded, for the preview
        self.loopback_state = None
        self.preview_wanted = args.preview_self

        self.relay = None
        self.speaker = None
        self.mic = None
        if not args.no_audio:
            from fomm_conference.audio_relay import AudioRelay, lang_name
            from fomm_conference.media import SpeakerMixer
            from fomm_conference.opus_codec import SAMPLE_RATE
            print(f"  audio: Opus {args.opus_kbps:g} kbps via {args.translate_server}")
            print(f"  language: you speak {lang_name(args.speaks)}, you hear "
                  f"{lang_name(args.hear) if args.hear else 'original voices'}")
            self.relay = AudioRelay(
                args.translate_server, args.room, args.name, speaks=args.speaks,
                hear=args.hear or None, token=args.translate_token,
                bitrate_kbps=args.opus_kbps, transport=args.voice_transport,
                ice_servers=self.ice_servers, on_voice=self._on_voice,
                on_tx=self._tx_audio.add, on_rx=self._on_voice_rx,
                on_caption=self._on_caption, on_notice=self._notices.put)
            self.speaker = SpeakerMixer(SAMPLE_RATE, device=args.output_device)

    # ── threads ──────────────────────────────────────────────────────────────

    def start_workers(self):
        if self.sender is not None:
            self.sender.start()
        threading.Thread(target=self._render_loop, daemon=True).start()
        if self.preview_wanted and self.sender is not None:
            self.set_preview(True)
        if self.relay is not None:
            from fomm_conference.media import MicReader, probe_input_rate
            self.speaker.start()
            rate = probe_input_rate(self.args.input_device)
            self.relay.mic_rate = rate
            self.mic = MicReader(self._on_mic_chunk, chunk_samples=int(rate * MIC_CHUNK_MS / 1000),
                                 device=self.args.input_device, sample_rate=rate)
            self.mic.start()
            print(f"  mic: {self.mic.name} @ {self.mic.sample_rate} Hz, {MIC_CHUNK_MS} ms chunks")

    def _render_loop(self):
        """Take, per peer, the picture that is due on its audio playhead."""
        while self.running:
            work = False
            for remote in self._all_remotes():
                video = remote.video
                if video is None:
                    continue
                pic = video.buffer.take_due(remote.av_sync.playhead_t_ms(), AV_SYNC_SLACK_MS)
                if pic is None:
                    continue
                work = True
                try:
                    remote.last_bgr = pic.frame.to_bgr()
                except Exception:                      # noqa: BLE001
                    log.exception("[%s] conversion failed", remote.name)
                    continue
                remote.last_roi = pic.roi
                remote.last_shown = time.perf_counter()
                remote.frames_rendered += 1
                if pic.capture is not None:
                    latency = self.net.now_ms() - pic.capture
                    remote.latency_ms = (latency if remote.latency_ms is None
                                         else 0.9 * remote.latency_ms + 0.1 * latency)
                shown = remote.av_sync.playhead_t_ms()
                if shown is not None:
                    remote.sync_drift_ms = P.diff_t_ms(pic.t_ms, int(shown))
                remote.status = ""
            if not work:
                time.sleep(0.003)

    # ── video out ────────────────────────────────────────────────────────────

    def _all_remotes(self):
        remotes = list(self.remotes.values())
        if self.loopback_state is not None:
            remotes.append(self.loopback_state)
        return remotes

    def set_preview(self, on: bool):
        """Decode your own stream as the others will, to see what they see."""
        from fomm_conference.media import AVSync
        if self.sender is None:
            return
        if not on:
            state, self.loopback_state, self.loopback = self.loopback_state, None, None
            if state is not None and state.video is not None:
                state.video.close()
            return
        if self.loopback is not None:
            return

        def ctrl(msg):
            kind = msg.get("type")
            if kind == "refresh":
                self.sender.request_refresh(int(msg["lost"]))
            elif kind == "ping":                         # same machine, same clock
                video.on_pong(float(msg["t1"]), P.stamp_ms())
            # reports are not fed to the rate controller: this is not a link

        video = self.pool.attach(ctrl)
        self.loopback = video
        self.loopback_state = RemoteState("self", self.args.name, video, av_sync=AVSync())
        self.sender.force_intra()                        # the preview starts from a key frame

    def _broadcast(self, packets: list, intra: bool):
        """Encode thread -> every peer, on the event loop."""
        loop = self.loopback
        if loop is not None:
            for data in packets:
                loop.on_packet(data)
        if self.loop is not None and self.running:
            try:
                self.loop.call_soon_threadsafe(self._send_all, packets)
            except RuntimeError:                       # the loop closed while leaving
                pass

    def _send_all(self, packets: list):
        for peer in list(self.peers.values()):
            if peer.ready:
                _swallow(peer.send_video, packets)

    def _send_ctrl(self, peer_id: str, message: dict):
        if self.loop is None:
            return

        def send():
            peer = self.peers.get(peer_id)
            if peer is not None:
                _swallow(peer.send_ctrl, message)
        self.loop.call_soon_threadsafe(send)

    # ── audio (as in fomm_conference) ────────────────────────────────────────

    def _on_mic_chunk(self, pcm: np.ndarray):
        # The callback fires when the block has been captured, so "now" is its end;
        # the wire timestamp marks its first sample, the one heard first.
        span_ms = pcm.size / self.mic.sample_rate * 1000
        t_ms = int(time.monotonic() * 1000 - span_ms) & 0xFFFFFFFF
        self.relay.send_mic(pcm, t_ms)

    def _on_voice(self, peer_id: str, t_ms: int, pcm: np.ndarray, translated: bool):
        if self.speaker is None:
            return
        remote = self.remotes.get(peer_id)
        if remote is not None:
            if translated != remote.voice_translated:
                remote.voice_translated = translated
                self.speaker.drop(peer_id)
            delay_ms = self.speaker.backlog_ms(peer_id) + self.speaker.output_latency_ms
            remote.av_sync.note_audio_push(t_ms, delay_ms)
        self.speaker.push(peer_id, pcm, cap_s=VOICE_BUFFER_S if translated else None)

    def _on_voice_rx(self, peer_id: str, nbytes: int):
        peer = self.peers.get(peer_id)
        if peer is not None:
            peer.stats_rx.add_audio(nbytes)

    def _on_caption(self, peer_id: str, utterance: int, text: str):
        remote = self.remotes.get(peer_id)
        if remote is not None:
            remote.captions.update(utterance, text)

    # ── peer lifecycle ───────────────────────────────────────────────────────

    def _attach_handlers(self, peer: RoiPeer):
        from fomm_conference.media import AVSync
        pid = peer.peer_id
        video = self.pool.attach(lambda msg, pid=pid: self._send_ctrl(pid, msg))
        remote = self.remotes.setdefault(pid, RemoteState(pid, peer.name, video, av_sync=AVSync()))
        remote.status = "waiting for video…"

        def on_video(_pid, data):
            video.on_packet(data)

        def on_ctrl(_pid, msg):
            kind = msg.get("type")
            if kind == "ping":
                _swallow(peer.send_ctrl, {"type": "pong", "t1": msg.get("t1"), "t2": P.stamp_ms()})
            elif kind == "pong":
                video.on_pong(float(msg["t1"]), int(msg["t2"]))
            elif kind == "report" and self.sender is not None:
                self.sender.peer_report(pid, float(msg["kbps"]), float(msg["loss"]),
                                        float(msg["queue"]))
            elif kind == "refresh" and self.sender is not None:
                self.sender.request_refresh(int(msg["lost"]))
            elif kind == "hello":
                remote.name = msg.get("name", remote.name)
                size = tuple(msg.get("size") or ())
                if size and size != video.size:
                    log.info("[%s] sends %dx%d (we expected %dx%d)", remote.name, *size, *video.size)
                log.info("[%s] hello (%s)", remote.name, msg.get("client", "?"))
            elif kind == "bye":
                remote.status = "left"

        def on_state(_pid, state):
            if state in ("failed", "closed", "disconnected"):
                remote.status = state

        def on_open(_pid):
            _swallow(peer.send_ctrl, P.hello(self.args.name, self.args.size))
            if self.sender is not None:
                self.sender.force_intra()          # the newcomer needs a picture to start from
            log.info("[%s] channels open", peer.name)

        peer.on_video, peer.on_ctrl, peer.on_state, peer.on_open = on_video, on_ctrl, on_state, on_open
        return remote

    async def _add_peer(self, peer_id: str, name: str, is_offerer: bool):
        if peer_id in self.peers:
            return self.peers[peer_id]
        peer = RoiPeer(peer_id, name, is_offerer, self.signaling.signal, ice_servers=self.ice_servers)
        self.peers[peer_id] = peer
        self._attach_handlers(peer)
        if is_offerer:
            await peer.start_offer()
        return peer

    async def _remove_peer(self, peer_id: str):
        peer = self.peers.pop(peer_id, None)
        remote = self.remotes.pop(peer_id, None)
        if remote is not None and remote.video is not None:
            remote.video.close()                        # the worker keeps its decoder for the next one
        if self.sender is not None:
            self.sender.drop_peer(peer_id)
        if self.speaker is not None:
            self.speaker.drop(peer_id)
        if peer is not None:
            await peer.close()

    async def _async_main(self):
        self.loop = asyncio.get_running_loop()
        self.signaling = SignalingClient(self.args.signaling, self.args.room, self.args.name)

        async def on_peers(peers):
            print(f"Joined room '{self.args.room}' as {self.args.name} ({len(peers)} already present)")
            if self.relay is not None and self.relay.loop is None:
                self.relay.attach(self.loop, self.signaling.peer_id)
                self._relay_task = asyncio.create_task(self.relay.run())
            for p in peers:
                await self._add_peer(p["id"], p["name"], is_offerer=True)

        async def on_peer_joined(p):
            print(f"{p['name']} joined")
            await self._add_peer(p["id"], p["name"], is_offerer=False)

        async def on_peer_left(pid):
            name = self.remotes[pid].name if pid in self.remotes else pid
            print(f"{name} left")
            await self._remove_peer(pid)

        async def on_signal(src, data):
            peer = self.peers.get(src)
            if peer is None:
                peer = await self._add_peer(src, src, is_offerer=False)
            await peer.handle_signal(data)

        self.signaling.on_peers, self.signaling.on_peer_joined = on_peers, on_peer_joined
        self.signaling.on_peer_left, self.signaling.on_signal = on_peer_left, on_signal

        await self.signaling.connect()
        runner = asyncio.create_task(self.signaling.run())
        while self.running:
            await asyncio.sleep(0.1)
        runner.cancel()
        for peer in list(self.peers.values()):
            _swallow(peer.send_ctrl, {"type": "bye"})
        if self.relay is not None:
            await self.relay.close()
            if self._relay_task is not None:
                self._relay_task.cancel()
        for pid in list(self.peers):
            await self._remove_peer(pid)
        await self.signaling.close()

    # ── numbers and tiles ────────────────────────────────────────────────────

    def _check_deadline(self):
        if self.args.duration and time.monotonic() - self.started >= self.args.duration:
            self.running = False

    def summary(self) -> str:
        parts = []
        if self.sender is not None:
            s = self.sender.stats()
            parts.append(f"TX {s['kbps']:.0f} kbps {s['fps']:.0f} fps qp {s['qp']} profile {s['profile']} "
                         f"roi {s['roi_ms']:.1f} ms enc {s['encode_ms']:.1f} ms loss {s['loss']:.3f} "
                         f"intra {s['intra']} refresh {s['requests']}")
        for r in list(self.remotes.values()):
            v = r.video
            if v is None:
                continue
            c = v.counts()
            lat = "n/a" if r.latency_ms is None else f"{r.latency_ms:.0f} ms"
            parts.append(f"RX[{r.name}] {v.kbps():.0f} kbps {v.fps():.0f} fps latency {lat} "
                         f"decoded {v.decoded} lost {c['lost']} skipped {c['skipped']} "
                         f"repaired {c['repaired']} dec {v.decode_ms:.1f} ms")
        return " | ".join(parts) or "alone in the room"

    def _decoded_to_bgr(self, frame):
        return frame.to_bgr() if frame is not None else None

    def _self_tile(self, ui):
        s = self.sender
        if s is None:
            return ui.Tile(title=f"{self.args.name} (you)", image=None, status="listen-only",
                           accent=ui.AMBER)
        camera = s.source.last_bgr
        decoded = None
        lb = self.loopback_state
        if lb is not None and lb.last_bgr is not None:
            decoded = lb.last_bgr
            if self.show_roi:
                decoded = draw_roi(decoded, lb.last_roi)
        elif self.show_roi and camera is not None and s.last_roi_map is not None:
            import cv2
            camera = draw_roi(cv2.resize(camera, (s.width, s.height)), s.last_roi_map)
        st = s.stats()
        subtitle = (f"{st['fps']:.0f} fps  {st['kbps']:.0f} kbps"
                    + (f" of {st['budget']:.0f}" if st['budget'] else "")
                    + f"  qp {st['qp']}  roi {st['roi_ms']:.0f} ms  enc {st['encode_ms']:.0f} ms")
        if st["fec"]:
            subtitle += "  FEC on"
        if decoded is not None and self.self_view == "decoded":
            image, inset, badge, inset_label = decoded, camera, "Decoded · what others see", "camera"
        else:
            image, inset = camera, decoded
            badge = "Camera" if self.args.source == "camera" else "Video source"
            inset_label = "decoded"
        if not s.roi_on:
            badge += " · ROI off (plain DCVC)"
        return ui.Tile(title=f"{self.args.name} (you)", image=image, subtitle=subtitle,
                       status="starting camera…", accent=ui.GREEN if camera is not None else ui.AMBER,
                       inset=inset, inset_label=inset_label,
                       badge=badge if image is not None else "")

    def _remote_tile(self, ui, remote: RemoteState):
        video = remote.video
        peer = self.peers.get(remote.peer_id)
        image = remote.last_bgr
        if image is not None and self.show_roi:
            image = draw_roi(image, remote.last_roi)
        subtitle, badge, badge_colour = "", "", ui.RED
        if video is not None and peer is not None:
            c = video.counts()
            lat = "" if remote.latency_ms is None else f"  latency {remote.latency_ms:.0f} ms"
            sync = ""
            if remote.av_sync.playhead_t_ms() is not None:
                sync = f"  a/v sync {remote.sync_drift_ms:+.0f} ms"
            subtitle = (f"{video.fps():.0f} fps  {video.kbps():.0f} kbps{lat}  lost {c['lost']}"
                        f"  repaired {c['repaired']}{sync}")
            if remote.voice_translated:
                subtitle += f"  → {self.args.hear}"
            if video.frozen:
                badge = "Frozen · waiting for a refresh frame"
            elif (remote.last_shown and time.perf_counter() - remote.last_shown > NO_VIDEO_TIMEOUT_S):
                badge = "No video"
        if (remote.voice_translated and self.speaker is not None
                and self.speaker.backlog_ms(remote.peer_id) > 0):
            remote.captions.keep_alive()
        status = remote.status or "waiting…"
        if video is not None and not video.ready:
            status = video.failed or "loading decoder…"
        return ui.Tile(title=remote.name, image=image, subtitle=subtitle, badge=badge,
                       badge_color=badge_colour, caption=remote.captions.text(),
                       status=status,
                       accent=ui.GREEN if image is not None else ui.AMBER)

    def _controls(self, ui) -> list:
        s = self.sender
        controls = []
        if s is not None:
            controls.append(ui.Control("R", f"ROI coding: {'on' if s.roi_on else 'off'}", "roi",
                                       "toggle_on" if s.roi_on else "default"))
            on = self.loopback is not None
            label = ("Preparing…" if on and not self.loopback.ready
                     else f"Self preview: {'on' if on else 'off'}")
            controls.append(ui.Control("P", label, "preview", "toggle_on" if on else "default"))
            if on:
                controls.append(ui.SELF_VIEW_CONTROL)
        controls.append(ui.Control("O", f"ROI overlay: {'on' if self.show_roi else 'off'}", "overlay",
                                   "toggle_on" if self.show_roi else "default"))
        controls.append(ui.Control("S", "Snapshot", "snapshot"))
        controls.append(ui.Control("Q", "Leave", "leave", "danger"))
        return controls

    # ── UI (main thread) ─────────────────────────────────────────────────────

    def ui_loop(self):
        from fomm_conference import ui
        args = self.args
        ref_kbps = ui.h264_reference_kbps(args.size[0], args.size[1], args.fps)
        win = None

        def refresh():
            self._check_deadline()
            if (args.snapshot and not self.snapshot_done
                    and time.monotonic() - self.started >= args.snapshot_after):
                self.snapshot_done = win.snapshot(args.snapshot) or True
                print(f"Saved {args.snapshot}")
            if not self.running:
                win.close()
                return None
            tiles = [self._self_tile(ui)] + [self._remote_tile(ui, r) for r in list(self.remotes.values())]
            tx = self.sender.tx.kbps() if self.sender else 0.0
            header = (f"TX per stream: video {tx:.1f} kbps + audio {self._tx_audio.kbps():.1f} kbps    "
                      f"ROI codec {args.size[0]}x{args.size[1]}@{args.fps}    "
                      f"(H.264 at this size would need ~{ref_kbps:.0f} kbps)")
            while not self._notices.empty():
                win.toast(self._notices.get_nowait())
            return ui.CallState(tiles, header, self._controls(ui))

        def on_action(action: str):
            s = self.sender
            if action == "leave":
                self.running = False
                win.close()
            elif action == "roi" and s is not None:
                s.set_roi(not s.roi_on)
                win.toast("ROI coding on" if s.roi_on else "ROI coding off: plain DCVC for everyone")
            elif action == "preview" and s is not None:
                self.set_preview(self.loopback is None)
                win.toast("Self preview on" if self.loopback is not None else "Self preview off")
            elif action == "overlay":
                self.show_roi = not self.show_roi
            elif action == "selfview":
                self.self_view = "camera" if self.self_view == "decoded" else "decoded"
            elif action == "snapshot":
                path = f"roi_conference_{int(time.time())}.png"
                win.toast(f"Saved {path}" if win.snapshot(path) else "Could not save the snapshot")

        win = ui.CallWindow(WINDOW_TITLE, args.room, args.tile, refresh, on_action)
        win.toast(f"Joined '{args.room}'", 3.0)
        ui.exec_window(win)

    def headless_loop(self):
        """No window: one status line per second until --duration or Ctrl-C."""
        watchdog = float(os.environ.get("ROI_HANG_DUMP", 0))   # debugging: stacks if we stop ticking
        if watchdog:
            import faulthandler
        try:
            while self.running:
                if watchdog:
                    faulthandler.dump_traceback_later(watchdog, repeat=False, file=sys.stderr)
                time.sleep(1.0)
                self._check_deadline()
                print(f"[{time.monotonic() - self.started:5.1f}s] {self.summary()}", flush=True)
        except KeyboardInterrupt:
            self.running = False

    # ── run ──────────────────────────────────────────────────────────────────

    def run(self):
        self.started = time.monotonic()          # --duration counts from the start of the call
        thread = threading.Thread(target=lambda: asyncio.run(self._async_main()), daemon=True)
        thread.start()
        self.start_workers()
        try:
            if self.args.headless:
                self.headless_loop()
            else:
                self.ui_loop()
        finally:
            self.running = False
            if self.sender is not None:
                self.sender.close()                    # before the loop goes away
            thread.join(timeout=5.0)
            self.pool.close()
            for part in (self.mic, self.speaker):
                if part is not None:
                    part.close()
            print("Left the room.")


def _ice_servers(args):
    servers = [RTCIceServer(urls=u) for u in (args.stun or [])]
    for url in (args.turn or []):
        if not args.turn_user or not args.turn_pass:
            log.warning("TURN server %s given without --turn-user/--turn-pass", url)
        servers.append(RTCIceServer(urls=url, username=args.turn_user, credential=args.turn_pass))
    return build_ice_servers(servers)


def _describe_ice(servers) -> str:
    if not servers:
        return "none (host candidates only: same subnet, no client isolation)"
    parts = []
    for s in servers:
        urls = s.urls if isinstance(s.urls, str) else ", ".join(s.urls)
        parts.append(f"{urls}{' (auth)' if s.username else ''}")
    return "; ".join(parts)


def _swallow(fn, *a):
    try:
        fn(*a)
    except Exception as exc:                            # noqa: BLE001
        log.debug("send failed: %s", exc)


def _size(text: str):
    w, h = text.lower().split("x")
    w, h = int(w), int(h)
    if w % 16 or h % 2:
        raise argparse.ArgumentTypeError("width must be a multiple of 16 and height even")
    return w, h


def _lang_code(value: str) -> str:
    code = value.strip().lower()
    return "" if code in ("original", "off", "none") else code


def parse_args(argv=None):
    from fomm_conference.audio_relay import DEFAULT_SERVER
    p = argparse.ArgumentParser(
        description="Video conference with the semantic ROI neural codec (DCVC-UF LD)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--name", "-n", default=None, help="display name (default: $USERNAME)")
    p.add_argument("--room", "-r", default=None,
                   help="room to join; without it (and without --headless) the lobby opens")
    p.add_argument("--lobby", action="store_true", help="always open the lobby, even with --room")
    p.add_argument("--signaling", default=DEFAULT_SIGNALING, help="signaling websocket URL")
    p.add_argument("--stun", nargs="*", default=[DEFAULT_STUN],
                   help="STUN URLs (pass with no values to disable, e.g. on one machine)")
    p.add_argument("--turn", nargs="*", default=[], help="TURN relay URLs")
    p.add_argument("--turn-user", default=os.environ.get("TURN_USER"))
    p.add_argument("--turn-pass", default=os.environ.get("TURN_PASS"))

    g = p.add_argument_group("video")
    g.add_argument("--camera", "-c", type=int, default=0,
                   help="camera index; -1 = listen only (nothing is sent) unless --source is given")
    g.add_argument("--source", default="camera",
                   help="camera, synthetic, a clip (.yuv/.y4m) or any ffmpeg input, instead of the webcam")
    g.add_argument("--size", type=_size, default=(640, 480),
                   help="coded picture size WxH; everyone in a room should use the same")
    g.add_argument("--fps", type=int, default=25)
    g.add_argument("--kbps", type=float, default=400.0, help="starting bitrate target")
    g.add_argument("--max-kbps", type=float, default=1500.0)
    g.add_argument("--adaptive", action=argparse.BooleanOptionalAction, default=True,
                   help="let the target follow what the receivers report")
    g.add_argument("--qp", type=int, default=32, help="starting quality index 0..63 (higher is better)")
    g.add_argument("--no-roi", action="store_true", help="start with ROI coding off (plain DCVC); toggle with R")
    g.add_argument("--finetuned", help="fine-tuned ROI checkpoint (every participant must use the same)")
    g.add_argument("--person", default="selfie", help="selfie, yolo11n, yolov8n or none")
    g.add_argument("--roi-interval", type=int, default=2, help="run the ROI models every N frames")
    g.add_argument("--intra-seconds", type=float, default=5.0, help="safety refresh period, 0 = off")
    g.add_argument("--fec-size", type=int, default=5, help="packets per parity packet while loss is reported")
    g.add_argument("--min-kbps", type=float, default=100.0,
                   help="the rate estimate never falls below this on a false congestion alarm")
    g.add_argument("--prebuild", type=int, default=1,
                   help="decoder processes started with the app (about 0.5-0.7 GB of GPU memory "
                        "each); more are started when more people join, which takes a few seconds "
                        "before their video appears but never disturbs yours")
    g.add_argument("--jitter", type=float, default=40.0, help="loss-detection jitter buffer, ms")
    g.add_argument("--preview-self", action="store_true", help="decode your own stream locally from the start")
    g.add_argument("--show-roi", action="store_true", help="outline the ROI map on the pictures")
    g.add_argument("--tile", type=int, default=384, help="tile size in the grid")

    g = p.add_argument_group("audio (Opus through the translation server)")
    g.add_argument("--no-audio", action="store_true")
    g.add_argument("--translate-server", default=DEFAULT_SERVER, metavar="URL")
    g.add_argument("--translate-token", default=os.environ.get("TRANSLATION_TOKEN"))
    g.add_argument("--opus-kbps", type=float, default=24.0)
    g.add_argument("--voice-transport", choices=["rtc", "ws"], default="rtc")
    g.add_argument("--input-device", type=int, default=None)
    g.add_argument("--output-device", type=int, default=None)
    g.add_argument("--list-devices", action="store_true")
    g.add_argument("--speaks", default="en", type=_lang_code, metavar="LANG")
    g.add_argument("--hear", "--translate", default="", type=_lang_code, metavar="LANG",
                   help="language to hear everyone in, or `original`")

    g = p.add_argument_group("testing")
    g.add_argument("--headless", action="store_true", help="no window; print a status line per second")
    g.add_argument("--duration", type=float, default=0, help="leave after this many seconds")
    g.add_argument("--snapshot", help="save a picture of the call window to this file ...")
    g.add_argument("--snapshot-after", type=float, default=10.0, help="... after this many seconds")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s  %(name)-10s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("aioice", "aiortc"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if args.list_devices:
        from fomm_conference.media import list_devices
        print(list_devices())
        return 0
    default_name = os.environ.get("USERNAME") or os.environ.get("USER") or "guest"
    if not args.headless and (args.lobby or args.room is None):
        from . import lobby
        given = {"name": args.name, "room": args.room}      # only what was typed on the command line
        for key, value, default in (("signaling", args.signaling, DEFAULT_SIGNALING),
                                    ("speaks", args.speaks, "en"), ("hear", args.hear, "")):
            if value != default:
                given[key] = value
        result = lobby.run_lobby(**given)
        if result is None:
            print("Lobby closed; not joining.")
            return 0
        result.apply(args)
        print(f"{'Creating' if result.created else 'Joining'} room '{args.room}' as {args.name}")
    args.name = args.name or default_name
    args.room = args.room or "demo"
    if args.headless:
        try:
            app = ConferenceApp(args)
        except Exception as exc:                        # noqa: BLE001
            log.exception("could not start the call")
            print(f"error: {exc}", file=sys.stderr)
            return 1
        signal.signal(signal.SIGINT, lambda *_: setattr(app, "running", False))
        app.run()
        return 0

    from fomm_conference import ui
    ui.ensure_app()
    try:
        app = ui.run_with_loading(WINDOW_TITLE, "Loading the ROI codec…",
                                  f"Joining '{args.room}' as {args.name}", lambda: ConferenceApp(args))
    except KeyboardInterrupt:
        print("Cancelled while loading.")
        return 130
    except Exception as exc:                            # noqa: BLE001
        log.exception("could not start the call")
        ui.show_error("Could not start the call", str(exc))
        return 1
    app.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
