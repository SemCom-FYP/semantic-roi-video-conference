# coding: utf-8
"""
One WebRTC connection to one remote participant, carrying the ROI video.

No RTP media sections are negotiated: two pre-negotiated SCTP DataChannels with fixed
stream ids (see protocol.py). The video channel is deliberately lossy
(maxRetransmits=0): a retransmitted packet would arrive after the receiver has already
given up on its frame, so loss is repaired by XOR parity or by a refresh frame instead.
"""

import asyncio
import json
import logging
from typing import Awaitable, Callable, Optional

from aiortc import (RTCConfiguration, RTCPeerConnection, RTCSessionDescription)
from aiortc.sdp import candidate_from_sdp

from fomm_conference.peer import (DEFAULT_STUN, LinkStats, RateMeter,  # noqa: F401
                                  build_ice_servers)

from . import protocol as P

log = logging.getLogger("peer")

# A key frame is a dozen packets; allow a few of them to queue before a frame is skipped.
VIDEO_BACKPRESSURE_BYTES = 256 * 1024


class RoiPeer:
    def __init__(self, peer_id: str, name: str, is_offerer: bool,
                 send_signal: Callable[[str, dict], Awaitable[None]],
                 ice_servers: Optional[list] = None):
        self.peer_id, self.name, self.is_offerer = peer_id, name, is_offerer
        self._send_signal = send_signal
        self.stats_rx = LinkStats()
        self.connected = asyncio.Event()
        self.closed = False

        self.pc = RTCPeerConnection(
            configuration=RTCConfiguration(iceServers=build_ice_servers(ice_servers)))
        self.ctrl = self.pc.createDataChannel(
            "ctrl", negotiated=True, id=P.CH_CTRL, ordered=True)
        self.video = self.pc.createDataChannel(
            "video", negotiated=True, id=P.CH_VIDEO, ordered=False, maxRetransmits=0)

        # Injected by the application.
        self.on_video: Callable[[str, bytes], None] = lambda pid, data: None
        self.on_ctrl: Callable[[str, dict], None] = lambda pid, msg: None
        self.on_state: Callable[[str, str], None] = lambda pid, state: None
        self.on_open: Callable[[str], None] = lambda pid: None

        self._channels_open = False
        for channel in (self.ctrl, self.video):
            channel.on("open", self._maybe_open)

        @self.ctrl.on("message")
        def _ctrl(message):
            if isinstance(message, str):
                try:
                    self.on_ctrl(self.peer_id, json.loads(message))
                except json.JSONDecodeError:
                    log.warning("[%s] bad ctrl message", self.name)

        @self.video.on("message")
        def _video(message):
            if isinstance(message, bytes):
                self.stats_rx.add_motion(len(message))
                self.on_video(self.peer_id, message)

        @self.pc.on("connectionstatechange")
        async def _on_state():
            state = self.pc.connectionState
            log.info("[%s] connection %s", self.name, state)
            self.on_state(self.peer_id, state)
            if state == "connected":
                self.connected.set()
            elif state in ("failed", "closed"):
                self.connected.clear()

    def _maybe_open(self):
        # Negotiated channels all open together once SCTP is up, which is after
        # connectionState says "connected"; anything sent earlier is lost.
        if self._channels_open or any(c.readyState != "open" for c in (self.ctrl, self.video)):
            return
        self._channels_open = True
        log.info("[%s] datachannels open", self.name)
        self.on_open(self.peer_id)

    # ── negotiation ──────────────────────────────────────────────────────────

    async def start_offer(self):
        offer = await self.pc.createOffer()
        await self.pc.setLocalDescription(offer)
        await self._send_signal(self.peer_id, {
            "kind": "sdp", "sdp": self.pc.localDescription.sdp,
            "type": self.pc.localDescription.type})

    async def handle_signal(self, data: dict):
        kind = data.get("kind")
        if kind == "sdp":
            desc = RTCSessionDescription(sdp=data["sdp"], type=data["type"])
            await self.pc.setRemoteDescription(desc)
            if desc.type == "offer":
                answer = await self.pc.createAnswer()
                await self.pc.setLocalDescription(answer)
                await self._send_signal(self.peer_id, {
                    "kind": "sdp", "sdp": self.pc.localDescription.sdp,
                    "type": self.pc.localDescription.type})
        elif kind == "ice" and data.get("candidate"):
            candidate = candidate_from_sdp(data["candidate"].split(":", 1)[1])
            candidate.sdpMid = data.get("sdpMid")
            candidate.sdpMLineIndex = data.get("sdpMLineIndex")
            await self.pc.addIceCandidate(candidate)

    # ── sending (event-loop thread) ──────────────────────────────────────────

    @property
    def ready(self) -> bool:
        return self._channels_open and self.video.readyState == "open"

    def send_ctrl(self, message: dict) -> bool:
        if self.ctrl.readyState != "open":
            return False
        self.ctrl.send(json.dumps(message))
        return True

    def send_video(self, packets) -> bool:
        """Send one frame's packets. False if the link is too backed up (frame skipped)."""
        if self.video.readyState != "open":
            return False
        if self.video.bufferedAmount > VIDEO_BACKPRESSURE_BYTES:
            return False
        for data in packets:
            self.video.send(data)
        return True

    async def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            await self.pc.close()
        except Exception:
            pass
