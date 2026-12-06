# coding: utf-8
"""
Pre-join lobby for the ROI conference.

    Your video                         Room
    ┌───────────────────────┐          name, create / join, room code, live rooms, server
    │ live camera preview   │          Audio
    │ (+ ROI outline)       │          voice on/off, languages, microphone, speaker
    └───────────────────────┘          [ Create room & join ]
    camera / file / test pattern
    resolution, quality, frame rate
    ROI coding, preview of what others see

What it does that the call itself cannot: shows your camera before anyone sees you, and with
"Show what the codec will protect" the semantic ROI models run on that preview so you can see
which parts (green: face, orange: person) will get more bits than the rest. It also checks that the
ROI codec and a CUDA GPU are there, which is the usual reason a call fails to start.

Qt owns the main thread; the camera has its own thread (media.CameraReader) and is polled by a
timer. The semantic models are loaded only when the ROI preview is switched on.
"""

import json
import os
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import QRectF, QRegularExpression, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (QColor, QKeySequence, QPainter, QPainterPath, QPen,
                           QRegularExpressionValidator, QShortcut)
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QComboBox, QDialog,
                               QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
                               QVBoxLayout)

from fomm_conference import ui
from fomm_conference.audio_relay import DEFAULT_SERVER, HEAR_LANGS, LANG_NAMES, SPEAK_LANGS
from fomm_conference.ui import (ACCENT, AMBER, BG, BORDER, GREEN, MUTED, RED, ROOM_RE, TEXT,
                                _button, _draw_cover, _font, _label, _language_box, _RoomRow,
                                _spinner, _text, random_room_code, rooms_url)

from .overlay import draw_roi

CONFIG_DIR = os.path.join(os.path.expanduser("~"), ".roi_conference")
PREFS_FILE = os.path.join(CONFIG_DIR, "lobby.json")

SIZES = [("640 × 360 (16:9, lightest)", (640, 360)), ("640 × 480 (4:3)", (640, 480)),
         ("832 × 480 (16:9)", (832, 480)), ("1280 × 720 (needs a strong GPU)", (1280, 720))]
# (label, starting target kbps, ceiling kbps). The sender adapts to what the others receive.
QUALITIES = [("Low bandwidth (up to ~150 kbps)", 150.0, 400.0),
             ("Balanced (up to ~400 kbps)", 400.0, 1500.0),
             ("High (up to ~800 kbps)", 800.0, 3000.0)]
FPS_CHOICES = [15, 25, 30]
CAMERAS = 4
SOURCE_FILE, SOURCE_TEST = "file", "test"
MB_PER_PARTICIPANT = 600           # decoder process of one remote participant, order of magnitude


def load_prefs() -> dict:
    try:
        with open(PREFS_FILE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_prefs(**prefs):
    try:
        os.makedirs(CONFIG_DIR, exist_ok=True)
        with open(PREFS_FILE, "w", encoding="utf-8") as f:
            json.dump({**load_prefs(), **prefs}, f, indent=2)
    except OSError:
        pass


@dataclass
class LobbyResult:
    name: str
    room: str
    created: bool
    signaling: str
    source: str                      # "camera", "synthetic" or a file path
    camera: int
    size: tuple
    fps: int
    kbps: float
    max_kbps: float
    roi: bool                        # start with ROI coding on
    preview_self: bool               # decode your own stream, to see what others see
    show_roi: bool                   # outline the ROI map during the call
    audio: bool
    translate_server: str
    speaks: str
    hear: str
    input_device: Optional[int] = None
    output_device: Optional[int] = None

    def apply(self, args):
        """Copy the choices into the argparse namespace the call is started from."""
        args.name, args.room, args.signaling = self.name, self.room, self.signaling
        args.source, args.camera = self.source, self.camera
        args.size, args.fps = self.size, self.fps
        args.kbps, args.max_kbps = self.kbps, self.max_kbps
        args.no_roi = not self.roi
        args.preview_self, args.show_roi = self.preview_self, self.show_roi
        args.no_audio = not self.audio
        args.translate_server, args.speaks, args.hear = self.translate_server, self.speaks, self.hear
        args.input_device, args.output_device = self.input_device, self.output_device
        return args


def audio_devices(kind: str) -> list:
    """[(index, name)] of input or output devices, or []."""
    try:
        from fomm_conference.media import sd
        if sd is None:
            return []
        key = "max_input_channels" if kind == "input" else "max_output_channels"
        host_apis = sd.query_hostapis()
        default_api = sd.default.hostapi
        out = []
        for i, dev in enumerate(sd.query_devices()):
            # one host API only (the default one), or every device appears four times on Windows
            if dev[key] > 0 and dev["hostapi"] == default_api:
                out.append((i, dev["name"]))
        return out
    except Exception:
        return []


class _CameraView(QFrame):
    """The preview: live picture (optionally outlined), a spinner while opening, or a hint."""

    def __init__(self, width: int = 460, height: int = 300):
        super().__init__()
        self.setFixedSize(width, height)
        self.image: Optional[np.ndarray] = None
        self.opening = False
        self.hint = "Camera is off"
        self.badge = ""

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        r = QRectF(0.5, 0.5, self.width() - 1, self.height() - 1)
        path = QPainterPath()
        path.addRoundedRect(r, 14, 14)
        p.fillPath(path, QColor(BG))
        if self.image is not None:
            _draw_cover(p, r, self.image, 14)
            if self.badge:
                chip = QRectF(10, 10, 12 + 8 * len(self.badge), 24)
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(0, 0, 0, 150))
                p.drawRoundedRect(chip, 12, 12)
                _text(p, chip, self.badge, _font(12, True), TEXT, Qt.AlignCenter)
        elif self.opening:
            _spinner(p, r.center(), 22, ACCENT)
        else:
            _text(p, r, self.hint, _font(14), MUTED, Qt.AlignCenter)
        p.setPen(QPen(QColor(BORDER), 1))
        p.setBrush(Qt.NoBrush)
        p.drawPath(path)
        p.end()


class LobbyDialog(QDialog):
    gpu_info = Signal(str, bool)          # text, ok

    def __init__(self, defaults: dict):
        super().__init__()
        from . import ROI_ROOT
        self.setWindowTitle("ROI Video Conference — Lobby")
        d = defaults
        self.result_value: Optional[LobbyResult] = None
        self.mode = "join" if d.get("room") else "create"
        self._codes = {"create": random_room_code(), "join": d.get("room") or ""}
        self.cam = None
        self.file_cap = None
        self.file_path = d.get("file") if d.get("file") and os.path.isfile(d["file"]) else None
        self.synthetic = None
        self.semantic = None
        self.semantic_error = ""
        self.last_map = None
        self.tick_count = 0
        self.rooms: dict = {}
        self.rooms_error: Optional[str] = None
        self.rooms_server = ""
        self._reply: Optional[QNetworkReply] = None
        self.roi_ready = ROI_ROOT is not None
        self.gpu_ok: Optional[bool] = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 20, 24, 14)
        outer.setSpacing(6)
        outer.addWidget(_label("ROI Video Conference", "h1"))
        sub = _label("Video coded by the semantic ROI codec: faces and people get more of the bits "
                     "than the background.")
        sub.setStyleSheet(f"color: {MUTED}; font-size: 14px;")
        outer.addWidget(sub)
        outer.addSpacing(10)

        cols = QHBoxLayout()
        cols.setSpacing(24)
        cols.addWidget(self._video_card(d), 5)
        right = QVBoxLayout()
        right.setSpacing(16)
        right.addWidget(self._room_card(d))
        right.addWidget(self._audio_card(d))
        cols.addLayout(right, 5)
        outer.addLayout(cols, 1)

        self.system = _label("", "muted")
        self.system.setWordWrap(True)
        outer.addWidget(self.system)
        self.note = _label("", "muted")
        self.note.setWordWrap(True)
        self.note.setMinimumHeight(20)
        outer.addWidget(self.note)
        self.submit_btn = _button("", "primary")
        self.submit_btn.setMinimumHeight(46)
        self.submit_btn.clicked.connect(self._submit)
        outer.addWidget(self.submit_btn)
        self.submit_btn.setDefault(True)
        outer.addWidget(_label("Tab  next field     Enter  start     Esc  quit", "muted"), 0, Qt.AlignHCenter)

        self._net = QNetworkAccessManager(self)
        self._fetch_timer = QTimer(self)
        self._fetch_timer.timeout.connect(self._fetch_rooms)
        self._fetch_timer.start(4000)
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.timeout.connect(self._fetch_rooms)
        self._cam_timer = QTimer(self)
        self._cam_timer.timeout.connect(self._camera_tick)
        QShortcut(QKeySequence(Qt.Key_Space), self, activated=self._toggle_camera)

        self.gpu_info.connect(self._set_gpu)
        threading.Thread(target=self._probe_gpu, daemon=True).start()
        self._update_source_ui()
        self._set_mode(self.mode)
        (self.room_edit if d.get("name") else self.name_edit).setFocus()
        QTimer.singleShot(0, self._fetch_rooms)
        self.resize(1160, 800)

    # ── construction ────────────────────────────────────────────────────────

    def _card(self):
        card = QFrame()
        card.setObjectName("card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(22, 18, 22, 18)
        lay.setSpacing(6)
        return card, lay

    @staticmethod
    def _pick(box: QComboBox, data, fallback=0):
        i = box.findData(data)
        box.setCurrentIndex(i if i >= 0 else fallback)

    def _video_card(self, d):
        card, lay = self._card()
        lay.addWidget(_label("Your video", "h2"))
        lay.addWidget(_label("Check how you look before anyone sees you.", "muted"))
        lay.addSpacing(8)
        self.view = _CameraView()
        lay.addWidget(self.view, 0, Qt.AlignHCenter)

        row = QHBoxLayout()
        row.setSpacing(10)
        self.source_box = QComboBox()
        for i in range(CAMERAS):
            self.source_box.addItem(f"Camera {i}", f"camera:{i}")
        self.source_box.addItem("Video file…", SOURCE_FILE)
        self.source_box.addItem("Test pattern (no camera)", SOURCE_TEST)
        src = d.get("source", "camera")
        if src == SOURCE_FILE and self.file_path:
            self._pick(self.source_box, SOURCE_FILE)
        elif src in (SOURCE_TEST, "synthetic"):
            self._pick(self.source_box, SOURCE_TEST)
        else:
            self._pick(self.source_box, f"camera:{int(d.get('camera', 0))}")
        self.source_box.activated.connect(self._source_changed)
        self.camera_btn = _button("Turn on camera")
        self.camera_btn.setFocusPolicy(Qt.NoFocus)
        self.camera_btn.clicked.connect(self._toggle_camera)
        row.addWidget(self.source_box, 1)
        row.addWidget(self.camera_btn)
        lay.addLayout(row)
        self.source_note = _label("", "muted")
        self.source_note.setWordWrap(True)
        lay.addWidget(self.source_note)

        self.roi_preview_check = QCheckBox("Show what the codec will protect (face and person outlines)")
        self.roi_preview_check.setChecked(bool(d.get("roi_preview", False)))
        self.roi_preview_check.toggled.connect(self._roi_preview_toggled)
        lay.addWidget(self.roi_preview_check)
        self.roi_note = _label("", "muted")
        self.roi_note.setWordWrap(True)
        lay.addWidget(self.roi_note)
        lay.addSpacing(8)

        lay.addWidget(_label("Video settings", "h2"))
        grid = QHBoxLayout()
        grid.setSpacing(12)
        self.size_box, self.quality_box, self.fps_box = QComboBox(), QComboBox(), QComboBox()
        for label, size in SIZES:
            self.size_box.addItem(label, f"{size[0]}x{size[1]}")
        for i, (label, kbps, top) in enumerate(QUALITIES):
            self.quality_box.addItem(label, i)
        for fps in FPS_CHOICES:
            self.fps_box.addItem(f"{fps} fps", fps)
        w, h = d.get("size", (640, 360))
        self._pick(self.size_box, f"{w}x{h}")
        self._pick(self.quality_box, int(d.get("quality", 1)), 1)
        self._pick(self.fps_box, d.get("fps", 25), 1)
        for title, box, stretch in (("Picture size", self.size_box, 3), ("Quality", self.quality_box, 3),
                                    ("Frame rate", self.fps_box, 2)):
            col = QVBoxLayout()
            col.setSpacing(6)
            col.addWidget(_label(title, "field"))
            col.addWidget(box)
            grid.addLayout(col, stretch)
        lay.addLayout(grid)

        self.roi_check = QCheckBox("ROI coding (turn off to send plain DCVC, for comparison)")
        self.roi_check.setChecked(bool(d.get("roi", True)))
        self.self_check = QCheckBox("Also show my video as the others will see it (decoded)")
        self.self_check.setChecked(bool(d.get("preview_self", False)))
        self.outline_check = QCheckBox("Outline the ROI in the call")
        self.outline_check.setChecked(bool(d.get("show_roi", False)))
        for c in (self.roi_check, self.self_check, self.outline_check):
            lay.addWidget(c)
        lay.addStretch(1)
        return card

    def _room_card(self, d):
        card, lay = self._card()
        lay.addWidget(_label("Room", "h2"))
        lay.addWidget(_label("Your name", "field"))
        self.name_edit = QLineEdit(d.get("name") or "")
        self.name_edit.setPlaceholderText("e.g. Alice")
        self.name_edit.setMaxLength(32)
        lay.addWidget(self.name_edit)
        lay.addSpacing(4)

        seg = QFrame()
        seg.setObjectName("segment")
        sl = QHBoxLayout(seg)
        sl.setContentsMargins(4, 4, 4, 4)
        sl.setSpacing(4)
        self.mode_group = QButtonGroup(self)
        self.mode_buttons = {}
        for mode, label in (("create", "Create room"), ("join", "Join room")):
            b = _button(label, "segment")
            b.setCheckable(True)
            b.setFocusPolicy(Qt.NoFocus)
            b.clicked.connect(lambda _=False, m=mode: self._set_mode(m))
            self.mode_group.addButton(b)
            self.mode_buttons[mode] = b
            sl.addWidget(b)
        lay.addWidget(seg)
        self.mode_hint = _label("", "muted")
        lay.addWidget(self.mode_hint)

        code_row = QHBoxLayout()
        code_row.setSpacing(12)
        self.room_edit = QLineEdit()
        self.room_edit.setMaxLength(40)
        self.room_edit.setValidator(QRegularExpressionValidator(QRegularExpression(ROOM_RE), self))
        self.new_code_btn = _button("New code")
        self.new_code_btn.clicked.connect(lambda: self.room_edit.setText(random_room_code()))
        code_row.addWidget(self.room_edit, 1)
        code_row.addWidget(self.new_code_btn)
        lay.addWidget(_label("Room code", "field"))
        lay.addLayout(code_row)

        head = QHBoxLayout()
        self.rooms_title = _label("", "field")
        head.addWidget(self.rooms_title)
        head.addStretch(1)
        refresh = _button("Refresh", "ghost")
        refresh.clicked.connect(self._fetch_rooms)
        head.addWidget(refresh)
        lay.addLayout(head)
        self.rooms_box = QVBoxLayout()
        self.rooms_box.setSpacing(4)
        self.room_rows: list = []
        lay.addLayout(self.rooms_box)
        self.rooms_status = _label("", "muted")
        self.rooms_status.setWordWrap(True)
        lay.addWidget(self.rooms_status)

        lay.addWidget(_label("Signaling server", "field"))
        self.server_edit = QLineEdit(d.get("signaling") or "ws://127.0.0.1:8765/ws")
        self.server_edit.setMaxLength(200)
        lay.addWidget(self.server_edit)

        self.name_edit.textChanged.connect(self._refresh_state)
        self.room_edit.textChanged.connect(self._room_edited)
        self.server_edit.textChanged.connect(self._server_edited)
        return card

    def _audio_card(self, d):
        card, lay = self._card()
        self.audio_check = QCheckBox("Voice and translation")
        self.audio_check.setChecked(bool(d.get("audio", True)))
        self.audio_check.toggled.connect(self._audio_toggled)
        lay.addWidget(self.audio_check)

        def named(codes):
            return sorted(((c, LANG_NAMES[c]) for c in codes), key=lambda kv: kv[1])
        self.audio_fields = QFrame()
        al = QVBoxLayout(self.audio_fields)
        al.setContentsMargins(0, 0, 0, 0)
        al.setSpacing(6)
        langs = QHBoxLayout()
        langs.setSpacing(12)
        self.speaks_box = _language_box(named(SPEAK_LANGS), d.get("speaks", "en"), "en")
        self.hear_box = _language_box([("", "Original voices")] + named(HEAR_LANGS), d.get("hear", ""), "")
        for title, box in (("I speak", self.speaks_box), ("I want to hear", self.hear_box)):
            col = QVBoxLayout()
            col.setSpacing(6)
            col.addWidget(_label(title, "field"))
            col.addWidget(box)
            langs.addLayout(col, 1)
        al.addLayout(langs)

        devices = QHBoxLayout()
        devices.setSpacing(12)
        self.mic_box, self.speaker_box = QComboBox(), QComboBox()
        for box, kind, saved in ((self.mic_box, "input", d.get("input_device")),
                                 (self.speaker_box, "output", d.get("output_device"))):
            box.addItem("System default", None)
            for index, name in audio_devices(kind):
                box.addItem(name[:42], index)
            self._pick(box, saved)
        for title, box in (("Microphone", self.mic_box), ("Speaker", self.speaker_box)):
            col = QVBoxLayout()
            col.setSpacing(6)
            col.addWidget(_label(title, "field"))
            col.addWidget(box)
            devices.addLayout(col, 1)
        al.addLayout(devices)
        al.addWidget(_label("Translation server (voice)", "field"))
        self.translate_edit = QLineEdit(d.get("translate_server") or DEFAULT_SERVER)
        self.translate_edit.setMaxLength(200)
        self.translate_edit.textChanged.connect(self._refresh_state)
        al.addWidget(self.translate_edit)
        lay.addWidget(self.audio_fields)
        self.audio_off_note = _label("Video only: nobody will hear you and you will not hear them.", "muted")
        lay.addWidget(self.audio_off_note)
        self._audio_toggled(self.audio_check.isChecked())
        return card

    # ── state ────────────────────────────────────────────────────────────────

    def _set_mode(self, mode: str):
        if self.room_edit.text() or mode != self.mode:
            self._codes[self.mode] = self.room_edit.text()
        self.mode = mode
        self.mode_buttons[mode].setChecked(True)
        self.room_edit.blockSignals(True)
        self.room_edit.setText(self._codes.get(mode, ""))
        self.room_edit.blockSignals(False)
        create = mode == "create"
        self.room_edit.setPlaceholderText("" if create else "type a code or pick a live room")
        self.new_code_btn.setVisible(create)
        self.mode_hint.setText("Start a fresh room, then share its code with the people you invite."
                               if create else "Type the code you were given, or pick a live room below.")
        self.submit_btn.setText("Create room && join" if create else "Join room")
        self._populate_rooms()
        self._refresh_state()

    def _room_edited(self, text: str):
        self._codes[self.mode] = text
        self._sync_room_selection()
        self._refresh_state()

    def _server_edited(self, _text: str):
        self._debounce.start(800)
        self._refresh_state()

    def _audio_toggled(self, on: bool):
        self.audio_fields.setVisible(on)
        self.audio_off_note.setVisible(not on)
        if hasattr(self, "submit_btn"):                 # not while the dialog is being built
            self._refresh_state()

    def _source(self):
        """(kind, camera index) of the chosen source."""
        data = self.source_box.currentData()
        if data.startswith("camera:"):
            return "camera", int(data.split(":")[1])
        return data, 0

    def _source_kind(self):
        return self._source()[0]

    def _size(self):
        w, h = self.size_box.currentData().split("x")
        return int(w), int(h)

    def _source_changed(self, _index=0):
        was_on = self.cam is not None or self.file_cap is not None or self.synthetic is not None
        self._stop_source()
        kind, _ = self._source()
        if kind == SOURCE_FILE:
            path, _ = QFileDialog.getOpenFileName(
                self, "Choose a video", os.path.dirname(self.file_path or ""),
                "Video (*.mp4 *.avi *.mov *.mkv *.yuv *.y4m);;All files (*)")
            if path:
                self.file_path = path
            elif not self.file_path:
                self._pick(self.source_box, "camera:0")
        self._update_source_ui()
        if was_on:
            self._toggle_camera()
        self._refresh_state()

    def _update_source_ui(self):
        kind, index = self._source()
        running = self.cam is not None or self.file_cap is not None or self.synthetic is not None
        self.camera_btn.setText("Turn off" if running else
                                "Turn on camera" if kind == "camera" else "Preview")
        notes = {"camera": "The camera is only opened when you turn it on here, and again when you join.",
                 SOURCE_FILE: (os.path.basename(self.file_path) if self.file_path else "No file chosen")
                 + "  ·  sent instead of a camera, looped",
                 SOURCE_TEST: "A moving test picture; useful on a machine without a camera."}
        self.source_note.setText(notes[kind])
        self.view.hint = "Camera is off" if kind == "camera" else "Press Preview"

    def _probe_gpu(self):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.free,memory.total",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                 timeout=8).stdout.strip().splitlines()
            name, free, total = [x.strip() for x in out[0].split(",")]
            free_gb, total_gb = float(free) / 1024, float(total) / 1024
            text = (f"GPU: {name}, {free_gb:.1f} of {total_gb:.1f} GB free. Each other participant "
                    f"in a call needs about {MB_PER_PARTICIPANT / 1000:.1f} GB more (memory only; "
                    f"decoding speed also limits how many a GPU can handle).")
            self._emit_gpu(text, free_gb >= 1.5)
        except Exception:
            self._emit_gpu("No NVIDIA GPU found (nvidia-smi did not answer). The ROI codec needs "
                               "a CUDA GPU on every participant.", False)

    def _emit_gpu(self, text: str, ok: bool):
        try:
            self.gpu_info.emit(text, ok)
        except RuntimeError:                              # the dialog was closed meanwhile
            pass

    def _set_gpu(self, text: str, ok: bool):
        self.gpu_ok = ok
        self._system_text = text
        self._refresh_state()

    def validate(self) -> str:
        if not self.roi_ready:
            return ("The ROI codec (roi-stream) was not found. Set ROI_STREAM_DIR to its folder "
                    "and restart.")
        if not self.name_edit.text().strip():
            return "Enter your name."
        if not self.room_edit.text().strip():
            return "Enter a room code." if self.mode == "join" else "Pick a room code."
        if not self.server_edit.text().strip().startswith(("ws://", "wss://")):
            return "Signaling server must start with ws:// or wss://"
        if self.audio_check.isChecked() and not self.translate_edit.text().strip().startswith(("ws://", "wss://")):
            return "Translation server must start with ws:// or wss://"
        if self._source_kind() == SOURCE_FILE and not self.file_path:
            return "Choose a video file, or pick a camera."
        return ""

    def room_note(self) -> str:
        room = self.room_edit.text().strip()
        if not room or self.rooms_error or self.rooms_server != self.server_edit.text().strip():
            return ""
        people = self.rooms.get(room)
        if self.mode == "create" and people:
            return f"'{room}' already has {len(people)} people — you will join them."
        if self.mode == "join" and not people:
            return f"Nobody is in '{room}' yet — you will be the first one there."
        return ""

    def _refresh_state(self, *_):
        problem = self.validate()
        self.submit_btn.setEnabled(not problem)
        note, color = self.room_note(), AMBER
        if not note and problem:
            note, color = problem, MUTED
        self.note.setText(note)
        self.note.setStyleSheet(f"color: {color};")
        text = getattr(self, "_system_text", "Checking the GPU…")
        self.system.setText(text)
        self.system.setStyleSheet(f"color: {GREEN if self.gpu_ok else AMBER if self.gpu_ok is False else MUTED};")

    def _submit(self):
        if self.validate():
            return
        kind, index = self._source()
        source = {"camera": "camera", SOURCE_TEST: "synthetic"}.get(kind, self.file_path)
        _, kbps, top = QUALITIES[self.quality_box.currentData()]
        self._stop_source()                                # the call opens the camera itself
        self.result_value = LobbyResult(
            name=self.name_edit.text().strip(), room=self.room_edit.text().strip(),
            created=self.mode == "create", signaling=self.server_edit.text().strip(),
            source=source, camera=index if kind == "camera" else 0,
            size=self._size(), fps=self.fps_box.currentData(),
            kbps=kbps, max_kbps=top, roi=self.roi_check.isChecked(),
            preview_self=self.self_check.isChecked(), show_roi=self.outline_check.isChecked(),
            audio=self.audio_check.isChecked(), translate_server=self.translate_edit.text().strip(),
            speaks=self.speaks_box.currentData(), hear=self.hear_box.currentData(),
            input_device=self.mic_box.currentData(), output_device=self.speaker_box.currentData())
        self.accept()

    # ── camera / source preview ──────────────────────────────────────────────

    def _toggle_camera(self):
        if self.cam is not None or self.file_cap is not None or self.synthetic is not None:
            self._stop_source()
            self._update_source_ui()
            return
        kind, index = self._source()
        self.view.opening = True
        self.view.update()
        QApplication.processEvents()
        try:
            if kind == "camera":
                from fomm_conference.media import CameraReader
                self.cam = CameraReader(index, 640, 480)
            elif kind == SOURCE_TEST:
                from .sender import StreamSource
                self.synthetic = StreamSource("synthetic", 640, 360, 25)
            else:
                if self.file_path.lower().endswith((".yuv", ".y4m")):
                    raise RuntimeError("raw clips have no preview here; they are sent when you join")
                self.file_cap = cv2.VideoCapture(self.file_path)
                if not self.file_cap.isOpened():
                    self.file_cap = None
                    raise RuntimeError("cannot open the video")
        except Exception as exc:                          # noqa: BLE001
            self.view.opening = False
            self.view.hint = str(exc)[:80]
            self.view.image = None
            self.view.update()
            return
        self.view.opening = False
        self._cam_timer.start(33)
        self._update_source_ui()

    def _stop_source(self):
        self._cam_timer.stop()
        if self.cam is not None:
            try:
                self.cam.close()
            except Exception:
                pass
            self.cam = None
        if self.file_cap is not None:
            self.file_cap.release()
            self.file_cap = None
        if self.synthetic is not None:
            self.synthetic.close()
            self.synthetic = None
        self.view.image = None
        self.view.opening = False
        self.view.badge = ""
        self.view.update()

    def _read_frame(self) -> Optional[np.ndarray]:
        if self.cam is not None:
            return self.cam.read()
        if self.file_cap is not None:
            ok, frame = self.file_cap.read()
            if not ok:
                self.file_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.file_cap.read()
            return frame if ok else None
        if self.synthetic is not None:
            self.synthetic.read()
            return self.synthetic.last_bgr
        return None

    def _camera_tick(self):
        frame = self._read_frame()
        if frame is None:
            return
        self.tick_count += 1
        if self.roi_preview_check.isChecked() and self.semantic is not None:
            from stream.sources import _fit
            from codec.frames import Frame
            w, h = self._size()
            fitted = _fit(frame, w, h)                       # what the codec would be given
            if self.tick_count % 3 == 0 or self.last_map is None:
                try:
                    self.last_map = self.semantic(Frame.from_bgr(fitted))
                except Exception as exc:                     # noqa: BLE001
                    self.semantic = None
                    self.roi_note.setText(f"ROI preview stopped: {exc}")
            frame = draw_roi(fitted, self.last_map)
            self.view.badge = "ROI preview"
        else:
            self.view.badge = ""
        self.view.image = frame
        self.view.update()

    def _roi_preview_toggled(self, on: bool):
        self.last_map = None
        if not on:
            self.roi_note.setText("")
            return
        if self.semantic is None and not self.semantic_error:
            self.roi_note.setText("Loading the face and person models…")
            QApplication.processEvents()
            try:
                from . import require_roi_stack
                require_roi_stack()
                from semantic.roi import SemanticROI
                self.semantic = SemanticROI(person="selfie", face="yunet", interval=1)
            except Exception as exc:                         # noqa: BLE001
                self.semantic_error = str(exc)
        if self.semantic_error:
            self.roi_note.setText(f"ROI preview unavailable: {self.semantic_error[:120]}")
            self.roi_preview_check.blockSignals(True)
            self.roi_preview_check.setChecked(False)
            self.roi_preview_check.blockSignals(False)
        else:
            self.roi_note.setText("Green: face (most bits)  ·  orange: person  ·  the rest gets fewer.")

    # ── rooms ────────────────────────────────────────────────────────────────

    def _fetch_rooms(self):
        server = self.server_edit.text().strip()
        if not server.startswith(("ws://", "wss://")):
            return
        if self._reply is not None and self._reply.isRunning():
            return
        req = QNetworkRequest(QUrl(rooms_url(server)))
        req.setTransferTimeout(2000)
        reply = self._net.get(req)
        reply.setProperty("server", server)
        reply.finished.connect(lambda r=reply: self._rooms_arrived(r))
        self._reply = reply

    def _rooms_arrived(self, reply: QNetworkReply):
        server = reply.property("server")
        if reply.error() == QNetworkReply.NoError:
            try:
                data = json.loads(bytes(reply.readAll()).decode("utf-8"))
                self.rooms = data if isinstance(data, dict) else {}
                self.rooms_error = None
            except ValueError as exc:
                self.rooms, self.rooms_error = {}, f"bad response ({exc})"
        else:
            self.rooms, self.rooms_error = {}, reply.errorString()
        self.rooms_server = server
        if self._reply is reply:
            self._reply = None
        reply.deleteLater()
        self._populate_rooms()
        self._refresh_state()

    MAX_ROOM_ROWS = 2

    def _populate_rooms(self):
        live = sorted(self.rooms.items(), key=lambda kv: -len(kv[1]))
        title = "Live rooms" if self.mode == "join" else "Rooms on this server"
        self.rooms_title.setText(f"{title} ({len(live)})" if live else title)
        for row in self.room_rows:
            self.rooms_box.removeWidget(row)
            row.deleteLater()
        self.room_rows = []
        for room, people in live[:self.MAX_ROOM_ROWS]:
            row = _RoomRow(room, people, clickable=self.mode == "join")
            row.clicked.connect(lambda _=False, r=room: self.room_edit.setText(r))
            self.rooms_box.addWidget(row)
            self.room_rows.append(row)
        if self.rooms_error:
            self.rooms_status.setText(
                f"<span style='color:{RED}'>Server unreachable: {self.rooms_error}</span><br>"
                "Start it with:&nbsp; <code>python -m roi_conference.signaling</code>")
        elif not live:
            self.rooms_status.setText("Checking…" if not self.rooms_server else "No one is online yet.")
        elif len(live) > self.MAX_ROOM_ROWS:
            self.rooms_status.setText(f"+{len(live) - self.MAX_ROOM_ROWS} more — type the code to join one of those")
        else:
            self.rooms_status.setText("")
        self.rooms_status.setVisible(bool(self.rooms_status.text()))
        self._sync_room_selection()

    def _sync_room_selection(self):
        code = self.room_edit.text()
        for row in self.room_rows:
            row.setChecked(self.mode == "join" and row.room == code)

    # ── closing ──────────────────────────────────────────────────────────────

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape and (self.cam or self.file_cap or self.synthetic):
            self._stop_source()                          # Esc leaves the preview first
            self._update_source_ui()
            return
        super().keyPressEvent(event)

    def done(self, code: int):
        self._stop_source()
        self._fetch_timer.stop()
        super().done(code)

    def preferences(self) -> dict:
        kind, index = self._source()
        return {"name": self.name_edit.text().strip(), "signaling": self.server_edit.text().strip(),
                "source": kind if kind != "camera" else "camera", "camera": index if kind == "camera" else 0,
                "file": self.file_path or "", "size": list(self._size()),
                "quality": self.quality_box.currentData(), "fps": self.fps_box.currentData(),
                "roi": self.roi_check.isChecked(), "preview_self": self.self_check.isChecked(),
                "show_roi": self.outline_check.isChecked(), "roi_preview": self.roi_preview_check.isChecked(),
                "audio": self.audio_check.isChecked(), "translate_server": self.translate_edit.text().strip(),
                "speaks": self.speaks_box.currentData(), "hear": self.hear_box.currentData(),
                "input_device": self.mic_box.currentData(), "output_device": self.speaker_box.currentData()}


def run_lobby(**defaults) -> Optional[LobbyResult]:
    """Show the lobby and block; returns the choices (and remembers them), or None if closed."""
    ui.ensure_app()
    prefs = load_prefs()
    merged = {**prefs, **{k: v for k, v in defaults.items() if v not in (None, "")}}
    dlg = LobbyDialog(merged)
    dlg.exec()
    result = dlg.result_value
    if result is not None:
        save_prefs(**dlg.preferences())
    dlg.deleteLater()
    return result
