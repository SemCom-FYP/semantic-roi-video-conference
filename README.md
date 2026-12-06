# ROI neural video conference

A multi-party video call whose video is coded by the **semantic ROI codec** (DCVC-UF low delay
plus a per-block quantisation-step map that gives faces and people more bits than the
background). It is built from the pieces of `../fomm_conference`, with the face-animation
model replaced by an ordinary neural *video* codec:

| | `fomm_conference` | `roi_conference` |
|---|---|---|
| What is sent | 10 keypoints + Jacobians (130 B / frame) | a coded video frame (ROI codec, roughly 100-400 kbps) |
| Receiver renders | a generated face from a portrait | the decoded picture itself, so it shows the real room, hands, objects |
| Portrait exchange, calibration | yes | not needed |
| Loss handling | none needed (a pose can be skipped) | XOR parity, freeze + refresh frame, safety key frame |
| Signaling, Opus audio + translation, A/V sync, call window | `fomm_conference` | **the same modules** (imported, not copied) |

Rate control, packet format, jitter buffer and loss policy are those of the `roi-stream`
project (`stream/`); the codec is `roi-stream/codec/`. See that project's `PROGRESS.md` for the
codec's measured results.

## Run

The ROI codec needs its compiled extensions. On Windows they are built as described in
`roi-stream/scripts/windows/README.md` (MSVC + CUDA 12.6); on Linux/WSL use
`roi-stream/scripts/setup.sh`. Point the app at that project (default lookup: `./roi-stream`, then
`C:\dcvc_win\roi-stream`):

```
set ROI_STREAM_DIR=C:\dcvc_win\roi-stream
pip install -r roi_conference/requirements.txt        # on top of the codec's own requirements
```

From the repository root (with no `--room` the lobby opens; `--lobby` forces it, `--headless` skips it):

```
python -m roi_conference.signaling                    # once, anywhere reachable
python -m roi_conference.client --room demo --name Alice
python -m roi_conference.client --room demo --name Bob --signaling ws://<signaling-host>:8765/ws
```

* The lobby remembers your choices in `~/.roi_conference/lobby.json`.
* Any clip or stream instead of a webcam: `--source clip.yuv --size 832x480`, `--source synthetic`,
  or an ffmpeg input.
* Listen-only: `--camera -1`.
* No audio / no translation server: `--no-audio`. Otherwise audio works as in `fomm_conference`
  (`--speaks`, `--hear`, `--translate-server`).
* On one machine without internet add `--stun` (with no value) to skip the STUN server.
* Everyone in a room should use the same `--size` (width a multiple of 16, height even), and
  **the same build of the codec**: a stream made by one build (e.g. Linux torch 2.2 / CUDA 12.1)
  does not decode correctly with another (e.g. Windows torch 2.11 / CUDA 12.8). Same machine type
  and same environment is the safe choice.

### The lobby

Before joining you see your camera (nothing is sent yet; the camera opens only when you turn it on, and
again when you join) and choose:

* **Your video:** camera 0-3, a video file, or a test pattern; with *Show what the codec will protect* the
  semantic ROI models run on the preview and outline the face (green) and person (orange) - the parts that
  will get more bits than the background. Picture size (640x360 ... 1280x720), quality preset (starting
  target and ceiling; the sender then adapts to what the others receive), frame rate, ROI coding on/off,
  self-preview of the decoded stream, outline during the call.
* **Room:** name, *Create* a fresh room code or *Join* one (live rooms and who is in them are listed from the
  signaling server), signaling server address.
* **Audio:** voice and translation on/off, the language you speak and want to hear, microphone, speaker,
  translation server.
* A line at the bottom checks for a CUDA GPU (via `nvidia-smi`) and shows its free memory; the Join button
  is disabled if the ROI codec is not found, with the reason shown.

### In the call

| Key | |
|---|---|
| R | ROI coding on/off (off = plain DCVC through the same pipeline, to see what the ROI layer changes) |
| P | self preview: decode your own stream locally, to see what the others see |
| V | with preview on, swap camera and decoded picture |
| O | outline the ROI map (green = face, orange = person) |
| S / Q | snapshot / leave |

Tile captions show frame rate, bitrate, latency (from clock sync), lost / repaired packets, and
A/V sync. A tile says **Frozen** while it waits for a refresh frame after a loss.

## How it works

```
camera -> semantic ROI (CPU) -> ROI codec encode -> packets (+parity) -> every peer (datachannel, unreliable)
                                                                     <- reports, refresh requests (ctrl channel)
every peer: packets -> jitter/loss policy -> ROI decoder -> picture buffer -> shown when the peer's audio reaches it
```

* One coded stream serves the whole room (the same bytes to everyone), so there is one encoder.
  The slowest/lossiest peer's report drives the rate; any peer's refresh request, or a newcomer,
  makes the next frame an intra frame; a safety intra frame is sent every 5 s.
* Video packets and Opus packets carry the same capture clock, so a picture is held until its
  moment comes up on that peer's audio playhead (up to 5 s; beyond that it is shown live).
* **One decoder process per remote participant** (and one for the self preview), each about
  0.5-0.7 GB of GPU memory; the main process only encodes. This is not only for speed: the Windows
  build of DCVC's CUDA extension crashes (access violation within seconds) once a process holds
  more than two codec instances - measured: encoder + 1 decoder ran 4/4 times for 30 s, encoder +
  2 decoders crashed 4/4 times; the Linux build does not show it. `--prebuild N` (default 1) starts
  N decoder processes with the app; more start when more people join (a few seconds before their
  video appears, your own video is not affected). Decoder processes are reused when people leave.
* After a stall of your own sender the rate estimator ignores reports for 1.5 s, and its estimate
  never falls below `--min-kbps` on a false congestion alarm.

## Check it without a camera or network

```
python -m roi_conference.selftest          # encoder -> packets with random loss -> receiver
```

and, with the signaling server running, two or three `--headless --source <clip> --duration N`
clients print one status line per second (`TX ...`, `RX[name] ...`); `--snapshot out.png` saves the
call window (with `QT_QPA_PLATFORM=offscreen`, which has no fonts, so text shows as boxes).

## Known limits

* Tested here only on one machine (loopback, up to three client processes for 70 s together), with clips
  as the video source; audio was only checked to start (microphone opens, an unreachable translation
  server is reported and video continues), not with a real server or voice. The webcam, microphone/translation path, real networks and the lobby are not
  tested; there is no lobby (name and room come from the command line).
* The ROI analysis runs on the CPU (selfie segmenter + YuNet, every 2nd frame) and the codec needs
  a CUDA GPU on every participant.
* The ROI codec costs whole-frame PSNR in return for face quality (see roi-stream's results);
  people other than the main subject are covered by the "person" level only as far as the
  segmenter finds them.
* Each participant adds a decoder process (GPU memory and a CUDA context); on a 4 GB GPU the number of
  simultaneous remote participants is limited by that, which has not been measured here.
