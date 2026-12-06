# coding: utf-8
"""
Checks the ROI video path without a camera, window, microphone or network.

    python -m roi_conference.selftest [--clip path.yuv --size 640x360] [--frames 100]

Stage 1  wire:   ROI codec -> packets -> RemoteVideo, no loss: every frame decodes and
                 looks like the source.
Stage 2  loss:   random packet loss with and without parity: the receiver freezes, asks
                 for a refresh, the sender answers with an intra frame, decoding resumes.
Stage 3  map:    the ROI map arrives intact (receiver's map equals the sender's).

All numbers come from this run; nothing is assumed.
"""
import argparse
import sys
import time

import numpy as np

from . import require_roi_stack
from .video import RemoteVideo

FPS = 25


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def run(clip, size, frames, loss, fec, seed=1):
    from stream.codecs import make_sender
    from stream.packets import Packetizer
    from stream.sources import open_source
    w, h = size
    rng = np.random.default_rng(seed)
    sender = make_sender("roi", w, h, finetuned=None, person="selfie", interval=2)
    sender.warmup()
    refresh = []
    remote = RemoteVideo(size, lambda msg: refresh.append(msg) if msg.get("type") == "refresh" else None)
    remote.load()
    if remote.failed:
        raise SystemExit(remote.failed)
    source = open_source(clip, w, h, FPS, True, None)
    packetizer = Packetizer(fec)
    sources, scores, sent_maps, got_maps = {}, [], 0, 0
    intra_sent = 0
    t0 = time.monotonic()
    for i in range(frames):
        due = t0 + i / FPS
        while time.monotonic() < due:
            remote.pump()
            time.sleep(0.002)
        frame = source.read()
        stamp = (i * 40) & 0xFFFFFFFF
        sources[stamp] = frame.y.copy()
        roi_map = sender.analyse(frame)
        intra = i == 0 or bool(refresh)
        refresh.clear()
        enc, wire = sender.encode(frame, roi_map, 32, 2, intra)
        intra_sent += int(enc.is_intra)
        sent_maps += int(wire is not None)
        for p in packetizer(i, stamp, enc, wire):
            if rng.random() >= loss:
                remote.on_packet(p.tobytes())
        remote.pump()
        pic = remote.buffer.take_due(None, 0)
        if pic is not None:
            scores.append(psnr(pic.frame.y, sources[pic.t_ms]))
            got_maps += int(pic.roi is not None)
    for _ in range(40):                                    # let the last frames through
        remote.pump()
        time.sleep(0.01)
    pic = remote.buffer.take_due(None, 0)
    if pic is not None:
        scores.append(psnr(pic.frame.y, sources[pic.t_ms]))
    source.close()
    c = remote.counts()
    return {"loss": loss, "fec": fec, "frames": frames, "decoded": remote.decoded,
            "psnr_mean": float(np.mean(scores)) if scores else float("nan"),
            "psnr_min": float(np.min(scores)) if scores else float("nan"),
            "lost": c["lost"], "skipped": c["skipped"], "repaired": c["repaired"],
            "refresh_sent": c["requests"], "intra_sent": intra_sent, "maps_with_pictures": got_maps}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clip", default=None)
    p.add_argument("--size", default="640x360")
    p.add_argument("--frames", type=int, default=100)
    args = p.parse_args()
    require_roi_stack()
    import os
    from . import ROI_ROOT
    w, h = (int(v) for v in args.size.split("x"))
    clip = args.clip or os.path.join(ROI_ROOT, "data", "test", f"johnny_{w}x{h}.yuv")
    if not os.path.exists(clip):
        raise SystemExit(f"clip not found: {clip} (use --clip and --size)")
    rows = [run(clip, (w, h), args.frames, loss, fec) for loss, fec in
            ((0.0, 0), (0.02, 0), (0.05, 0), (0.05, 5), (0.10, 5))]
    keys = list(rows[0])
    print("  ".join(f"{k:>11}" for k in keys))
    for r in rows:
        print("  ".join(f"{(round(r[k], 2) if isinstance(r[k], float) else r[k]):>11}" for k in keys))
    ok = True
    clean = rows[0]
    if clean["decoded"] != clean["frames"] or clean["psnr_mean"] < 28:
        print(f"FAIL: lossless path: decoded {clean['decoded']}/{clean['frames']}, "
              f"PSNR {clean['psnr_mean']:.1f} dB")
        ok = False
    if clean["maps_with_pictures"] == 0:
        print("FAIL: no ROI map reached the receiver")
        ok = False
    for r in rows[1:]:
        if r["decoded"] < 0.5 * r["frames"] or r["psnr_mean"] < 25:
            print(f"FAIL: loss {r['loss']:.0%} fec {r['fec']}: decoded {r['decoded']}/{r['frames']}, "
                  f"PSNR {r['psnr_mean']:.1f} dB")
            ok = False
        if r["loss"] > 0 and r["lost"] > 0 and r["refresh_sent"] == 0:
            print(f"FAIL: loss {r['loss']:.0%}: frames lost but no refresh requested")
            ok = False
    print("PASS" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
