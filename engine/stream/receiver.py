"""Live receiver.

    python -m stream.receiver --size 832x480                       # window with overlay
    python -m stream.receiver --size 832x480 --headless --log rx.csv

Threads: network -> jitter buffer; decode; control (pings, reports); the main
thread shows each picture at capture time + network base delay + jitter buffer.
"""
import argparse
import csv
import queue
import threading
import time
from collections import deque

import cv2
import numpy as np

from stream import net
from stream.codecs import NAMES, make_receiver
from stream.jitter import DECODE, LOST, Playout
from stream.packets import Packet, parse_frame_payload
from stream.sender import _writer, parse_address, parse_size

LOG_FIELDS = ['second', 'fps', 'kbps', 'packet_loss', 'lost_frames', 'skipped_frames',
              'repaired_packets', 'refresh_requests', 'latency_ms_p50', 'latency_ms_p95',
              'frozen_ms', 'rtt_ms']
FRAME_FIELDS = ['number', 'status', 'intra', 'bytes', 'transit_ms', 'decode_ms', 'latency_ms',
                'shown_ms', 'repaired']
END = object()


class Stats:
    """What the sender is told, and the per-second log."""

    def __init__(self):
        self.lock = threading.Lock()
        self.bytes = deque()                  # (arrival, size)
        self.sequences = deque()              # (arrival, unwrapped seq)
        self.transit = deque()                # (arrival, arrival - capture), first packets
        self.highest = None
        self.total_bytes = 0

    def packet(self, now, packet, size, transit):
        with self.lock:
            seq = packet.seq if self.highest is None else net.unwrap(packet.seq, self.highest, 1 << 16)
            self.highest = seq if self.highest is None else max(self.highest, seq)
            self.sequences.append((now, seq))
            self.bytes.append((now, size))
            self.total_bytes += size
            if packet.index == 0 and transit is not None:
                self.transit.append((now, transit))
            for q, keep in ((self.bytes, 1000), (self.sequences, 1000), (self.transit, 10000)):
                while q and now - q[0][0] > keep:
                    q.popleft()

    def report(self, now):
        with self.lock:
            kbps = sum(s for t, s in self.bytes if now - t <= 500) * 8 / 500
            recent = [s for t, s in self.sequences if now - t <= 600]
            loss = 0.0
            if len(recent) > 1:
                expected = max(recent) - min(recent) + 1
                loss = max(0.0, 1 - len(set(recent)) / expected)
            queue_ms = 0.0
            late = [v for t, v in self.transit if now - t <= 400]
            if late:
                queue_ms = float(np.median(late) - min(v for _, v in self.transit))
            return kbps, loss, queue_ms


class Receiver:
    def __init__(self, args):
        self.args = args
        self.width, self.height = parse_size(args.size)
        self.codec = make_receiver(args.codec, self.width, self.height, finetuned=args.finetuned)
        self.video = net.udp_socket(('0.0.0.0', args.port), timeout=0.1)
        self.control = net.udp_socket(timeout=0.05)
        self.sender = parse_address(args.sender or f'127.0.0.1:{args.port + 1}', args.port + 1)
        self.clock = net.ClockSync()
        self.playout = Playout(args.jitter, args.retry)
        self.arrived = threading.Condition()
        self.pictures = queue.Queue()
        self.stats = Stats()
        self.stop = threading.Event()
        self.ended_at = None
        self.last_packet = None

    # ------------------------------------------------------------- threads
    def network_loop(self):
        while not self.stop.is_set():
            try:
                data = self.video.recv(2048)
                packet = Packet.frombytes(data)
            except (TimeoutError, OSError, ValueError):
                continue
            now = net.now_ms()
            transit = now - self.clock.to_local(packet.timestamp, now) if self.clock.ready else None
            self.stats.packet(now, packet, len(data), transit)
            with self.arrived:
                self.last_packet = now
                self.playout.add(packet, now)
                self.arrived.notify()

    def control_loop(self):
        next_ping = next_report = 0.0
        while not self.stop.is_set():
            now = net.now_ms()
            if now >= next_ping:
                net.send_message(self.control, self.sender, 'ping', t1=now)
                next_ping = now + (500 if len(self.clock.samples) >= 5 else 50)
            if now >= next_report and self.last_packet is not None:
                kbps, loss, queue_ms = self.stats.report(now)
                net.send_message(self.control, self.sender, 'report', kbps=kbps, loss=loss,
                                 queue=queue_ms)
                next_report = now + self.args.report_ms
            message, _ = net.read_message(self.control)
            if message is None:
                continue
            if message['t'] == 'pong':
                self.clock.add(message['t1'], net.unwrap(message['t2'], net.now_ms(), net.WRAP),
                               net.now_ms())
            elif message['t'] == 'end' and self.ended_at is None:
                self.ended_at = net.now_ms()

    def decode_loop(self):
        transits = deque(maxlen=90)
        while not self.stop.is_set():
            with self.arrived:
                now = net.now_ms()
                actions = self.playout.poll(now)
                request = self.playout.refresh_request(now)
                if not actions and request is None:
                    self.arrived.wait(max(0.002, self.playout.next_deadline(now) / 1000))
            if request is not None:
                net.send_message(self.control, self.sender, 'refresh', lost=request & 0xffff)
            for kind, item in actions:
                if kind != DECODE:
                    number = item if isinstance(item, int) else item.number
                    self.pictures.put({'number': number, 'status': kind})
                    continue
                size = sum(len(p.payload) + 12 for p in item.packets.values())
                capture = self.clock.to_local(item.timestamp, item.completed)
                transits.append(item.completed - capture)
                t0 = net.now_ms()
                try:
                    enc, wire = parse_frame_payload(item.head(), item.payload(),
                                                    (self.width, self.height))
                    if (enc.width, enc.height) != (self.width, self.height):
                        raise RuntimeError(f'stream is {enc.width}x{enc.height}: restart with --size')
                    frame = self.codec.decode(enc, wire)
                except Exception as err:  # noqa: BLE001 - treat as a lost frame and resynchronise
                    print(f'frame {item.number}: {err}', flush=True)
                    with self.arrived:
                        self.playout.waiting = True
                        self.playout.lost_at = item.number
                    self.pictures.put({'number': item.number, 'status': LOST})
                    continue
                roi = self.codec.roi_map
                self.pictures.put({
                    'number': item.number, 'status': DECODE, 'frame': frame, 'capture': capture,
                    'due': capture + min(transits) + self.args.jitter, 'intra': int(enc.is_intra),
                    'bytes': size, 'transit': item.completed - capture,
                    'decode': net.now_ms() - t0, 'repaired': item.repaired,
                    'roi': None if roi is None else roi.copy()})
            now = net.now_ms()
            idle = self.last_packet is not None and now - self.last_packet > self.args.idle_seconds * 1000
            if (self.ended_at and now - self.ended_at > 400) or idle:
                break
        self.pictures.put(END)

    # ---------------------------------------------------------------- main
    def render(self, item, kbps, latency, frozen):
        image = item['frame'].to_bgr()
        if self.args.show_roi and item['roi'] is not None:
            levels = cv2.resize(item['roi'], (item['roi'].shape[1] * 16, item['roi'].shape[0] * 16),
                                interpolation=cv2.INTER_NEAREST)[:self.height, :self.width]
            for level, colour in ((1, (0, 200, 255)), (2, (60, 220, 60))):
                contours, _ = cv2.findContours((levels >= level).astype(np.uint8), cv2.RETR_EXTERNAL,
                                               cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(image, contours, -1, colour, 1)
        if self.args.upscale > 1:
            image = cv2.resize(image, None, fx=self.args.upscale, fy=self.args.upscale,
                               interpolation=cv2.INTER_LANCZOS4)
        lines = [f'latency {latency:5.0f} ms', f'{kbps:6.0f} kbit/s',
                 f'lost {self.playout.counts[LOST]}  repaired {self.playout.counts["repaired"]}']
        if frozen:
            lines.append('FROZEN - waiting for refresh')
        for i, line in enumerate(lines):
            origin = (10, 22 + 20 * i)
            cv2.putText(image, line, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(image, line, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        return image

    def run(self):
        args = self.args
        print(f'warming up {args.codec} decoder at {self.width}x{self.height} ...', flush=True)
        self.codec.warmup()
        threads = [threading.Thread(target=f, daemon=True)
                   for f in (self.network_loop, self.control_loop, self.decode_loop)]
        for t in threads:
            t.start()
        print(f'listening on udp port {args.port}', flush=True)
        log = _writer(args.log, LOG_FIELDS)
        frames_log = _writer(args.frames_log, FRAME_FIELDS)
        record = open(args.record, 'wb') if args.record else None
        started = second = None
        window = _new_window()
        previous_counts = dict(self.playout.counts)
        previous_bytes, last_shown, image = 0, None, None
        try:
            while True:
                try:
                    item = self.pictures.get(timeout=0.05)
                except queue.Empty:
                    item = None
                if item is END:
                    break
                now = net.now_ms()
                if item is not None and item['status'] != DECODE:
                    frames_log([item['number'], item['status'], '', '', '', '', '', '', ''])
                    if image is not None and not args.headless:
                        frozen = image.copy()
                        cv2.putText(frozen, 'FROZEN', (10, frozen.shape[0] - 14), 0, 0.7, (0, 0, 255), 2)
                        cv2.imshow('receiver', frozen)
                elif item is not None:
                    delay = item['due'] - net.now_ms()
                    if delay > 0:
                        time.sleep(delay / 1000)
                    if not args.headless:
                        kbps = self.stats.report(net.now_ms())[0]
                        latency = net.now_ms() - item['capture']
                        image = self.render(item, kbps, latency, False)
                        cv2.imshow('receiver', image)
                        if cv2.waitKey(1) & 0xff in (ord('q'), 27):
                            break
                    shown = net.now_ms()
                    latency = shown - item['capture']
                    if started is None:
                        started = second = shown
                    if last_shown is not None:
                        gap = shown - last_shown
                        if gap > 1.8 * 1000 / args.fps:
                            window['frozen'] += gap - 1000 / args.fps
                    last_shown = shown
                    window['frames'] += 1
                    window['latency'].append(latency)
                    if record:
                        record.write(item['frame'].tobytes())
                    frames_log([item['number'], DECODE, item['intra'], item['bytes'],
                                round(item['transit'], 2), round(item['decode'], 2),
                                round(latency, 2), round(shown - started, 2), item['repaired']])
                if not args.headless and item is None:
                    cv2.waitKey(1)
                if second is not None and net.now_ms() - second >= 1000:
                    now = net.now_ms()
                    span = (now - second) / 1000
                    counts = dict(self.playout.counts)
                    delta = {k: counts[k] - previous_counts[k] for k in counts}
                    latency = window['latency'] or [float('nan')]
                    frozen = window['frozen']
                    if window['frames'] == 0:
                        frozen = span * 1000
                    row = [round((now - started) / 1000, 1), round(window['frames'] / span, 1),
                           round((self.stats.total_bytes - previous_bytes) * 8 / 1000 / span, 1),
                           round(self.stats.report(now)[1], 4), delta['lost'], delta['skipped'],
                           delta['repaired'], delta['requests'], round(float(np.median(latency)), 1),
                           round(float(np.percentile(latency, 95)), 1), round(frozen, 1),
                           round(self.clock.rtt, 1)]
                    log(row)
                    print(' '.join(f'{k}={v}' for k, v in zip(LOG_FIELDS, row)), flush=True)
                    previous_counts, previous_bytes = counts, self.stats.total_bytes
                    second, window = now, _new_window()
        except KeyboardInterrupt:
            pass
        finally:
            self.stop.set()
            for t in threads:
                t.join(timeout=2)
            if record:
                record.close()
            if not args.headless:
                cv2.destroyAllWindows()
        c = self.playout.counts
        print(f"done: decoded {c['decode']}, lost {c['lost']}, skipped {c['skipped']}, "
              f"repaired packets {c['repaired']}, refresh requests {c['requests']}", flush=True)


def _new_window():
    return {'frames': 0, 'latency': [], 'frozen': 0.0}


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--port', type=int, default=5004)
    p.add_argument('--sender', help="sender's control address, default 127.0.0.1:<port+1>")
    p.add_argument('--size', default='832x480')
    p.add_argument('--fps', type=int, default=30)
    p.add_argument('--codec', choices=NAMES, default='roi')
    p.add_argument('--finetuned')
    p.add_argument('--jitter', type=float, default=40.0, help='jitter buffer, ms')
    p.add_argument('--retry', type=float, default=120.0, help='repeat a refresh request after this, ms')
    p.add_argument('--report-ms', type=float, default=150.0)
    p.add_argument('--idle-seconds', type=float, default=5.0, help='stop after this long without packets')
    p.add_argument('--headless', action='store_true')
    p.add_argument('--upscale', type=float, default=1.0, help='display scale (Lanczos)')
    p.add_argument('--show-roi', action='store_true', help='outline the received ROI map')
    p.add_argument('--log', help='per-second CSV')
    p.add_argument('--frames-log', help='per-frame CSV')
    p.add_argument('--record', help='write every shown picture to this .yuv')
    return p


def main():
    Receiver(parser().parse_args()).run()


if __name__ == '__main__':
    main()
