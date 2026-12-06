"""Live sender.

    python -m stream.sender --source data/test/johnny_832x480.yuv --loop --kbps 150 --adaptive

Pipeline, one thread each: capture -> ROI analysis -> encode + packetize + send.
A control thread answers pings and takes the receiver's reports and refresh requests.
"""
import argparse
import csv
import queue
import threading
import time

from stream import net
from stream.codecs import NAMES, make_sender
from stream.packets import MTU, Packetizer
from stream.rate import RateController
from stream.sources import open_source

LOG_FIELDS = ['second', 'fps', 'kbps', 'qp', 'profile', 'budget_kbps', 'reported_loss', 'queue_ms',
              'fec_group', 'intra', 'refresh_requests', 'dropped', 'roi_ms', 'encode_ms']
FRAME_FIELDS = ['number', 'source_index', 'timestamp', 'bytes', 'packets', 'intra', 'qp',
                'roi_bytes', 'roi_ms', 'encode_ms']
END = object()


def parse_address(text, port=5004):
    host, _, p = text.partition(':')
    return host or '127.0.0.1', int(p or port)


def parse_size(text):
    w, h = text.lower().split('x')
    return int(w), int(h)


class Sender:
    def __init__(self, args):
        self.args = args
        self.width, self.height = parse_size(args.size)
        self.dest = parse_address(args.dest)
        self.codec = make_sender(args.codec, self.width, self.height, fps=args.fps, kbps=args.kbps,
                                 **({} if args.codec == 'av1' else
                                    {'finetuned': args.finetuned, 'person': args.person,
                                     'interval': args.roi_interval}
                                    if args.codec == 'roi' else {}))
        self.rate = RateController(None if args.codec == 'av1' else args.kbps, qp=args.qp,
                                   fps=args.fps, adaptive=args.adaptive, max_kbps=args.max_kbps)
        self.packetizer = Packetizer(0)
        self.video = net.udp_socket()
        self.control = net.udp_socket(('0.0.0.0', args.control_port or self.dest[1] + 1))
        self.peer = None
        self.ready = threading.Event()
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.refresh_for = None
        self.requests = 0
        self.loss, self.queue_ms = 0.0, 0.0
        self.dropped = 0
        self.number = 0
        self.last_intra = -1

    # ------------------------------------------------------------- threads
    def control_loop(self):
        while not self.stop.is_set():
            message, address = net.read_message(self.control)
            if message is None:
                continue
            kind = message['t']
            if kind == 'ping':
                self.peer = address
                net.send_message(self.control, address, 'pong', t1=message['t1'], t2=net.stamp())
                self.ready.set()
            elif kind == 'report':
                with self.lock:
                    self.loss = 0.7 * self.loss + 0.3 * message['loss']
                    self.queue_ms = message['queue']
                    self.rate.report(net.now_ms(), message['kbps'], message['loss'], message['queue'])
            elif kind == 'refresh':
                with self.lock:
                    lost = net.unwrap(message['lost'], self.number, 1 << 16)
                    self.requests += 1
                    # a loss older than our latest intra frame is already being repaired
                    if lost >= self.last_intra:
                        self.refresh_for = lost

    def capture_loop(self, source, out):
        period = 1.0 / self.args.fps
        due = time.monotonic()
        index = 0
        while not self.stop.is_set() and (not self.args.frames or index < self.args.frames):
            frame = source.read()
            if frame is None:
                break
            if not source.live:                       # replay a file at real-time speed
                delay = due - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                due = max(due + period, time.monotonic() - period)
            item = (index, net.stamp(), frame)
            index += 1
            if self.args.no_drop:
                out.put(item)
                continue
            while True:
                try:
                    out.put_nowait(item)
                    break
                except queue.Full:                    # stay live: drop the oldest picture
                    try:
                        out.get_nowait()
                        self.dropped += 1
                    except queue.Empty:
                        pass
        out.put(END)

    def analyse_loop(self, source, out):
        while True:
            item = source.get()
            if item is END:
                out.put(END)
                return
            t0 = time.perf_counter()
            roi_map = self.codec.analyse(item[2])
            out.put((*item, roi_map, (time.perf_counter() - t0) * 1000))

    # ---------------------------------------------------------------- main
    def fec_group(self):
        if self.args.fec != 'auto':
            return int(self.args.fec)
        return self.args.fec_size if self.loss > 0.005 else 0

    def send(self, packets):
        # spread large frames over part of the frame interval instead of one burst
        gap = 0.4 / self.args.fps / len(packets) if len(packets) > 4 else 0.0
        total = 0
        for packet in packets:
            data = packet.tobytes()
            assert len(data) <= MTU
            try:
                self.video.sendto(data, self.dest)
            except OSError:
                pass
            total += len(data)
            if gap:
                time.sleep(gap)
        return total

    def run(self):
        args = self.args
        print(f'warming up {args.codec} at {self.width}x{self.height} ...', flush=True)
        self.codec.warmup()
        threading.Thread(target=self.control_loop, daemon=True).start()
        if not args.no_wait:
            print(f'waiting for the receiver on control port {self.control.getsockname()[1]} ...',
                  flush=True)
            if not self.ready.wait(args.wait_seconds):
                raise SystemExit('no receiver')
        source = open_source(args.source, self.width, self.height, args.fps, args.loop, None)
        raw, analysed = queue.Queue(maxsize=1), queue.Queue(maxsize=1)
        threading.Thread(target=self.capture_loop, args=(source, raw), daemon=True).start()
        threading.Thread(target=self.analyse_loop, args=(raw, analysed), daemon=True).start()

        log = _writer(args.log, LOG_FIELDS)
        frames_log = _writer(args.frames_log, FRAME_FIELDS)
        started = second = time.monotonic()
        window = {'frames': 0, 'bytes': 0, 'intra': 0, 'roi': 0.0, 'enc': 0.0}
        last_intra_time = None
        print('streaming', flush=True)
        try:
            while True:
                item = analysed.get()
                if item is END:
                    break
                index, timestamp, frame, roi_map, roi_ms = item
                now = time.monotonic()
                with self.lock:
                    intra = (last_intra_time is None or self.refresh_for is not None
                             or (args.intra_seconds and now - last_intra_time >= args.intra_seconds))
                    qp, profile = self.rate.qp, self.rate.profile
                    skip = self.rate.skip_alternate and index % 2 == 1 and not intra
                if skip:
                    continue
                t0 = time.perf_counter()
                enc, roi = self.codec.encode(frame, roi_map, qp, profile, bool(intra))
                encode_ms = (time.perf_counter() - t0) * 1000
                with self.lock:
                    if enc.is_intra:
                        self.last_intra = self.number
                        self.refresh_for = None
                        last_intra_time = now
                    self.packetizer.fec_group = self.fec_group()
                    number = self.number
                    self.number += 1
                packets = self.packetizer(number, timestamp, enc, roi)
                nbytes = self.send(packets)
                with self.lock:
                    parity = sum(len(p.tobytes()) for p in packets if p.frame_type == 3)
                    self.rate.parity_share = 0.9 * self.rate.parity_share + 0.1 * parity / max(
                        1, nbytes - parity)
                    self.rate.frame(net.now_ms(), nbytes - parity, enc.is_intra)
                frames_log([number, index, timestamp, nbytes, len(packets), int(enc.is_intra), enc.qp,
                            3 + len(roi[1]) if roi else 0, round(roi_ms, 2), round(encode_ms, 2)])
                window['frames'] += 1
                window['bytes'] += nbytes
                window['intra'] += int(enc.is_intra)
                window['roi'] += roi_ms
                window['enc'] += encode_ms
                if time.monotonic() - second >= 1.0:
                    self.report_second(log, window, started, second)
                    second = time.monotonic()
                    window = {k: 0 for k in window}
        except KeyboardInterrupt:
            pass
        finally:
            time.sleep(0.4)
            if self.peer:
                for _ in range(5):
                    net.send_message(self.control, self.peer, 'end', frames=self.number)
                    time.sleep(0.05)
            self.stop.set()
            source.close()
        print(f'sent {self.number} frames, {self.dropped} captured frames dropped', flush=True)

    def report_second(self, log, w, started, second):
        span = time.monotonic() - second
        n = max(1, w['frames'])
        budget = self.rate.budget_kbps
        row = [round(time.monotonic() - started, 1), round(w['frames'] / span, 1),
               round(w['bytes'] * 8 / 1000 / span, 1), self.rate.qp, self.rate.profile,
               round(budget, 1) if budget else '', round(self.loss, 4), round(self.queue_ms, 1),
               self.packetizer.fec_group, w['intra'], self.requests, self.dropped,
               round(w['roi'] / n, 2), round(w['enc'] / n, 2)]
        log(row)
        print(' '.join(f'{k}={v}' for k, v in zip(LOG_FIELDS, row)), flush=True)


def _writer(path, fields):
    if not path:
        return lambda row: None
    fp = open(path, 'w', newline='')
    writer = csv.writer(fp)
    writer.writerow(fields)

    def write(row):
        writer.writerow(row)
        fp.flush()
    return write


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--source', default='synthetic', help='synthetic, camera[:N], clip.yuv/.y4m, or any ffmpeg input')
    p.add_argument('--size', default='832x480')
    p.add_argument('--fps', type=int, default=30)
    p.add_argument('--dest', default='127.0.0.1:5004')
    p.add_argument('--control-port', type=int, help='default: video port + 1')
    p.add_argument('--codec', choices=NAMES, default='roi')
    p.add_argument('--kbps', type=float, help='target bitrate (default: constant quality --qp)')
    p.add_argument('--adaptive', action='store_true', help='let the target follow the network, starting at --kbps')
    p.add_argument('--max-kbps', type=float, default=2000.0)
    p.add_argument('--qp', type=int, default=32, help='quality index 0..63, higher is better')
    p.add_argument('--fec', default='auto', help="'auto' (on while loss is reported) or packets per parity, 0 = off")
    p.add_argument('--fec-size', type=int, default=5)
    p.add_argument('--intra-seconds', type=float, default=5.0, help='safety refresh period, 0 = off')
    p.add_argument('--finetuned', help='fine-tuned ROI checkpoint (both ends must use the same)')
    p.add_argument('--person', default='selfie', help='selfie, yolo11n, yolov8n or none')
    p.add_argument('--roi-interval', type=int, default=2)
    p.add_argument('--loop', action='store_true')
    p.add_argument('--frames', type=int, default=0, help='stop after this many captured frames')
    p.add_argument('--no-drop', action='store_true', help='encode every frame even if behind (measurements)')
    p.add_argument('--no-wait', action='store_true', help='do not wait for the receiver')
    p.add_argument('--wait-seconds', type=float, default=120.0)
    p.add_argument('--log', help='per-second CSV')
    p.add_argument('--frames-log', help='per-frame CSV')
    return p


def main():
    Sender(parser().parse_args()).run()


if __name__ == '__main__':
    main()
