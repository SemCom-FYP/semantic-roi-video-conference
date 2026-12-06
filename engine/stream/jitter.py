"""Receiver side of the transport, free of sockets, codecs and threads: packets in,
decode / loss / refresh-request decisions out. All times are in milliseconds.

Loss policy
  * XOR parity repairs one missing packet per group.
  * A frame that is still incomplete `jitter_ms` after a later frame started to
    arrive is lost. From then on inter frames cannot be decoded: the last good
    picture stays on screen and a refresh is requested (and requested again every
    `retry_ms`) until an intra or refresh frame arrives.
  * A complete intra/refresh frame is decoded at once, whatever is missing before it.
"""
from dataclasses import dataclass, field

from stream.net import unwrap
from stream.packets import INTER, PARITY, recover

DECODE, LOST, SKIPPED = 'decode', 'lost', 'skipped'


@dataclass
class Incoming:
    number: int
    first_arrival: float
    timestamp: int = 0
    count: int = 0
    frame_type: int = INTER
    packets: dict = field(default_factory=dict)
    parity: list = field(default_factory=list)
    completed: float = None
    repaired: int = 0

    @property
    def complete(self):
        return self.completed is not None

    @property
    def intra(self):
        return self.complete and self.frame_type != INTER

    def head(self):
        return self.packets[0]

    def payload(self):
        return b''.join(self.packets[i].payload for i in range(self.count))


class Assembler:
    def __init__(self):
        self.frames = {}
        self.latest = 0
        self.floor = 0          # frames below this are finished with

    def add(self, packet, arrival):
        number = unwrap(packet.frame, self.latest, 1 << 16)
        if number < self.floor:
            return None
        self.latest = max(self.latest, number)
        frame = self.frames.get(number)
        if frame is None:
            frame = self.frames[number] = Incoming(number, arrival, packet.timestamp)
        if frame.complete:
            return frame
        frame.count = packet.count
        if packet.frame_type == PARITY:
            frame.parity.append(packet)
        else:
            frame.frame_type = packet.frame_type
            frame.packets[packet.index] = packet
        for parity in frame.parity:
            lost = recover(parity, frame.packets)
            if lost is not None:
                frame.packets[lost.index] = lost
                frame.frame_type = lost.frame_type
                frame.repaired += 1
        if len(frame.packets) == frame.count:
            frame.completed = arrival
        return frame

    def drop_below(self, number):
        self.floor = max(self.floor, number)
        for n in [n for n in self.frames if n < number]:
            del self.frames[n]


class Playout:
    def __init__(self, jitter_ms=40.0, retry_ms=120.0, stall_ms=250.0):
        self.jitter_ms, self.retry_ms, self.stall_ms = jitter_ms, retry_ms, stall_ms
        self.assembler = Assembler()
        self.next = None             # number of the frame we want
        self.waiting = True          # no reference picture yet: only intra will do
        self.last_request = None
        self.lost_at = -1            # newest frame known to be lost
        self.counts = {DECODE: 0, LOST: 0, SKIPPED: 0, 'repaired': 0, 'requests': 0}

    def add(self, packet, arrival):
        frame = self.assembler.add(packet, arrival)
        if self.next is None and frame is not None:
            self.next = frame.number
        return frame

    def _take(self, frame, kind):
        self.counts[kind] += 1
        self.counts['repaired'] += frame.repaired
        self.next = frame.number + 1
        self.assembler.drop_below(self.next)
        return kind, frame

    def poll(self, now):
        """-> list of (DECODE | LOST | SKIPPED, Incoming-or-frame-number) in order."""
        out = []
        frames = self.assembler.frames
        while self.next is not None:
            frame = frames.get(self.next)
            if frame is not None and frame.complete:
                if frame.intra:
                    self.waiting = False
                    out.append(self._take(frame, DECODE))
                elif self.waiting:
                    out.append(self._take(frame, SKIPPED))
                else:
                    out.append(self._take(frame, DECODE))
                continue
            intra = min((n for n, f in frames.items() if n > self.next and f.intra), default=None)
            if intra is not None:
                for n in range(self.next, intra):
                    older = frames.get(n)
                    kind = SKIPPED if older is not None and older.complete else LOST
                    self.counts[kind] += 1
                    out.append((kind, n))
                self.next = intra
                self.assembler.drop_below(intra)
                continue
            later = [f.first_arrival for n, f in frames.items() if n > self.next]
            overdue = later and now - min(later) >= self.jitter_ms
            stalled = frame is not None and now - frame.first_arrival >= self.stall_ms
            if overdue or stalled:
                self.counts[LOST] += 1
                out.append((LOST, self.next))
                self.lost_at = self.next
                self.waiting = True
                self.next += 1
                self.assembler.drop_below(self.next)
                continue
            break
        return out

    def refresh_request(self, now):
        """If a request is due, the newest frame we are stuck behind, else None. The
        sender ignores it when it has already sent an intra frame after that one."""
        if not self.waiting or self.next is None:
            self.last_request = None
            return None
        if self.lost_at < 0 and self.counts[SKIPPED] == 0:
            return None               # still waiting for the very first frame
        if self.last_request is not None and now - self.last_request < self.retry_ms:
            return None
        self.last_request = now
        self.counts['requests'] += 1
        return max(self.lost_at, self.next - 1)

    def next_deadline(self, now):
        """Longest time poll() can safely be left uncalled."""
        later = [f.first_arrival for n, f in self.assembler.frames.items()
                 if self.next is not None and n > self.next]
        if later:
            return max(0.0, min(later) + self.jitter_ms - now)
        return 20.0
