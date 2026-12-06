"""Clock and the small control channel.

Video packets go sender -> receiver (--port). Control messages are JSON datagrams
between the receiver and the sender's control port (--port + 1):
  receiver -> sender: ping, report, refresh
  sender -> receiver: pong, end
Timestamps are 32-bit milliseconds of the sender's monotonic clock; the receiver
learns the offset to its own clock from the pings.
"""
import json
import socket
import time

WRAP = 1 << 32


def now_ms():
    return time.monotonic() * 1000.0


def stamp():
    return int(now_ms()) % WRAP


def unwrap(value, reference, modulus):
    """The integer closest to `reference` that is congruent to `value`."""
    half = modulus // 2
    return int(reference) + (int(value) - int(reference) + half) % modulus - half


def udp_socket(bind=None, timeout=0.2):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 << 20)
    if bind:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(bind)
    sock.settimeout(timeout)
    return sock


def send_message(sock, address, kind, **fields):
    try:
        sock.sendto(json.dumps({'t': kind, **fields}).encode(), address)
    except OSError:
        pass


def read_message(sock):
    """-> (message dict, address) or (None, None) on timeout or junk."""
    try:
        data, address = sock.recvfrom(4096)
        message = json.loads(data)
        if isinstance(message, dict) and 't' in message:
            return message, address
    except (socket.timeout, ValueError, ConnectionError):
        pass
    return None, None


class ClockSync:
    """offset = sender clock - receiver clock, taken from the fastest recent ping."""

    def __init__(self, keep=20):
        self.samples = []
        self.keep = keep

    def add(self, sent, remote, received):
        self.samples.append((received - sent, remote - (sent + received) / 2))
        self.samples = self.samples[-self.keep:]

    @property
    def ready(self):
        return bool(self.samples)

    @property
    def offset(self):
        return min(self.samples)[1] if self.samples else 0.0

    @property
    def rtt(self):
        return min(self.samples)[0] if self.samples else 0.0

    def to_local(self, sender_stamp, now):
        """A 32-bit sender timestamp on the receiver's clock."""
        return unwrap(sender_stamp, now + self.offset, WRAP) - self.offset
