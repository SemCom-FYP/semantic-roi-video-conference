"""Rule-based bandwidth estimate and quality control.

A much simpler relative of Google Congestion Control (GCC): the receiver reports
received rate, packet loss and queueing delay (one-way delay above its recent
minimum) every ~150 ms.

  loss > 10 %                 estimate *= 1 - loss/2
  queue delay > 60 ms         estimate = 0.85 * received rate
  loss < 2 %, queue < 30 ms   estimate grows 8 % per second, while it is being used
  otherwise                   hold

The encoder aims at `margin` * estimate (less the parity share) by moving the
global quality index (higher = better and bigger). At the lowest index and still
over budget it switches to the low-bandwidth ROI profile, then halves the frame rate.
"""
import math
from collections import deque

QP_MAX = 63


class Estimator:
    def __init__(self, start_kbps, low=15.0, high=4000.0):
        self.kbps, self.low, self.high = float(start_kbps), low, high
        self.last_cut = -1e9
        self.last_report = None

    def report(self, now, received_kbps, loss, queue_ms):
        dt = 0.15 if self.last_report is None else min(1.0, (now - self.last_report) / 1000.0)
        self.last_report = now
        may_cut = now - self.last_cut >= 600
        if queue_ms > 60 and may_cut:
            self.kbps = min(self.kbps, max(received_kbps, self.low)) * 0.85
            self.last_cut = now
        elif loss > 0.10 and may_cut:
            self.kbps *= 1 - 0.5 * min(loss, 0.6)
            self.last_cut = now
        elif loss < 0.02 and queue_ms < 30 and now - self.last_cut >= 1000:
            if received_kbps > 0.55 * self.kbps:
                self.kbps *= 1.08 ** dt
        self.kbps = min(self.high, max(self.low, self.kbps))
        return self.kbps


class RateController:
    def __init__(self, target_kbps=None, qp=32, fps=30, adaptive=False, margin=0.9,
                 profile=2, low_profile=3, max_kbps=4000.0):
        """target_kbps None: constant quality `qp`. adaptive: the target follows the
        network estimate, starting at target_kbps."""
        self.target = target_kbps
        self.qp = int(qp)
        self.fps, self.margin = fps, margin
        self.base_profile, self.low_profile, self.profile = profile, low_profile, profile
        self.skip_alternate = False
        self.estimator = Estimator(target_kbps, high=max_kbps) if adaptive and target_kbps else None
        self.sent = deque()                  # (time, bytes, intra)
        self.last_update = None
        self.parity_share = 0.0

    @property
    def budget_kbps(self):
        if self.target is None:
            return None
        if self.estimator:
            return self.margin * self.estimator.kbps / (1 + self.parity_share)
        return self.target / (1 + self.parity_share)

    def report(self, now, received_kbps, loss, queue_ms):
        if self.estimator:
            before = self.estimator.kbps
            self.estimator.report(now, received_kbps, loss, queue_ms)
            if self.estimator.kbps < 0.9 * before:      # react at once to a cut
                self.qp = max(0, self.qp + round(16 * math.log2(self.estimator.kbps / before)))
                self.sent.clear()
                self.last_update = now

    def measured_kbps(self, now, window=1000.0):
        while self.sent and now - self.sent[0][0] > window:
            self.sent.popleft()
        inter = [b for _, b, intra in self.sent if not intra]
        if len(inter) < 4:
            return None
        rate = self.fps / (2 if self.skip_alternate else 1)
        return sum(inter) / len(inter) * 8 * rate / 1000

    def frame(self, now, nbytes, intra):
        """Call after each coded frame."""
        self.sent.append((now, nbytes, intra))
        budget = self.budget_kbps
        if budget is None:
            return
        if self.last_update is None:
            self.last_update = now
        if now - self.last_update < 400:
            return
        measured = self.measured_kbps(now)
        if measured is None:
            return
        self.last_update = now
        error = math.log2(budget / measured)
        if abs(error) > 0.12:
            self.qp = int(min(QP_MAX, max(0, self.qp + max(-8, min(4, round(8 * error))))))
        if self.qp == 0 and measured > 1.15 * budget:
            if self.profile != self.low_profile:
                self.profile = self.low_profile
            elif measured > 1.3 * budget:
                self.skip_alternate = True
        elif self.qp >= 12:
            self.profile = self.base_profile
            self.skip_alternate = False
