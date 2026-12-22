"""FPS counter and per-stage timing."""
import time
from collections import deque
from contextlib import contextmanager
from statistics import median


class StageTimer:
    def __init__(self):
        self.ms = {}

    @contextmanager
    def stage(self, name):
        t0 = time.perf_counter()
        yield
        self.ms[name] = (time.perf_counter() - t0) * 1000


class FPSCounter:
    def __init__(self, window=30):
        self.recent = deque(maxlen=window)  # for the on-screen value
        self.all = []                       # for the final median
        self.last = time.perf_counter()

    def tick(self):
        now = time.perf_counter()
        dt = now - self.last
        self.last = now
        if dt > 0:
            self.recent.append(dt)
            self.all.append(1.0 / dt)

    @property
    def fps(self):
        return len(self.recent) / sum(self.recent) if self.recent else 0.0

    @property
    def median_fps(self):
        return median(self.all) if self.all else 0.0
