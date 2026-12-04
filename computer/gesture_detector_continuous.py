"""Configurable continuous recognition windows."""
from collections import deque
from gesture_detector import ticks_diff

WINDOW_MS = 3000
STEP_MS = 500
MIN_SAMPLES = 200
MOTION_THRESHOLD = 60.0
MOTION_SAMPLES = 3
MAX_GAP_MS = 100

class ContinuousGestureDetector:
    def __init__(self, on_gesture=None, window_ms=WINDOW_MS,
                 step_ms=STEP_MS, min_samples=MIN_SAMPLES):
        self.window_ms = window_ms
        self.step_ms = step_ms
        self.min_samples = min_samples
        self.on_gesture = on_gesture
        self.reset()

    def reset(self):
        self.state = 'IDLE'
        self.buffer = deque()
        self.previous = None
        self.last_check = None
        self.motion_count = 0

    def process_sample(self, sample):
        now = sample['time_ms']
        if self.previous is not None and not 0 < ticks_diff(now, self.previous) <= MAX_GAP_MS:
            self.reset()
        self.previous = now
        self.buffer.append(sample)
        # Keep the sample immediately before the window boundary.
        while len(self.buffer) > 1 and ticks_diff(now, self.buffer[1]['time_ms']) >= self.window_ms:
            self.buffer.popleft()
        if sum(sample[k] ** 2 for k in ('gx', 'gy', 'gz')) >= MOTION_THRESHOLD ** 2:
            self.motion_count += 1
        if ticks_diff(now, self.buffer[0]['time_ms']) < self.window_ms:
            return
        if self.last_check is not None and ticks_diff(now, self.last_check) < self.step_ms:
            return
        self.last_check = now
        # Require fresh motion, including on the first complete window.
        recent = sum(sum(s[k] ** 2 for k in ('gx', 'gy', 'gz')) >= MOTION_THRESHOLD ** 2
                     for s in self.buffer if 0 <= ticks_diff(now, s['time_ms']) < self.step_ms)
        active = recent >= MOTION_SAMPLES and self.motion_count >= MOTION_SAMPLES
        self.motion_count = 0
        if active and len(self.buffer) >= self.min_samples and self.on_gesture:
            self.on_gesture(list(self.buffer))
