"""Reuse V2 connection, queue, model and lifecycle; use continuous detection for both states."""
from wand_controller import WandController as BaseController, WAITING, PLAYING, GAME_OVER
from gesture_detector_continuous import ContinuousGestureDetector

class WandController(BaseController):
    def __init__(self):
        super().__init__()
        self.continuous_detector = ContinuousGestureDetector(self._handle_gesture)
        self.lumos_detector = ContinuousGestureDetector(
            self._handle_gesture,
            window_ms=1000,
            step_ms=200,
            min_samples=65,
            motion_threshold=120.0
        )

    def _handle_sensor_data(self, sample):
        with self.state_lock:
            state = self.game_state
            version = self.state_version
        if self.detector_version != version:
            self.detector.reset()
            self.continuous_detector.reset()
            self.lumos_detector.reset()
            self.detector_version = version
            self.record_version = None
        if self.stop_event.is_set() or state == GAME_OVER:
            return
        if state == PLAYING:
            self.record_version = version
            self.continuous_detector.process_sample(sample)
        elif state == WAITING:
            self.record_version = version
            self.lumos_detector.process_sample(sample)
