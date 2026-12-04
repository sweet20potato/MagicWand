
import asyncio
import math

from collections import deque
from ble_receiver import BLEReceiver


# ==========================================
# 1. 基本參數
# ==========================================

START_THRESHOLD = 60.0
START_CONFIRM_SAMPLES = 3

STOP_THRESHOLD = 20.0
STILL_DURATION_MS = 500

PRE_TRIGGER_MS = 200
RECORD_DURATION_MS = 3000

COOLDOWN_MS = 800

MIN_SAMPLES = 200
MAX_SAMPLE_GAP_MS = 100

TICKS_PERIOD = 1 << 30


# ==========================================
# 2. 時間差計算
# ==========================================

def ticks_diff(new, old):

    return (
        (new - old + TICKS_PERIOD // 2)
        % TICKS_PERIOD
        - TICKS_PERIOD // 2
    )


# ==========================================
# 3. 自動施法偵測器
# ==========================================

class GestureDetector:

    def __init__(self, on_gesture=None):

        self.on_gesture = on_gesture

        self.gesture_count = 0
        self.rejected_count = 0

        self.reset()


    def reset(self):

        self.state = "IDLE"

        self.pre_buffer = deque()

        self.record_buffer = []

        self.start_confirm_count = 0

        self.record_start_time = None

        self.cooldown_start_time = None

        self.still_start_time = None

        self.previous_timestamp = None

        self.latest_gyro = 0.0


    # ======================================
    # 4. 計算角速度合成值
    # ======================================

    def gyro_magnitude(self, sample):

        gx = sample["gx"]
        gy = sample["gy"]
        gz = sample["gz"]

        return math.sqrt(
            gx * gx
            + gy * gy
            + gz * gz
        )


    # ======================================
    # 5. 更新預觸發緩衝區
    # ======================================

    def update_pre_buffer(self, sample):

        self.pre_buffer.append(sample)

        now = sample["time_ms"]

        while self.pre_buffer:

            oldest = self.pre_buffer[0]["time_ms"]

            if ticks_diff(now, oldest) > PRE_TRIGGER_MS:

                self.pre_buffer.popleft()

            else:

                break


    # ======================================
    # 6. 開始錄製
    # ======================================

    def start_recording(self):

        self.state = "RECORDING"

        self.record_buffer = list(
            self.pre_buffer
        )

        self.record_start_time = (
            self.record_buffer[0]["time_ms"]
        )

        self.pre_buffer.clear()

        self.start_confirm_count = 0

        print("\n" + "=" * 50)
        print("偵測到施法動作！")
        print("開始自動錄製...")
        print(
            f"觸發角速度："
            f"{self.latest_gyro:.2f} °/s"
        )
        print(
            f"預錄資料："
            f"{len(self.record_buffer)} 筆"
        )


    # ======================================
    # 7. 進入冷卻狀態
    # ======================================

    def enter_cooldown(self, now):

        self.state = "COOLDOWN"

        self.cooldown_start_time = now

        self.still_start_time = None

        self.start_confirm_count = 0

        self.pre_buffer.clear()

        self.record_buffer = []

        self.record_start_time = None

        print("等待魔法棒恢復靜止...")


    # ======================================
    # 8. 完成錄製
    # ======================================

    def finish_recording(self, now):

        samples = self.record_buffer.copy()

        sample_count = len(samples)

        duration = ticks_diff(
            samples[-1]["time_ms"],
            samples[0]["time_ms"]
        )

        print("錄製完成！")
        print(f"資料筆數：{sample_count}")
        print(f"資料時間：{duration} ms")

        if duration > 0:

            frequency = (
                (sample_count - 1)
                * 1000
                / duration
            )

            print(
                f"平均資料頻率："
                f"{frequency:.2f} Hz"
            )

        if sample_count < MIN_SAMPLES:

            self.rejected_count += 1

            print("資料筆數不足，本次捨棄。")

            self.enter_cooldown(now)

            return

        self.gesture_count += 1

        print(
            f"成功擷取第 "
            f"{self.gesture_count} 次施法"
        )

        self.enter_cooldown(now)

        # 將完整資料交給後續辨識模組
        if self.on_gesture is not None:

            self.on_gesture(samples)


    # ======================================
    # 9. 處理每一筆感測器資料
    # ======================================

    def process_sample(self, sample):

        now = sample["time_ms"]

        self.latest_gyro = (
            self.gyro_magnitude(sample)
        )

        # 檢查資料是否出現過大的時間間隔
        if self.previous_timestamp is not None:

            interval = ticks_diff(
                now,
                self.previous_timestamp
            )

            if (
                interval <= 0
                or interval > MAX_SAMPLE_GAP_MS
            ):

                if self.state == "RECORDING":

                    self.rejected_count += 1

                    print(
                        "錄製期間資料中斷，"
                        "本次施法捨棄。"
                    )

                    self.enter_cooldown(now)

                self.pre_buffer.clear()

                self.start_confirm_count = 0

                self.still_start_time = None

                self.previous_timestamp = now

                return

        self.previous_timestamp = now

        # ----------------------------------
        # IDLE：等待施法
        # ----------------------------------

        if self.state == "IDLE":

            self.update_pre_buffer(sample)

            if self.latest_gyro >= START_THRESHOLD:

                self.start_confirm_count += 1

            else:

                self.start_confirm_count = 0

            if (
                self.start_confirm_count
                >= START_CONFIRM_SAMPLES
            ):

                self.start_recording()

        # ----------------------------------
        # RECORDING：錄製三秒資料
        # ----------------------------------

        elif self.state == "RECORDING":

            self.record_buffer.append(sample)

            elapsed = ticks_diff(
                now,
                self.record_start_time
            )

            if elapsed >= RECORD_DURATION_MS:

                self.finish_recording(now)

        # ----------------------------------
        # COOLDOWN：等待恢復靜止
        # ----------------------------------

        elif self.state == "COOLDOWN":

            cooldown_elapsed = ticks_diff(
                now,
                self.cooldown_start_time
            )

            if self.latest_gyro <= STOP_THRESHOLD:

                if self.still_start_time is None:

                    self.still_start_time = now

                still_elapsed = ticks_diff(
                    now,
                    self.still_start_time
                )

                if (
                    cooldown_elapsed >= COOLDOWN_MS
                    and still_elapsed >= STILL_DURATION_MS
                ):

                    self.state = "IDLE"

                    self.pre_buffer.clear()

                    self.start_confirm_count = 0

                    self.still_start_time = None

                    print("準備完成，可以再次施法！")
                    print("=" * 50)

            else:

                self.still_start_time = None


# ==========================================
# 10. 單獨測試 GestureDetector
# ==========================================

async def test_detector():

    callback_count = 0

    def handle_gesture(samples):

        nonlocal callback_count

        callback_count += 1

        print(
            f"Gesture Callback："
            f"收到 {len(samples)} 筆資料"
        )

    detector = GestureDetector(
        on_gesture=handle_gesture
    )

    receiver = BLEReceiver(
        on_data=detector.process_sample
    )

    print("=" * 55)
    print("MagicWand 自動施法偵測測試")
    print("=" * 55)

    print(
        f"開始門檻：{START_THRESHOLD} °/s"
    )

    print(
        f"靜止門檻：{STOP_THRESHOLD} °/s"
    )

    print(
        f"錄製時間：{RECORD_DURATION_MS} ms"
    )

    print(
        f"預錄時間：{PRE_TRIGGER_MS} ms"
    )

    try:

        connected = await receiver.connect()

        if not connected:

            return

        print("\n等待施法...")
        print("請直接揮動魔法棒")
        print("不需要按 Enter")
        print("按 Ctrl+C 結束測試")

        while receiver.is_connected:

            await asyncio.sleep(0.1)

    finally:

        await receiver.disconnect()

        print("\n" + "=" * 55)
        print("自動施法偵測測試結果")
        print("=" * 55)

        print(
            "有效感測器資料：",
            receiver.packet_count
        )

        print(
            "成功擷取施法次數：",
            detector.gesture_count
        )

        print(
            "捨棄施法次數：",
            detector.rejected_count
        )

        print(
            "Gesture Callback 次數：",
            callback_count
        )

        print(
            "錯誤封包數：",
            receiver.invalid_packets
        )

        print(
            "異常間隔次數：",
            receiver.gap_count
        )

        print("=" * 55)


if __name__ == "__main__":

    try:

        asyncio.run(test_detector())

    except KeyboardInterrupt:

        print("\n結束自動施法偵測測試")
