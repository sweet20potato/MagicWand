
import asyncio
import struct
import time

from bleak import BleakScanner, BleakClient


# ==========================================
# 1. 基本設定
# ==========================================

DEVICE_NAME = "MagicWand"

TX_UUID = "6E400003-B5A3-F393-E0A9-E50E24DCCA9E"

PACKET_FORMAT = "<Ihhhhhh"
PACKET_SIZE = struct.calcsize(PACKET_FORMAT)

ACC_SCALE = 16384.0
GYRO_SCALE = 65.5

TICKS_PERIOD = 1 << 30
GAP_THRESHOLD_MS = 20


# ==========================================
# 2. BLE 接收器
# ==========================================

class BLEReceiver:

    def __init__(self, on_data=None):

        # 每收到一筆資料時呼叫的函式
        self.on_data = on_data

        self.client = None

        self.running = False

        self.packet_count = 0
        self.invalid_packets = 0
        self.invalid_timestamps = 0
        self.gap_count = 0

        self.previous_timestamp = None
        self.latest_data = None


    # ======================================
    # 3. 接收與解碼 BLE 封包
    # ======================================

    def notification_handler(self, sender, data):

        if len(data) != PACKET_SIZE:

            self.invalid_packets += 1

            return

        (
            time_ms,
            raw_ax,
            raw_ay,
            raw_az,
            raw_gx,
            raw_gy,
            raw_gz
        ) = struct.unpack(PACKET_FORMAT, data)

        # 檢查時間戳記
        if self.previous_timestamp is not None:

            interval = (
                time_ms - self.previous_timestamp
            ) % TICKS_PERIOD

            if not 0 < interval < TICKS_PERIOD // 2:

                self.invalid_timestamps += 1

                return

            if interval > GAP_THRESHOLD_MS:

                self.gap_count += 1

        self.previous_timestamp = time_ms

        # 轉換為與訓練資料相同的單位及精度
        ax = round(raw_ax / ACC_SCALE, 4)
        ay = round(raw_ay / ACC_SCALE, 4)
        az = round(raw_az / ACC_SCALE, 4)

        gx = round(raw_gx / GYRO_SCALE, 3)
        gy = round(raw_gy / GYRO_SCALE, 3)
        gz = round(raw_gz / GYRO_SCALE, 3)

        # 建立一筆完整感測器資料
        sample = {
            "time_ms": time_ms,
            "ax": ax,
            "ay": ay,
            "az": az,
            "gx": gx,
            "gy": gy,
            "gz": gz
        }

        self.latest_data = sample

        self.packet_count += 1

        # 將資料交給下一個模組
        if self.on_data is not None:

            self.on_data(sample)


    # ======================================
    # 4. 搜尋並連接魔法棒
    # ======================================

    async def connect(self):

        print("正在搜尋 MagicWand...")

        device = await BleakScanner.find_device_by_name(
            DEVICE_NAME,
            timeout=15.0
        )

        if device is None:

            print("找不到 MagicWand！")

            return False

        print("找到魔法棒！")
        print("裝置名稱：", device.name)
        print("裝置位址：", device.address)

        self.client = BleakClient(device)

        print("正在建立 BLE 連線...")

        await self.client.connect()

        if not self.client.is_connected:

            print("BLE 連線失敗！")

            return False

        print("BLE 連線成功！")

        self.previous_timestamp = None

        await self.client.start_notify(
            TX_UUID,
            self.notification_handler
        )

        self.running = True

        print("開始接收六軸感測器資料")

        return True


    # ======================================
    # 5. 檢查連線狀態
    # ======================================

    @property
    def is_connected(self):

        return (
            self.client is not None
            and self.client.is_connected
        )


    # ======================================
    # 6. 停止接收並中斷連線
    # ======================================

    async def disconnect(self):

        self.running = False

        if self.client is not None:

            try:

                if self.client.is_connected:

                    await self.client.stop_notify(
                        TX_UUID
                    )

            finally:

                if self.client.is_connected:

                    await self.client.disconnect()

                self.client = None

        print("BLE 連線已關閉")


# ==========================================
# 7. 單獨測試 BLEReceiver
# ==========================================

async def test_receiver():

    callback_count = 0

    def handle_sensor_data(sample):

        nonlocal callback_count

        callback_count += 1

    receiver = BLEReceiver(
        on_data=handle_sensor_data
    )

    print("=" * 55)
    print("MagicWand BLEReceiver 模組測試")
    print("=" * 55)

    try:

        connected = await receiver.connect()

        if not connected:

            return

        print("按 Ctrl+C 結束測試")

        previous_count = receiver.packet_count
        previous_time = time.monotonic()

        while receiver.running and receiver.is_connected:

            await asyncio.sleep(1)

            now = time.monotonic()

            elapsed = now - previous_time

            received = (
                receiver.packet_count - previous_count
            )

            frequency = received / elapsed

            previous_count = receiver.packet_count
            previous_time = now

            sample = receiver.latest_data

            if sample is None:

                print("等待感測器資料...")

                continue

            print("-" * 55)

            print(
                f"接收頻率：{frequency:.2f} Hz"
            )

            print(
                f"累計資料：{receiver.packet_count} 筆"
            )

            print(
                f"Callback 次數：{callback_count}"
            )

            print(
                f"ax={sample['ax']:.4f}, "
                f"ay={sample['ay']:.4f}, "
                f"az={sample['az']:.4f}"
            )

            print(
                f"gx={sample['gx']:.3f}, "
                f"gy={sample['gy']:.3f}, "
                f"gz={sample['gz']:.3f}"
            )

            print(
                f"異常間隔：{receiver.gap_count} | "
                f"錯誤封包：{receiver.invalid_packets}"
            )

    finally:

        await receiver.disconnect()

        print("\n" + "=" * 55)
        print("BLEReceiver 測試結果")
        print("=" * 55)

        print(
            "有效封包數：",
            receiver.packet_count
        )

        print(
            "Callback 次數：",
            callback_count
        )

        print(
            "錯誤封包數：",
            receiver.invalid_packets
        )

        print(
            "異常時間戳記：",
            receiver.invalid_timestamps
        )

        print(
            "異常間隔次數：",
            receiver.gap_count
        )

        print("=" * 55)


if __name__ == "__main__":

    try:

        asyncio.run(test_receiver())

    except KeyboardInterrupt:

        print("\n結束 BLEReceiver 測試")
