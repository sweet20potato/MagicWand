
import asyncio
import struct
import time

from bleak import BleakScanner
from bleak import BleakClient


# ==========================================
# 1. 基本設定
# ==========================================

DEVICE_NAME = "MagicWand"

TX_UUID = (
    "6E400003-B5A3-F393-E0A9-E50E24DCCA9E"
)

PACKET_FORMAT = "<Ihhhhhh"

PACKET_SIZE = struct.calcsize(
    PACKET_FORMAT
)

ACC_SCALE = 16384.0
GYRO_SCALE = 65.5

TARGET_INTERVAL_MS = 13

# MicroPython ESP32 常見 ticks_ms 週期
TICKS_PERIOD = 1 << 30

# 超過 20 ms 視為異常間隔
GAP_THRESHOLD_MS = 20


# ==========================================
# 2. 統計變數
# ==========================================

packet_count = 0
invalid_packets = 0

previous_timestamp = None

interval_sum = 0
interval_count = 0

min_interval = float("inf")
max_interval = 0

gap_count = 0
invalid_timestamps = 0

latest_data = None

max_acc = 0.0
max_gyro = 0.0


# ==========================================
# 3. 接收 BLE Notification
# ==========================================

def notification_handler(sender, data):

    global packet_count
    global invalid_packets

    global previous_timestamp
    global interval_sum
    global interval_count
    global min_interval
    global max_interval

    global gap_count
    global invalid_timestamps
    global latest_data

    global max_acc
    global max_gyro

    # 檢查封包大小
    if len(data) != PACKET_SIZE:

        invalid_packets += 1

        return

    # 解碼原始整數
    (
        time_ms,
        raw_ax,
        raw_ay,
        raw_az,
        raw_gx,
        raw_gy,
        raw_gz

    ) = struct.unpack(
        PACKET_FORMAT,
        data
    )

    # 轉換成原本訓練資料的單位及精度
    ax = round(raw_ax / ACC_SCALE, 4)
    ay = round(raw_ay / ACC_SCALE, 4)
    az = round(raw_az / ACC_SCALE, 4)

    gx = round(raw_gx / GYRO_SCALE, 3)
    gy = round(raw_gy / GYRO_SCALE, 3)
    gz = round(raw_gz / GYRO_SCALE, 3)

    # 統計感測器時間間隔
    if previous_timestamp is not None:

        interval = (
            time_ms - previous_timestamp
        ) % TICKS_PERIOD

        if 0 < interval < TICKS_PERIOD // 2:

            interval_sum += interval

            interval_count += 1

            min_interval = min(
                min_interval,
                interval
            )

            max_interval = max(
                max_interval,
                interval
            )

            if interval > GAP_THRESHOLD_MS:

                gap_count += 1

        else:

            invalid_timestamps += 1

    previous_timestamp = time_ms

    # 更新最大絕對值
    max_acc = max(
        max_acc,
        abs(ax),
        abs(ay),
        abs(az)
    )

    max_gyro = max(
        max_gyro,
        abs(gx),
        abs(gy),
        abs(gz)
    )

    # 保存最新一筆資料
    latest_data = (
        time_ms,
        ax, ay, az,
        gx, gy, gz
    )

    packet_count += 1


# ==========================================
# 4. 顯示每秒統計結果
# ==========================================

async def show_live_data(client):

    previous_count = packet_count

    previous_time = time.monotonic()

    while client.is_connected:

        await asyncio.sleep(1)

        now = time.monotonic()

        elapsed = now - previous_time

        received = (
            packet_count - previous_count
        )

        frequency = received / elapsed

        previous_count = packet_count

        previous_time = now

        if latest_data is None:

            print("等待感測器資料...")

            continue

        (
            time_ms,
            ax, ay, az,
            gx, gy, gz

        ) = latest_data

        print("-" * 55)

        print(
            f"接收頻率：{frequency:.2f} Hz"
            f" | 累計：{packet_count} 筆"
        )

        print(
            f"加速度(g)："
            f" ax={ax:7.4f}"
            f" ay={ay:7.4f}"
            f" az={az:7.4f}"
        )

        print(
            f"角速度(°/s)："
            f" gx={gx:8.3f}"
            f" gy={gy:8.3f}"
            f" gz={gz:8.3f}"
        )

        print(
            f"異常間隔：{gap_count}"
            f" | 錯誤封包：{invalid_packets}"
        )


# ==========================================
# 5. 最終統計
# ==========================================

def show_summary():

    print("\n" + "=" * 55)

    print("BLE 感測器傳輸測試結果")

    print("=" * 55)

    print(
        f"有效封包數：{packet_count}"
    )

    print(
        f"錯誤封包數：{invalid_packets}"
    )

    print(
        f"異常時間戳記：{invalid_timestamps}"
    )

    if interval_count > 0:

        average_interval = (
            interval_sum / interval_count
        )

        average_frequency = (
            1000 / average_interval
        )

        gap_ratio = (
            gap_count / interval_count * 100
        )

        print(
            f"平均資料間隔："
            f"{average_interval:.2f} ms"
        )

        print(
            f"最小資料間隔："
            f"{min_interval} ms"
        )

        print(
            f"最大資料間隔："
            f"{max_interval} ms"
        )

        print(
            f"平均有效資料頻率："
            f"{average_frequency:.2f} Hz"
        )

        print(
            f"異常間隔次數："
            f"{gap_count}"
        )

        print(
            f"異常間隔比例："
            f"{gap_ratio:.2f}%"
        )

    print(
        f"加速度單軸最大絕對值："
        f"{max_acc:.4f} g"
    )

    print(
        f"角速度單軸最大絕對值："
        f"{max_gyro:.3f} °/s"
    )

    print("=" * 55)


# ==========================================
# 6. 主程式
# ==========================================

async def main():

    print("=" * 55)

    print("MagicWand BLE 真實感測器測試")

    print("=" * 55)

    print("\n正在搜尋 MagicWand...")

    device = await BleakScanner.find_device_by_name(
        DEVICE_NAME,
        timeout=15.0
    )

    if device is None:

        print("找不到 MagicWand！")

        return

    print("找到魔法棒！")

    print("裝置名稱：", device.name)

    print("裝置位址：", device.address)

    print("\n正在建立 BLE 連線...")

    async with BleakClient(device) as client:

        print(
            "連線狀態：",
            client.is_connected
        )

        await client.start_notify(
            TX_UUID,
            notification_handler
        )

        print("\n開始接收真實六軸資料")

        print("按 Ctrl+C 結束測試\n")

        try:

            await show_live_data(client)

        finally:

            if client.is_connected:

                await client.stop_notify(
                    TX_UUID
                )


# ==========================================
# 7. 啟動程式
# ==========================================

if __name__ == "__main__":

    try:

        asyncio.run(main())

    except KeyboardInterrupt:

        print("\n結束 BLE 測試。")

    finally:

        show_summary()
