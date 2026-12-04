from machine import Pin, I2C
from micropython import const

import bluetooth
import struct
import time


# ==========================================
# 1. 基本設定
# ==========================================

DEVICE_NAME = "MagicWand"

# 13 ms 約等於 76.9 Hz
SAMPLE_INTERVAL_MS = 13

MPU_ADDR = 0x68

_IRQ_CENTRAL_CONNECT = const(1)
_IRQ_CENTRAL_DISCONNECT = const(2)

_FLAG_READ = const(0x0002)
_FLAG_NOTIFY = const(0x0010)


# ==========================================
# 2. 初始化 GY-91
# ==========================================

i2c = I2C(
    0,
    scl=Pin(22),
    sda=Pin(21),
    freq=400000
)

who_am_i = i2c.readfrom_mem(
    MPU_ADDR, 0x75, 1
)[0]

print("WHO_AM_I:", hex(who_am_i))

if who_am_i != 0x70:
    raise Exception(
        "MPU6500 識別碼不符合預期"
    )


# ==========================================
# 3. 設定感測器
# ==========================================

# 喚醒感測器
i2c.writeto_mem(
    MPU_ADDR, 0x6B, b'\x00'
)

# 加速度量程 ±2g
i2c.writeto_mem(
    MPU_ADDR, 0x1C, b'\x00'
)

# 陀螺儀量程 ±500 度/秒
i2c.writeto_mem(
    MPU_ADDR, 0x1B, b'\x08'
)

time.sleep_ms(100)

print("MPU6500 initialized")


# ==========================================
# 4. BLE UUID
# ==========================================

SERVICE_UUID = bluetooth.UUID(
    "6E400001-B5A3-F393-E0A9-E50E24DCCA9E"
)

TX_UUID = bluetooth.UUID(
    "6E400003-B5A3-F393-E0A9-E50E24DCCA9E"
)

TX_CHARACTERISTIC = (
    TX_UUID,
    _FLAG_READ | _FLAG_NOTIFY
)

WAND_SERVICE = (
    SERVICE_UUID,
    (TX_CHARACTERISTIC,)
)


# ==========================================
# 5. 初始化 BLE
# ==========================================

ble = bluetooth.BLE()

ble.active(True)

((tx_handle,),) = ble.gatts_register_services(
    (WAND_SERVICE,)
)

connections = set()

need_advertise = False


# ==========================================
# 6. 建立 BLE 廣播資料
# ==========================================

def advertising_payload(name):

    payload = bytearray()

    payload.extend(b"\x02\x01\x06")

    name_bytes = name.encode("utf-8")

    payload.extend(
        bytes((len(name_bytes) + 1, 0x09))
    )

    payload.extend(name_bytes)

    return payload


def advertise():

    payload = advertising_payload(
        DEVICE_NAME
    )

    ble.gap_advertise(
        100000,
        adv_data=payload
    )

    print("BLE advertising:", DEVICE_NAME)


# ==========================================
# 7. BLE 連線事件
# ==========================================

def ble_irq(event, data):

    global need_advertise

    if event == _IRQ_CENTRAL_CONNECT:

        conn_handle, addr_type, addr = data

        connections.add(conn_handle)

        print("Computer connected!")

    elif event == _IRQ_CENTRAL_DISCONNECT:

        conn_handle, addr_type, addr = data

        connections.discard(conn_handle)

        print("Computer disconnected!")

        need_advertise = True


ble.irq(ble_irq)


# ==========================================
# 8. 讀取 MPU6500 原始六軸資料
# ==========================================

def read_sensor():

    data = i2c.readfrom_mem(
        MPU_ADDR, 0x3B, 14
    )

    values = struct.unpack(
        ">hhhhhhh",
        data
    )

    # 加速度原始整數
    ax = values[0]
    ay = values[1]
    az = values[2]

    # values[3] 是溫度，略過

    # 陀螺儀原始整數
    gx = values[4]
    gy = values[5]
    gz = values[6]

    return ax, ay, az, gx, gy, gz


# ==========================================
# 9. 傳送 BLE 感測器資料
# ==========================================

def send_sensor_data():

    ax, ay, az, gx, gy, gz = read_sensor()

    time_ms = time.ticks_ms()

    # 4 Bytes 時間戳記
    # 12 Bytes 六軸資料
    # 合計 16 Bytes

    packet = struct.pack(
        "<Ihhhhhh",
        time_ms,
        ax, ay, az,
        gx, gy, gz
    )

    for conn_handle in tuple(connections):

        try:

            ble.gatts_notify(
                conn_handle,
                tx_handle,
                packet
            )

        except OSError:

            # 可能正在斷線或傳輸暫時失敗
            # 不讓整個程式因此停止
            pass


# ==========================================
# 10. 主程式
# ==========================================

print("=" * 40)
print("MagicWand BLE Sensor Stream")
print("=" * 40)

print("Accelerometer: +/- 2g")
print("Gyroscope: +/- 500 deg/s")
print("Sample interval:", SAMPLE_INTERVAL_MS, "ms")
print("Packet size: 16 Bytes")

advertise()

next_sample = time.ticks_ms()

while True:

    # 斷線後重新廣播
    if need_advertise:

        need_advertise = False

        advertise()

    # 尚未連線
    if not connections:

        time.sleep_ms(20)

        next_sample = time.ticks_ms()

        continue

    # 固定取樣時間
    now = time.ticks_ms()

    if time.ticks_diff(now, next_sample) >= 0:

        send_sensor_data()

        next_sample = time.ticks_add(
            next_sample,
            SAMPLE_INTERVAL_MS
        )

        # 如果處理時間過長，避免連續補送
        if time.ticks_diff(
            time.ticks_ms(),
            next_sample
        ) >= 0:

            next_sample = time.ticks_add(
                time.ticks_ms(),
                SAMPLE_INTERVAL_MS
            )

    else:

        time.sleep_ms(1)
