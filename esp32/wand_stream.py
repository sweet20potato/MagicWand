#更新完要上傳至ESP32，然後py -m mpremote connect COM5 reset
from machine import Pin, I2C
import time
import struct

# -------------------------
# 1. 初始化 GY-91
# -------------------------

i2c = I2C(
    0,
    scl=Pin(22),
    sda=Pin(21),
    freq=400000
)

MPU_ADDR = 0x68

who_am_i = i2c.readfrom_mem(
    MPU_ADDR, 0x75, 1
)[0]

print("WHO_AM_I:", hex(who_am_i))

if who_am_i != 0x70:
    raise Exception("MPU6500 識別碼不符合預期")

# -------------------------
# 2. 設定感測器
# -------------------------

# 喚醒感測器
i2c.writeto_mem(MPU_ADDR, 0x6B, b'\x00')

# 加速度量程 ±2g
i2c.writeto_mem(MPU_ADDR, 0x1C, b'\x00')

# 陀螺儀量程 ±500度/秒
i2c.writeto_mem(MPU_ADDR, 0x1B, b'\x08')

time.sleep_ms(100)

# -------------------------
# 3. 開始傳送資料
# -------------------------

print("time_ms,ax,ay,az,gx,gy,gz")

start = time.ticks_ms()

while True:

    # 讀取14 bytes
    data = i2c.readfrom_mem(
        MPU_ADDR, 0x3B, 14
    )

    values = struct.unpack(">hhhhhhh", data)

    # 加速度
    ax = values[0] / 16384
    ay = values[1] / 16384
    az = values[2] / 16384

    # 陀螺儀
    gx = values[4] / 65.5
    gy = values[5] / 65.5
    gz = values[6] / 65.5

    # 時間戳記
    elapsed = time.ticks_diff(
        time.ticks_ms(), start
    )

    # 傳送 CSV
    print("{},{:.4f},{:.4f},{:.4f},{:.3f},{:.3f},{:.3f}".format(
        elapsed,
        ax, ay, az,
        gx, gy, gz
    ))

    time.sleep_ms(10)
