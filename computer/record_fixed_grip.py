
import csv
import time
import serial
import numpy as np

from pathlib import Path

# =====================================
# 1. 基本設定
# =====================================

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "dataset_fixed_grip"

PORT = "COM5"
BAUD = 115200

RECORD_SECONDS = 3
MIN_SAMPLES = 100

GESTURES = {
    "1": ("lumos", "路摸思"),
    "2": ("wingardium_leviosa", "飄浮咒"),
    "3": ("avada_kedavra", "索命咒"),
    "4": ("expelliarmus", "繳械咒")
}

ANGLES = {
    "1": ("center", "正面 0°"),
    "2": ("left", "左偏 -45°"),
    "3": ("right", "右偏 +45°")
}

COLUMNS = [
    "time_ms",
    "ax", "ay", "az",
    "gx", "gy", "gz"
]

# =====================================
# 2. 建立資料夾
# =====================================

for gesture, _ in GESTURES.values():
    (DATA_DIR / gesture).mkdir(
        parents=True,
        exist_ok=True
    )

# =====================================
# 3. 統計錄製數量
# =====================================

def count_samples(gesture, angle):
    folder = DATA_DIR / gesture

    return len(list(
        folder.glob(f"{gesture}_{angle}_*.csv")
    ))


def show_progress(gesture):
    total = 0

    for angle, angle_name in ANGLES.values():
        count = count_samples(gesture, angle)
        total += count

        print(f"{angle_name}: {count}/10 筆")

    print(f"總錄製數量：{total}/30 筆")


# =====================================
# 4. 自動產生檔案名稱
# =====================================

def next_file_path(gesture, angle):
    folder = DATA_DIR / gesture
    number = 1

    while True:
        filename = f"{gesture}_{angle}_{number:03d}.csv"
        path = folder / filename

        if not path.exists():
            return path

        number += 1


# =====================================
# 5. 錄製感測器資料
# =====================================

def record_data(ser):
    data = []

    # 清除準備及倒數期間的舊資料
    ser.reset_input_buffer()

    print("\n開始錄製！請施展魔法！")

    start = time.monotonic()

    while time.monotonic() - start < RECORD_SECONDS:

        line = ser.readline().decode(
            "utf-8",
            errors="ignore"
        ).strip()

        # 處理 ESP32 資料前方的 ~ 符號
        line = line.lstrip("~")

        parts = line.split(",")

        if len(parts) != 7:
            continue

        try:
            values = [float(x) for x in parts]

            if not np.all(np.isfinite(values)):
                continue

            data.append(values)

        except ValueError:
            continue

    print("\n錄製結束！")
    print("收到資料筆數：", len(data))

    return data


# =====================================
# 6. 儲存資料
# =====================================

def save_data(data, gesture, angle):

    if len(data) < MIN_SAMPLES:
        print("資料太少，本次不儲存。")
        return

    timestamps = np.array([row[0] for row in data])
    duration = timestamps[-1] - timestamps[0]

    if np.any(np.diff(timestamps) <= 0):
        print("時間戳記異常，本次不儲存。")
        return

    if duration < 2000:
        print("有效資料時間不足，本次不儲存。")
        return

    file_path = next_file_path(gesture, angle)

    with open(
        file_path,
        "x",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        writer.writerows(data)

    print("資料時間：", round(duration), "ms")
    print("儲存成功！")
    print("檔案：", file_path.name)


# =====================================
# 7. 主程式
# =====================================

def main():

    print("正在連接 ESP32...")

    with serial.Serial(
        PORT,
        BAUD,
        timeout=0.2
    ) as ser:

        time.sleep(2.5)
        ser.reset_input_buffer()

        print("ESP32 連線成功！")

        while True:

            print("\n" + "=" * 50)
            print("魔法棒 V2 固定握持方向錄製系統")
            print("=" * 50)

            for key, (gesture, name) in GESTURES.items():
                print(f"{key}. {gesture} ({name})")

            print("q. 結束程式")

            choice = input(
                "\n請選擇魔法："
            ).strip().lower()

            if choice == "q":
                break

            if choice not in GESTURES:
                print("選項錯誤，請重新輸入。")
                continue

            gesture, gesture_name = GESTURES[choice]

            # 選擇握持角度
            while True:

                print("\n" + "=" * 40)
                print("目前魔法：", gesture_name)
                show_progress(gesture)

                print("\n1. 正面 0°")
                print("2. 左偏 -45°")
                print("3. 右偏 +45°")
                print("q. 返回魔法選單")

                angle_choice = input(
                    "\n請選擇握持角度："
                ).strip().lower()

                if angle_choice == "q":
                    break

                if angle_choice not in ANGLES:
                    print("選項錯誤。")
                    continue

                angle, angle_name = ANGLES[angle_choice]

                # 持續錄製
                while True:

                    print("\n" + "-" * 40)
                    print("魔法：", gesture_name)
                    print("握持角度：", angle_name)
                    print(
                        "目前資料數：",
                        count_samples(gesture, angle),
                        "/10"
                    )

                    command = input(
                        "\n按 Enter 開始錄製，"
                        "輸入 q 返回角度選單："
                    ).strip().lower()

                    if command == "q":
                        break

                    if command != "":
                        continue

                    print("\n請準備施展魔法！")

                    for i in range(3, 0, -1):
                        print(f"{i}...")
                        time.sleep(1)

                    data = record_data(ser)

                    save_data(
                        data,
                        gesture,
                        angle
                    )

    print("ESP32 串列連線已關閉。")


if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        print("\n使用者結束程式。")

    except serial.SerialException as e:
        print("\n串列連線發生錯誤：", e)
