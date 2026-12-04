
from pathlib import Path
import time
import serial
import numpy as np
import joblib

# ==========================================
# 1. 基本設定
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT_DIR / "models" /
    "gesture_classifier_v2.joblib"
)

PORT = "COM5"
BAUDRATE = 115200

RECORD_SECONDS = 3
MIN_SAMPLES = 100

SPELL_NAMES = {
    "lumos": "路摸思",
    "wingardium_leviosa": "飄浮咒",
    "avada_kedavra": "索命咒",
    "expelliarmus": "繳械咒"
}

# ==========================================
# 2. 載入 V2 模型
# ==========================================

print("正在載入 V2 魔法辨識模型...")

model_data = joblib.load(MODEL_PATH)

model = model_data["model"]

TARGET_LENGTH = model_data["target_length"]

print("V2 模型載入成功！")

# ==========================================
# 3. 資料重取樣
# ==========================================

def resample_data(data, target_length):

    old_index = np.linspace(
        0, 1, len(data)
    )

    new_index = np.linspace(
        0, 1, target_length
    )

    result = np.zeros(
        (target_length, data.shape[1])
    )

    for i in range(data.shape[1]):

        result[:, i] = np.interp(
            new_index,
            old_index,
            data[:, i]
        )

    return result

# ==========================================
# 4. 特徵處理
# ==========================================

def extract_features(data):

    data = resample_data(
        data,
        TARGET_LENGTH
    )

    acc_magnitude = np.linalg.norm(
        data[:, 0:3],
        axis=1
    )

    gyro_magnitude = np.linalg.norm(
        data[:, 3:6],
        axis=1
    )

    features = np.column_stack([
        data,
        acc_magnitude,
        gyro_magnitude
    ])

    return features.flatten()

# ==========================================
# 5. 錄製感測器資料
# ==========================================

def record_data(ser):

    rows = []

    # 清除倒數期間累積的舊資料
    ser.reset_input_buffer()

    start_time = time.monotonic()

    while (
        time.monotonic() - start_time
        < RECORD_SECONDS
    ):

        line = ser.readline().decode(
            "utf-8",
            errors="ignore"
        ).strip().lstrip("~")

        parts = line.split(",")

        if len(parts) != 7:
            continue

        try:

            values = [
                float(x) for x in parts
            ]

            if not np.isfinite(values).all():
                continue

            rows.append(values)

        except ValueError:
            continue

    return np.array(rows, dtype=float)

# ==========================================
# 6. 魔法辨識
# ==========================================

def predict_spell(data):

    # 移除第一欄時間戳記
    sensor_data = data[:, 1:7]

    features = extract_features(
        sensor_data
    )

    features = features.reshape(1, -1)

    prediction = model.predict(
        features
    )[0]

    return prediction

# ==========================================
# 7. 主程式
# ==========================================

def main():

    ser = None
    test_count = 0

    try:

        print("\n正在連接 ESP32...")

        ser = serial.Serial(
            PORT,
            BAUDRATE,
            timeout=0.2
        )

        time.sleep(2.5)

        ser.reset_input_buffer()

        print("ESP32 連線成功！")

        print("\n" + "=" * 50)
        print("魔法棒 V2 即時辨識系統")
        print("=" * 50)

        print("目前支援四種魔法：")

        for spell, name in SPELL_NAMES.items():
            print(f"- {spell} ({name})")

        while True:

            print("\n" + "=" * 50)

            command = input(
                "按 Enter 開始施法，"
                "輸入 q 結束："
            ).strip().lower()

            if command == "q":
                break

            if command != "":
                continue

            print("\n請準備施展魔法！")

            for i in [3, 2, 1]:

                print(f"{i}...")
                time.sleep(1)

            print("\n開始錄製！請施展魔法！")

            data = record_data(ser)

            print("\n錄製結束！")

            print("收到資料筆數：", len(data))

            if len(data) < MIN_SAMPLES:

                print("資料太少，無法辨識。")
                continue

            intervals = np.diff(data[:, 0])

            if np.any(intervals <= 0):

                print("時間戳記異常，請重新測試。")
                continue

            duration = data[-1, 0] - data[0, 0]

            if duration < 2000:

                print("資料時間不足，請重新測試。")
                continue

            print(f"資料時間：{duration:.0f} ms")

            prediction = predict_spell(data)

            chinese_name = SPELL_NAMES.get(
                prediction,
                prediction
            )

            test_count += 1

            print("\n" + "=" * 50)

            print(f"第 {test_count} 次辨識")

            print("辨識結果：", prediction)

            print("魔法名稱：", chinese_name)

            print("=" * 50)

    except KeyboardInterrupt:

        print("\n使用者中斷程式。")

    except serial.SerialException as e:

        print("\n串列連線發生錯誤：", e)

    finally:

        if ser is not None and ser.is_open:

            ser.close()

        print("\nESP32 串列連線已關閉。")


if __name__ == "__main__":

    main()
