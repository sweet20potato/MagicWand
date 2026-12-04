
from pathlib import Path
from datetime import datetime

import csv
import time
import serial
import numpy as np
import joblib


# ==========================================
# 1. 基本設定
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT_DIR / "models"

DATA_DIR = ROOT_DIR / "dataset_test_v2"

DATA_DIR.mkdir(exist_ok=True)

RESULT_PATH = DATA_DIR / "test_results.csv"

PORT = "COM5"
BAUDRATE = 115200

RECORD_SECONDS = 3
MIN_SAMPLES = 100

TARGET_PER_ANGLE = 5

GESTURES = [
    "lumos",
    "wingardium_leviosa",
    "avada_kedavra",
    "expelliarmus"
]

SPELL_NAMES = {
    "lumos": "路摸思",
    "wingardium_leviosa": "飄浮咒",
    "avada_kedavra": "索命咒",
    "expelliarmus": "繳械咒"
}

ANGLES = {
    "1": ("center", "正面 0°"),
    "2": ("left", "左偏 -45°"),
    "3": ("right", "右偏 +45°")
}

CSV_HEADER = [
    "time_ms",
    "ax", "ay", "az",
    "gx", "gy", "gz"
]

RESULT_HEADER = [
    "timestamp",
    "filename",
    "actual_gesture",
    "angle",
    "prediction_4class",
    "prediction_3class",
    "correct_4class",
    "correct_3class",
    "samples",
    "duration_ms"
]


# ==========================================
# 2. 載入兩個模型
# ==========================================

print("正在載入四分類模型...")

model4_data = joblib.load(
    MODEL_DIR / "gesture_classifier_v2.joblib"
)

model4 = model4_data["model"]

print("四分類模型載入成功！")

print("\n正在載入三分類模型...")

model3_data = joblib.load(
    MODEL_DIR / "game_classifier_v2.joblib"
)

model3 = model3_data["model"]

print("三分類模型載入成功！")

TARGET_LENGTH = model4_data["target_length"]

if TARGET_LENGTH != model3_data["target_length"]:
    raise ValueError("兩個模型的重取樣長度不同")

if (
    list(model4_data["sensor_columns"])
    != CSV_HEADER[1:]
    or list(model3_data["sensor_columns"])
    != CSV_HEADER[1:]
):
    raise ValueError("模型的感測器欄位順序不一致")


# ==========================================
# 3. 建立測試資料夾
# ==========================================

for gesture in GESTURES:

    folder = DATA_DIR / gesture

    folder.mkdir(exist_ok=True)

if not RESULT_PATH.exists():

    with open(
        RESULT_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow(RESULT_HEADER)


# ==========================================
# 4. 資料重取樣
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
# 5. 特徵處理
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

    return features.flatten().reshape(1, -1)


# ==========================================
# 6. 錄製感測器資料
# ==========================================

def record_data(ser):

    rows = []

    # 清除倒數期間累積的資料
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
# 7. 讀取歷史測試結果
# ==========================================

def load_results():

    with open(
        RESULT_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        return list(csv.DictReader(file))


# ==========================================
# 8. 計算已完成的測試數量
# ==========================================

def get_count(gesture, angle):

    results = load_results()

    return sum(
        row["actual_gesture"] == gesture
        and row["angle"] == angle
        for row in results
    )


# ==========================================
# 9. 儲存原始感測器資料
# ==========================================

def save_raw_data(data, gesture, angle):

    folder = DATA_DIR / gesture

    index = 1

    while True:

        filename = (
            f"{gesture}_{angle}_{index:03d}.csv"
        )

        path = folder / filename

        if not path.exists():
            break

        index += 1

    with open(
        path,
        "x",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow(CSV_HEADER)

        writer.writerows(data.tolist())

    return str(path.relative_to(DATA_DIR))


# ==========================================
# 10. 儲存辨識結果
# ==========================================

def save_result(
    filename,
    gesture,
    angle,
    prediction4,
    prediction3,
    correct4,
    correct3,
    samples,
    duration
):

    with open(
        RESULT_PATH,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([

            datetime.now().isoformat(
                timespec="seconds"
            ),

            filename,
            gesture,
            angle,
            prediction4,
            prediction3,
            correct4,
            correct3,
            samples,
            round(duration, 2)

        ])


# ==========================================
# 11. 顯示測試進度
# ==========================================

def show_progress():

    print("\n" + "=" * 60)
    print("V2 獨立測試進度")
    print("=" * 60)

    total = 0

    for gesture in GESTURES:

        center = get_count(
            gesture, "center"
        )

        left = get_count(
            gesture, "left"
        )

        right = get_count(
            gesture, "right"
        )

        count = center + left + right

        total += count

        print(
            f"{SPELL_NAMES[gesture]}："
            f"正面 {center}/5，"
            f"左偏 {left}/5，"
            f"右偏 {right}/5，"
            f"合計 {count}/15"
        )

    print("-" * 60)

    print(f"總測試進度：{total}/60")


# ==========================================
# 12. 顯示模型正確率
# ==========================================

def show_accuracy():

    results = load_results()

    if not results:
        return

    # 四分類：包含全部四種魔法
    total4 = len(results)

    correct4 = sum(
        row["correct_4class"] == "1"
        for row in results
    )

    # 公平比較：只使用三種遊戲魔法
    game_results = [
        row for row in results
        if row["actual_gesture"] != "lumos"
    ]

    game_total = len(game_results)

    game_correct4 = sum(
        row["correct_4class"] == "1"
        for row in game_results
    )

    game_correct3 = sum(
        row["correct_3class"] == "1"
        for row in game_results
    )

    print("\n" + "=" * 60)
    print("目前實際辨識準確率")
    print("=" * 60)

    print(
        f"四分類（全部魔法）："
        f"{correct4}/{total4}，"
        f"{correct4 / total4 * 100:.2f}%"
    )

    if game_total > 0:

        print("\n相同遊戲魔法樣本比較：")

        print(
            f"四分類模型："
            f"{game_correct4}/{game_total}，"
            f"{game_correct4 / game_total * 100:.2f}%"
        )

        print(
            f"三分類模型："
            f"{game_correct3}/{game_total}，"
            f"{game_correct3 / game_total * 100:.2f}%"
        )

    print("\n各魔法辨識率：")

    for gesture in GESTURES:

        rows = [
            row for row in results
            if row["actual_gesture"] == gesture
        ]

        if not rows:
            continue

        n = len(rows)

        c4 = sum(
            row["correct_4class"] == "1"
            for row in rows
        )

        print(f"\n{SPELL_NAMES[gesture]}")

        print(
            f"  四分類：{c4}/{n} "
            f"({c4 / n * 100:.2f}%)"
        )

        if gesture != "lumos":

            c3 = sum(
                row["correct_3class"] == "1"
                for row in rows
            )

            print(
                f"  三分類：{c3}/{n} "
                f"({c3 / n * 100:.2f}%)"
            )


# ==========================================
# 13. 執行單次測試
# ==========================================

def test_gesture(ser, gesture, angle):

    print("\n請準備施展：")
    print(SPELL_NAMES[gesture])

    for i in [3, 2, 1]:

        print(f"{i}...")

        time.sleep(1)

    print("\n開始錄製！請施展魔法！")

    data = record_data(ser)

    print("\n錄製結束！")

    print("收到資料筆數：", len(data))

    # 檢查資料品質
    if len(data) < MIN_SAMPLES:

        print("資料太少，本次不儲存。")
        return

    if np.any(np.diff(data[:, 0]) <= 0):

        print("時間戳記異常，本次不儲存。")
        return

    duration = data[-1, 0] - data[0, 0]

    if duration < 2000:

        print("資料時間不足，本次不儲存。")
        return

    print(f"資料時間：{duration:.0f} ms")

    # 移除時間戳記，提取六軸特徵
    features = extract_features(
        data[:, 1:7]
    )

    # 四分類模型
    prediction4 = model4.predict(
        features
    )[0]

    correct4 = int(
        prediction4 == gesture
    )

    # Lumos 不屬於三分類模型
    if gesture == "lumos":

        prediction3 = ""
        correct3 = ""

    else:

        prediction3 = model3.predict(
            features
        )[0]

        correct3 = int(
            prediction3 == gesture
        )

    # 儲存原始資料
    filename = save_raw_data(
        data,
        gesture,
        angle
    )

    # 儲存辨識結果
    save_result(
        filename,
        gesture,
        angle,
        prediction4,
        prediction3,
        correct4,
        correct3,
        len(data),
        duration
    )

    # 顯示辨識結果
    print("\n" + "=" * 60)
    print("雙模型辨識結果")
    print("=" * 60)

    print(
        "實際施展：",
        SPELL_NAMES[gesture]
    )

    print("\n四分類模型：")

    print(
        "辨識結果：",
        SPELL_NAMES.get(
            prediction4, prediction4
        )
    )

    print(
        "判斷：",
        "正確" if correct4 else "錯誤"
    )

    print("\n三分類模型：")

    if gesture == "lumos":

        print("不適用（Lumos 為開始指令）")

    else:

        print(
            "辨識結果：",
            SPELL_NAMES.get(
                prediction3, prediction3
            )
        )

        print(
            "判斷：",
            "正確" if correct3 else "錯誤"
        )

    print("\n原始資料已儲存：")

    print(filename)

    print("測試結果已儲存！")

    show_accuracy()


# ==========================================
# 14. 主程式
# ==========================================

def main():

    ser = None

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

        while True:

            show_progress()

            print("\n請選擇測試魔法：")

            for i, gesture in enumerate(
                GESTURES, start=1
            ):

                print(
                    f"{i}. "
                    f"{SPELL_NAMES[gesture]}"
                )

            print("s. 查看辨識準確率")
            print("q. 結束程式")

            choice = input(
                "\n請輸入選項："
            ).strip().lower()

            if choice == "q":
                break

            if choice == "s":

                show_accuracy()
                continue

            if choice not in [
                "1", "2", "3", "4"
            ]:
                continue

            gesture = GESTURES[
                int(choice) - 1
            ]

            while True:

                print("\n目前魔法：")

                print(SPELL_NAMES[gesture])

                print("\n請選擇握持角度：")

                for key, value in ANGLES.items():

                    angle, name = value

                    count = get_count(
                        gesture, angle
                    )

                    print(
                        f"{key}. {name} "
                        f"({count}/5)"
                    )

                print("q. 返回魔法選單")

                angle_choice = input(
                    "\n請輸入選項："
                ).strip().lower()

                if angle_choice == "q":
                    break

                if angle_choice not in ANGLES:
                    continue

                angle, angle_name = ANGLES[
                    angle_choice
                ]

                while True:

                    count = get_count(
                        gesture, angle
                    )

                    print("\n" + "=" * 50)

                    print(
                        "魔法：",
                        SPELL_NAMES[gesture]
                    )

                    print(
                        "握持角度：",
                        angle_name
                    )

                    print(
                        f"測試進度："
                        f"{count}/{TARGET_PER_ANGLE}"
                    )

                    if count >= TARGET_PER_ANGLE:

                        print("此角度測試已完成！")
                        break

                    command = input(
                        "\n按 Enter 開始測試，"
                        "輸入 q 返回："
                    ).strip().lower()

                    if command == "q":
                        break

                    if command != "":
                        continue

                    test_gesture(
                        ser,
                        gesture,
                        angle
                    )

    except KeyboardInterrupt:

        print("\n使用者中斷程式。")

    except serial.SerialException as e:

        print("\n串列連線發生錯誤：", e)

    finally:

        show_accuracy()

        if ser is not None and ser.is_open:

            ser.close()

        print("\nESP32 串列連線已關閉。")

        print("已完成的測試資料均保留。")


if __name__ == "__main__":

    main()
