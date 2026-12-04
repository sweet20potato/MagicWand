
from pathlib import Path
import pandas as pd
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "dataset_fixed_grip"

GESTURES = [
    "lumos",
    "wingardium_leviosa",
    "avada_kedavra",
    "expelliarmus"
]

ANGLES = ["center", "left", "right"]

COLUMNS = [
    "time_ms",
    "ax", "ay", "az",
    "gx", "gy", "gz"
]

total_files = 0
valid_files = 0
problems = []

print("=" * 60)
print("V2 固定握持方向資料品質檢查")
print("=" * 60)

for gesture in GESTURES:

    folder = DATA_DIR / gesture
    files = sorted(folder.glob("*.csv"))

    total_files += len(files)

    print("\n" + "=" * 60)
    print("魔法：", gesture)
    print("檔案數量：", len(files))

    for angle in ANGLES:
        count = len(list(
            folder.glob(f"{gesture}_{angle}_*.csv")
        ))

        print(f"{angle}: {count}/10 筆")

        if count != 10:
            problems.append(
                f"{gesture}: {angle} 數量不等於 10"
            )

    for file in files:

        try:
            df = pd.read_csv(file)

            if list(df.columns) != COLUMNS:
                raise ValueError("欄位格式錯誤")

            if len(df) < 100:
                raise ValueError("資料筆數不足")

            values = df.to_numpy(dtype=float)

            if not np.isfinite(values).all():
                raise ValueError("包含無效數值")

            timestamps = values[:, 0]
            intervals = np.diff(timestamps)

            if np.any(intervals <= 0):
                raise ValueError("時間戳記異常")

            duration = timestamps[-1] - timestamps[0]

            if duration < 2000:
                raise ValueError("錄製時間不足")

            mean_interval = np.mean(intervals)
            frequency = 1000 / mean_interval

            acc_max = np.abs(
                values[:, 1:4]
            ).max()

            gyro_max = np.abs(
                values[:, 4:7]
            ).max()

            print(
                f"{file.name}: "
                f"{len(df)} 筆，"
                f"{duration:.0f} ms，"
                f"{mean_interval:.2f} ms，"
                f"{frequency:.1f} Hz，"
                f"Acc最大值={acc_max:.3f}，"
                f"Gyro最大值={gyro_max:.3f}"
            )

            valid_files += 1

        except Exception as e:

            problems.append(
                f"{file.name}: {e}"
            )

            print(f"[異常] {file.name}: {e}")

print("\n" + "=" * 60)
print("最終檢查結果")
print("=" * 60)

print("預期檔案數量：120")
print("實際檔案數量：", total_files)
print("有效檔案數量：", valid_files)
print("無效檔案數量：", total_files - valid_files)
print("檢查問題數量：", len(problems))

if problems:

    print("\n異常項目：")

    for problem in problems:
        print("-", problem)

elif total_files == 120 and valid_files == 120:

    print("\n全部資料檢查通過！")
    print("可以開始 V2 模型訓練。")

else:
    print("\n資料數量不符合預期。")
