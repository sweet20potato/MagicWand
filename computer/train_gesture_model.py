
import csv
from pathlib import Path

import numpy as np
import joblib

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =====================================
# 1. 基本設定
# =====================================

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "dataset"
MODEL_DIR = ROOT_DIR / "models"

GESTURES = [
    "lumos",
    "wingardium_leviosa",
    "avada_kedavra",
    "expelliarmus"
]

TARGET_LENGTH = 100

SENSOR_COLUMNS = [
    "ax", "ay", "az",
    "gx", "gy", "gz"
]

# =====================================
# 2. 讀取單筆 CSV
# =====================================

def load_csv(file_path):
    data = []

    with open(file_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            values = [float(row[col]) for col in SENSOR_COLUMNS]
            data.append(values)

    return np.array(data, dtype=np.float64)


# =====================================
# 3. 將資料統一成 100 個時間點
# =====================================

def resample_data(data, target_length=TARGET_LENGTH):
    old_positions = np.linspace(0, 1, len(data))
    new_positions = np.linspace(0, 1, target_length)

    resampled = []

    for axis in range(data.shape[1]):
        values = np.interp(
            new_positions,
            old_positions,
            data[:, axis]
        )
        resampled.append(values)

    resampled = np.array(resampled).T

    # 加入加速度大小與角速度大小
    accel_magnitude = np.linalg.norm(
        resampled[:, 0:3], axis=1
    )

    gyro_magnitude = np.linalg.norm(
        resampled[:, 3:6], axis=1
    )

    features = np.column_stack([
        resampled,
        accel_magnitude,
        gyro_magnitude
    ])

    return features.flatten()


# =====================================
# 4. 建立訓練資料
# =====================================

X = []
y = []

print("=" * 55)
print("開始讀取四種魔法資料")
print("=" * 55)

for gesture in GESTURES:
    folder = DATA_DIR / gesture
    files = sorted(folder.glob("*.csv"))

    print(f"{gesture}: {len(files)} 筆")

    for file_path in files:
        data = load_csv(file_path)

        if len(data) < 100:
            print("資料太少，跳過：", file_path.name)
            continue

        features = resample_data(data)

        X.append(features)
        y.append(gesture)

X = np.array(X)
y = np.array(y)

print("\n資料讀取完成！")
print("總資料筆數：", len(X))
print("每筆特徵數量：", X.shape[1])

# =====================================
# 5. 建立分類模型
# =====================================

model = make_pipeline(
    StandardScaler(),
    SVC(
        kernel="rbf",
        C=10,
        gamma="scale",
        class_weight="balanced"
    )
)

# =====================================
# 6. 五折交叉驗證
# =====================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("\n開始進行五折交叉驗證...")

predictions = cross_val_predict(
    model,
    X,
    y,
    cv=cv
)

accuracy = accuracy_score(y, predictions)

print("\n" + "=" * 55)
print("模型交叉驗證結果")
print("=" * 55)

print(f"整體準確率：{accuracy * 100:.2f}%")

print("\n各種魔法辨識結果：")
print(classification_report(
    y,
    predictions,
    labels=GESTURES,
    zero_division=0
))

print("混淆矩陣：")
print("列 = 真正的魔法，欄 = 模型預測的魔法")
print(GESTURES)

print(confusion_matrix(
    y,
    predictions,
    labels=GESTURES
))

# =====================================
# 7. 使用全部資料訓練正式模型
# =====================================

print("\n開始使用全部資料訓練正式模型...")

model.fit(X, y)

MODEL_DIR.mkdir(parents=True, exist_ok=True)

model_path = MODEL_DIR / "gesture_classifier.joblib"

joblib.dump({
    "model": model,
    "gestures": GESTURES,
    "target_length": TARGET_LENGTH,
    "sensor_columns": SENSOR_COLUMNS
}, model_path)

print("\n" + "=" * 55)
print("🎉 四種魔法模型訓練完成！")
print("模型儲存位置：", model_path)
print("=" * 55)
