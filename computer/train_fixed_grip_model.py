
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict
)

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ==========================================
# 1. 基本設定
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "dataset_fixed_grip"

MODEL_DIR = ROOT_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "gesture_classifier_v2.joblib"

GESTURES = [
    "lumos",
    "wingardium_leviosa",
    "avada_kedavra",
    "expelliarmus"
]

SENSOR_COLUMNS = [
    "ax", "ay", "az",
    "gx", "gy", "gz"
]

TARGET_LENGTH = 100


# ==========================================
# 2. 將資料重取樣至固定長度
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
# 3. 特徵處理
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
# 4. 讀取四種魔法資料
# ==========================================

X = []
y = []

print("=" * 60)
print("開始讀取 V2 固定握持方向資料")
print("=" * 60)

for gesture in GESTURES:

    folder = DATA_DIR / gesture

    files = sorted(folder.glob("*.csv"))

    print(f"{gesture}: {len(files)} 筆")

    if len(files) != 30:
        raise ValueError(
            f"{gesture} 資料數量不是 30 筆"
        )

    for file in files:

        df = pd.read_csv(file)

        data = df[SENSOR_COLUMNS].to_numpy(
            dtype=float
        )

        features = extract_features(data)

        X.append(features)
        y.append(gesture)

X = np.array(X)
y = np.array(y)

print("\n資料讀取完成！")

print("總資料筆數：", len(X))

print("每筆特徵數量：", X.shape[1])


# ==========================================
# 5. 建立 SVM 模型
# ==========================================

model = Pipeline([

    (
        "scaler",
        StandardScaler()
    ),

    (
        "svm",
        SVC(
            kernel="rbf",
            C=10,
            gamma="scale",
            class_weight="balanced"
        )
    )

])


# ==========================================
# 6. 五折交叉驗證
# ==========================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("\n開始進行五折交叉驗證...")

y_pred = cross_val_predict(
    model,
    X,
    y,
    cv=cv
)

accuracy = accuracy_score(
    y,
    y_pred
)

print("\n" + "=" * 60)
print("V2 模型交叉驗證結果")
print("=" * 60)

print(
    f"整體準確率：{accuracy * 100:.2f}%"
)

print("\n各種魔法辨識結果：")

print(
    classification_report(
        y,
        y_pred,
        labels=GESTURES,
        zero_division=0
    )
)


# ==========================================
# 7. 混淆矩陣
# ==========================================

cm = confusion_matrix(
    y,
    y_pred,
    labels=GESTURES
)

print("混淆矩陣：")
print(cm)


# ==========================================
# 8. 比較 V1 與 V2
# ==========================================

v1_accuracy = 0.625

difference = (
    accuracy - v1_accuracy
) * 100

print("\n" + "=" * 60)
print("V1 與 V2 模型比較")
print("=" * 60)

print("V1 準確率：62.50%")

print(
    f"V2 準確率：{accuracy * 100:.2f}%"
)

print(
    f"準確率變化：{difference:+.2f} 個百分點"
)


# ==========================================
# 9. 使用全部資料訓練最終模型
# ==========================================

print("\n開始訓練最終 V2 模型...")

model.fit(X, y)

joblib.dump({

    "model": model,

    "gestures": GESTURES,

    "target_length": TARGET_LENGTH,

    "sensor_columns": SENSOR_COLUMNS

}, MODEL_PATH)

print("\nV2 模型儲存成功！")

print("模型位置：", MODEL_PATH)


# ==========================================
# 10. 繪製混淆矩陣
# ==========================================

fig, ax = plt.subplots(
    figsize=(9, 7)
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=GESTURES
)

display.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=30
)

plt.title(
    f"V2 Fixed Grip - Accuracy: "
    f"{accuracy * 100:.2f}%"
)

plt.tight_layout()

plt.savefig(
    MODEL_DIR / "confusion_matrix_v2.png",
    dpi=200
)

plt.show()
