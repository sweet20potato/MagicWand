
import asyncio
import time

from pathlib import Path

import numpy as np
import joblib

from ble_receiver import BLEReceiver
from gesture_detector import GestureDetector


# ==========================================
# 1. 基本設定
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_ROOT / "models"

FULL_MODEL_PATH = (
    MODEL_DIR / "gesture_classifier_v2.joblib"
)

GAME_MODEL_PATH = (
    MODEL_DIR / "game_classifier_v2.joblib"
)

SENSOR_COLUMNS = [
    "ax", "ay", "az",
    "gx", "gy", "gz"
]

TARGET_LENGTH = 100

SPELL_NAMES = {
    "lumos": "Lumos（路摸思）",
    "wingardium_leviosa": "Wingardium Leviosa（飄浮咒）",
    "avada_kedavra": "Avada Kedavra（索命咒）",
    "expelliarmus": "Expelliarmus（繳械咒）"
}


# ==========================================
# 2. 魔法辨識器
# ==========================================

class GestureRecognizer:

    def __init__(self):

        print("正在載入 V2 魔法辨識模型...")

        self.full_model = self.load_model(
            FULL_MODEL_PATH
        )

        self.game_model = self.load_model(
            GAME_MODEL_PATH
        )

        print("兩個 V2 模型載入成功！")


    # ======================================
    # 3. 載入模型
    # ======================================

    def load_model(self, model_path):

        if not model_path.exists():

            raise FileNotFoundError(
                f"找不到模型：{model_path}"
            )

        model_data = joblib.load(model_path)

        model = model_data["model"]

        gestures = model_data["gestures"]

        target_length = model_data["target_length"]

        sensor_columns = list(
            model_data["sensor_columns"]
        )

        if target_length != TARGET_LENGTH:

            raise ValueError(
                "模型重取樣長度不符合預期"
            )

        if sensor_columns != SENSOR_COLUMNS:

            raise ValueError(
                "模型感測器欄位不符合預期"
            )

        expected_features = target_length * 8

        actual_features = getattr(
            model,
            "n_features_in_",
            expected_features
        )

        if actual_features != expected_features:

            raise ValueError(
                "模型特徵數量不符合預期"
            )

        print("-" * 50)

        print("模型：", model_path.name)

        print("支援魔法：", gestures)

        print("重取樣長度：", target_length)

        print("特徵數量：", expected_features)

        return model


    # ======================================
    # 4. 將感測器資料轉換為 NumPy
    # ======================================

    def samples_to_array(self, samples):

        data = np.array(
            [
                [
                    sample[column]
                    for column in SENSOR_COLUMNS
                ]
                for sample in samples
            ],
            dtype=np.float64
        )

        if data.ndim != 2 or data.shape[1] != 6:

            raise ValueError(
                "感測器資料格式錯誤"
            )

        if len(data) < 2:

            raise ValueError(
                "感測器資料筆數不足"
            )

        if not np.isfinite(data).all():

            raise ValueError(
                "感測器資料包含無效數值"
            )

        return data


    # ======================================
    # 5. 重取樣
    # ======================================

    def resample(self, data):

        old_positions = np.linspace(
            0,
            1,
            len(data)
        )

        new_positions = np.linspace(
            0,
            1,
            TARGET_LENGTH
        )

        resampled = np.column_stack(
            [
                np.interp(
                    new_positions,
                    old_positions,
                    data[:, i]
                )
                for i in range(6)
            ]
        )

        return resampled


    # ======================================
    # 6. 建立 800 個特徵
    # ======================================

    def extract_features(self, samples):

        data = self.samples_to_array(
            samples
        )

        data = self.resample(data)

        # 加速度合成值
        acc_magnitude = np.linalg.norm(
            data[:, 0:3],
            axis=1
        )

        # 角速度合成值
        gyro_magnitude = np.linalg.norm(
            data[:, 3:6],
            axis=1
        )

        # 100 x 8
        features = np.column_stack(
            [
                data,
                acc_magnitude,
                gyro_magnitude
            ]
        )

        # 1 x 800
        features = features.flatten().reshape(
            1, -1
        )

        if features.shape != (1, 800):

            raise ValueError(
                "特徵維度不符合預期"
            )

        return features


    # ======================================
    # 7. 四分類模型辨識
    # ======================================

    def predict_full(self, samples):

        features = self.extract_features(
            samples
        )

        prediction = self.full_model.predict(
            features
        )[0]

        return str(prediction)


    # ======================================
    # 8. 三分類模型辨識
    # ======================================

    def predict_game(self, samples):

        features = self.extract_features(
            samples
        )

        prediction = self.game_model.predict(
            features
        )[0]

        return str(prediction)


    # ======================================
    # 9. 同時比較兩個模型
    # ======================================

    def predict_both(self, samples):

        features = self.extract_features(
            samples
        )

        full_prediction = self.full_model.predict(
            features
        )[0]

        game_prediction = self.game_model.predict(
            features
        )[0]

        return (
            str(full_prediction),
            str(game_prediction)
        )


# ==========================================
# 10. 自動魔法辨識測試
# ==========================================

async def test_recognizer():

    print("=" * 55)
    print("MagicWand V2 自動魔法辨識測試")
    print("=" * 55)

    recognizer = GestureRecognizer()

    recognition_count = 0
    error_count = 0

    def handle_gesture(samples):

        nonlocal recognition_count
        nonlocal error_count

        try:

            start_time = time.perf_counter()

            full_prediction, game_prediction = (
                recognizer.predict_both(samples)
            )

            elapsed_ms = (
                time.perf_counter() - start_time
            ) * 1000

            recognition_count += 1

            print("\n" + "*" * 50)

            print(
                f"第 {recognition_count} 次魔法辨識"
            )

            print("資料筆數：", len(samples))

            print("特徵數量：800")

            print(
                "四分類模型：",
                SPELL_NAMES.get(
                    full_prediction,
                    full_prediction
                )
            )

            print(
                "三分類模型：",
                SPELL_NAMES.get(
                    game_prediction,
                    game_prediction
                )
            )

            print(
                f"特徵處理及模型辨識時間："
                f"{elapsed_ms:.2f} ms"
            )

            print("*" * 50 + "\n")

        except Exception as error:

            error_count += 1

            print("魔法辨識失敗：", error)


    detector = GestureDetector(
        on_gesture=handle_gesture
    )

    receiver = BLEReceiver(
        on_data=detector.process_sample
    )

    try:

        connected = await receiver.connect()

        if not connected:

            return

        print("\n自動魔法辨識系統已啟動！")

        print("請直接揮動魔法棒")

        print("每次施法後請等待恢復準備狀態")

        print("按 Ctrl+C 結束測試")

        while receiver.is_connected:

            await asyncio.sleep(0.1)

    finally:

        await receiver.disconnect()

        print("\n" + "=" * 55)

        print("V2 自動魔法辨識測試結果")

        print("=" * 55)

        print(
            "有效感測器資料：",
            receiver.packet_count
        )

        print(
            "成功擷取施法次數：",
            detector.gesture_count
        )

        print(
            "捨棄施法次數：",
            detector.rejected_count
        )

        print(
            "成功執行辨識次數：",
            recognition_count
        )

        print(
            "辨識程式錯誤次數：",
            error_count
        )

        print(
            "錯誤封包數：",
            receiver.invalid_packets
        )

        print(
            "異常間隔次數：",
            receiver.gap_count
        )

        print("=" * 55)


if __name__ == "__main__":

    try:

        asyncio.run(test_recognizer())

    except KeyboardInterrupt:

        print("\n結束自動魔法辨識測試")
