
import asyncio
import threading
import queue
import time

from ble_receiver import BLEReceiver
from gesture_detector import GestureDetector
from gesture_recognizer import GestureRecognizer


# ==========================================
# 1. 遊戲狀態
# ==========================================

WAITING = "WAITING"
PLAYING = "PLAYING"
GAME_OVER = "GAME_OVER"

VALID_STATES = {
    WAITING,
    PLAYING,
    GAME_OVER
}

GAME_SPELLS = {
    "wingardium_leviosa",
    "avada_kedavra",
    "expelliarmus"
}


# ==========================================
# 2. 魔法棒控制器
# ==========================================

class WandController:

    def __init__(self):

        # 初始遊戲狀態
        self.game_state = WAITING

        # 魔法事件佇列
        self.spell_queue = queue.Queue()

        # 執行緒同步工具
        self.state_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.connected_event = threading.Event()

        # 遊戲狀態版本
        self.state_version = 0

        # 背景執行緒
        self.worker_thread = None

        # 系統模組
        self.receiver = None
        self.detector = None
        self.recognizer = None

        # 錄製時的遊戲狀態版本
        self.record_version = None
        self.detector_version = None

        self.last_error = None

        # 統計資料
        self.recognition_count = 0
        self.accepted_count = 0
        self.ignored_count = 0


    # ======================================
    # 3. 取得遊戲狀態
    # ======================================

    def get_game_state(self):

        with self.state_lock:

            return self.game_state


    # ======================================
    # 4. 清除尚未處理的魔法事件
    # ======================================

    def _clear_spell_queue(self):

        while True:

            try:

                self.spell_queue.get_nowait()

            except queue.Empty:

                break


    # ======================================
    # 5. 設定遊戲狀態
    # ======================================

    def set_game_state(self, new_state):

        if new_state not in VALID_STATES:

            raise ValueError(
                f"無效的遊戲狀態：{new_state}"
            )

        with self.state_lock:

            old_state = self.game_state

            if old_state == new_state:

                return

            self.game_state = new_state

            self.state_version += 1

            self._clear_spell_queue()

        print(
            f"\n[遊戲狀態] "
            f"{old_state} -> {new_state}"
        )


    # ======================================
    # 6. 接收感測器資料
    # ======================================

    def _handle_sensor_data(self, sample):

        with self.state_lock:

            state = self.game_state
            version = self.state_version

        # 遊戲狀態改變時，
        # 清除上一個狀態的錄製資料
        if self.detector_version != version:

            self.detector.reset()

            self.detector_version = version
            self.record_version = None

        # 遊戲結束時不進行施法偵測
        if state == GAME_OVER:

            return

        previous_state = self.detector.state

        self.detector.process_sample(sample)

        # 記住施法開始時的遊戲狀態版本
        if (
            previous_state == "IDLE"
            and self.detector.state == "RECORDING"
        ):

            self.record_version = version


    # ======================================
    # 7. 處理完整施法資料
    # ======================================

    def _handle_gesture(self, samples):

        if self.stop_event.is_set():

            return

        with self.state_lock:

            state = self.game_state
            version = self.state_version

        # 避免使用上一個遊戲狀態的資料
        if self.record_version != version:

            self.ignored_count += 1

            return

        if state == GAME_OVER:

            return

        try:

            start_time = time.perf_counter()

            # 等待遊戲開始：四分類模型
            if state == WAITING:

                prediction = (
                    self.recognizer.predict_full(samples)
                )

                model_name = "四分類模型"

                accepted = prediction == "lumos"

            # 遊戲進行中：三分類模型
            elif state == PLAYING:

                prediction = (
                    self.recognizer.predict_game(samples)
                )

                model_name = "三分類模型"

                accepted = prediction in GAME_SPELLS

            else:

                return

            elapsed_ms = (
                time.perf_counter() - start_time
            ) * 1000

            self.recognition_count += 1

            print("\n" + "*" * 50)
            print("目前遊戲狀態：", state)
            print("使用模型：", model_name)
            print("辨識結果：", prediction)

            print(
                f"辨識耗時：{elapsed_ms:.2f} ms"
            )

            # 再次確認遊戲狀態沒有改變
            with self.state_lock:

                if (
                    version != self.state_version
                    or self.stop_event.is_set()
                ):

                    self.ignored_count += 1

                    return

                if accepted:

                    # 將魔法名稱傳給遊戲
                    self.spell_queue.put(prediction)

                    self.accepted_count += 1

                    print(
                        "[接受魔法]",
                        prediction
                    )

                else:

                    self.ignored_count += 1

                    print(
                        "[忽略魔法]",
                        prediction
                    )

            print("*" * 50)

        except Exception as error:

            self.last_error = str(error)

            print("魔法辨識錯誤：", error)


    # ======================================
    # 8. BLE 背景執行流程
    # ======================================

    async def _run_async(self):

        try:

            self.recognizer = GestureRecognizer()

            self.detector = GestureDetector(
                on_gesture=self._handle_gesture
            )

            self.receiver = BLEReceiver(
                on_data=self._handle_sensor_data
            )

            connected = await self.receiver.connect()

            if not connected:

                self.last_error = "無法連接魔法棒"

                return

            self.connected_event.set()

            print("\n[WandController] 系統已啟動")

            while not self.stop_event.is_set():

                if not self.receiver.is_connected:

                    self.last_error = "BLE 連線中斷"

                    print(self.last_error)

                    break

                await asyncio.sleep(0.05)

        finally:

            self.connected_event.clear()

            if self.receiver is not None:

                await self.receiver.disconnect()


    # ======================================
    # 9. 背景執行緒入口
    # ======================================

    def _thread_main(self):

        try:

            asyncio.run(self._run_async())

        except Exception as error:

            self.last_error = str(error)

            print(
                "[WandController] 系統錯誤：",
                error
            )

        finally:

            self.connected_event.clear()


    # ======================================
    # 10. 啟動魔法棒系統
    # ======================================

    def start(self):

        if (
            self.worker_thread is not None
            and self.worker_thread.is_alive()
        ):

            return

        self.stop_event.clear()
        self.connected_event.clear()

        self.last_error = None
        self.record_version = None
        self.detector_version = None

        with self.state_lock:

            self._clear_spell_queue()

        self.worker_thread = threading.Thread(
            target=self._thread_main,
            daemon=True
        )

        self.worker_thread.start()


    # ======================================
    # 11. 檢查連線狀態
    # ======================================

    @property
    def is_connected(self):

        return self.connected_event.is_set()


    # ======================================
    # 12. 取得魔法事件
    # ======================================

    def get_spell(self):

        with self.state_lock:

            try:

                return self.spell_queue.get_nowait()

            except queue.Empty:

                return None


    # ======================================
    # 13. 關閉魔法棒系統
    # ======================================

    def stop(self):

        self.stop_event.set()

        if self.worker_thread is not None:

            self.worker_thread.join(timeout=20)

            if self.worker_thread.is_alive():

                print("背景執行緒尚未結束")

                return False

        self.connected_event.clear()

        with self.state_lock:

            self._clear_spell_queue()

        print("[WandController] 系統已關閉")

        return True


# ==========================================
# 14. 模擬遊戲整合測試
# ==========================================

def test_controller():

    print("=" * 55)
    print("MagicWand 遊戲控制器測試")
    print("=" * 55)

    wand = WandController()

    wand.start()

    try:

        print("等待魔法棒連線...")

        while not wand.is_connected:

            if not wand.worker_thread.is_alive():

                print("啟動失敗：", wand.last_error)

                return

            time.sleep(0.1)

        print("\n目前狀態：WAITING")
        print("請施展 Lumos 開始遊戲")
        print("按 Ctrl+C 結束測試")

        game_spell_count = 0

        while wand.is_connected:

            spell = wand.get_spell()

            if spell is not None:

                print("\n[遊戲收到魔法]", spell)

                state = wand.get_game_state()

                # --------------------------
                # 等待遊戲開始
                # --------------------------

                if state == WAITING:

                    if spell == "lumos":

                        print("\n遊戲開始！")

                        wand.set_game_state(PLAYING)

                        game_spell_count = 0

                # --------------------------
                # 遊戲進行中
                # --------------------------

                elif state == PLAYING:

                    game_spell_count += 1

                    if spell == "wingardium_leviosa":

                        print("執行飄浮咒效果！")

                    elif spell == "avada_kedavra":

                        print("執行索命咒效果！")

                    elif spell == "expelliarmus":

                        print("執行繳械咒效果！")

                    print(
                        "遊戲施法次數：",
                        game_spell_count
                    )

                    # 測試用：
                    # 收到三次遊戲魔法後結束
                    if game_spell_count >= 3:

                        wand.set_game_state(GAME_OVER)

                        print("\n遊戲結束！")

                        print("5 秒後重新開始...")

                        time.sleep(5)

                        wand.set_game_state(WAITING)

                        print("請再次施展 Lumos")

            time.sleep(0.02)

    except KeyboardInterrupt:

        print("\n結束遊戲控制器測試")

    finally:

        wand.stop()

        print("\n" + "=" * 55)
        print("WandController 測試結果")
        print("=" * 55)

        print(
            "模型辨識次數：",
            wand.recognition_count
        )

        print(
            "接受魔法次數：",
            wand.accepted_count
        )

        print(
            "忽略魔法次數：",
            wand.ignored_count
        )

        print("最後遊戲狀態：", wand.get_game_state())

        print("最後錯誤：", wand.last_error)

        print("=" * 55)


if __name__ == "__main__":

    test_controller()
