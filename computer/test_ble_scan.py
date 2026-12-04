import asyncio
from bleak import BleakScanner


async def main():

    print("=" * 50)
    print("BLE 藍牙裝置掃描測試")
    print("=" * 50)

    print("\n正在掃描附近的 BLE 裝置...")
    print("掃描時間：10 秒\n")

    devices = await BleakScanner.discover(
        timeout=10.0
    )

    print(f"找到 {len(devices)} 個 BLE 裝置\n")

    for index, device in enumerate(
        devices, start=1
    ):

        print(f"裝置 {index}")
        print(f"名稱：{device.name}")
        print(f"位址：{device.address}")
        print("-" * 40)

    print("\n掃描結束！")


if __name__ == "__main__":

    asyncio.run(main())
