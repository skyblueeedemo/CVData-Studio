import os


def fiftyone_start():
    """启动 MongoDB（8003）和 FiftyOne 服务（不自动打开浏览器）。

    1. 从 config/fiftyone.json 读取配置
    2. 启动专用 MongoDB 实例（端口 8003）
    3. 设置 FIFTYONE_CONFIG_PATH 并启动 FiftyOne App
    """
    from config import get_fiftyone_config_path

    config_path = get_fiftyone_config_path()
    os.environ["FIFTYONE_CONFIG_PATH"] = config_path

    # 启动 MongoDB（如果已在运行则跳过）
    from scripts.fiftyone.fiftyone_dir.server_start import start_mongodb
    start_mongodb(config_path, wait=True, timeout=15)

    import fiftyone as fo
    print("FiftyOne Server Running...")
    session = fo.launch_app(remote=True)  # remote=True 防止自动打开浏览器
    print(f"FiftyOne Server Ready: {session.url}")
    # session.wait()

# fiftyone_start()
