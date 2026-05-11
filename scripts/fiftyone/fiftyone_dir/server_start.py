import os
import re
import sys
import json
import time

root = os.path.split(os.path.realpath(__file__))[0]
# 旧 fo_config.json 已迁移至 config/fiftyone.json
config_abspath = os.path.join(root, "..", "..", "..", "..", "config", "fiftyone.json")
config_abspath = os.path.realpath(config_abspath)
# print(config_abspath)

if sys.argv[-1].endswith(".json"):
    config_abspath = sys.argv[-1]


def _find_mongod() -> str:
    """查找 mongod 可执行文件路径。

    优先级：系统 PATH → fiftyone-db 包 → Python Scripts → MongoDB 安装目录。
    """
    import shutil

    # 1) 系统 PATH（包括 conda env 的 Scripts）
    path = shutil.which("mongod")
    if path:
        return path

    # 2) fiftyone_db 包自带的 mongod
    try:
        import fiftyone_db as fo_db
        db_root = os.path.dirname(fo_db.__file__)
    except ImportError:
        db_root = None

    if db_root:
        candidates = [
            os.path.join(db_root, "bin", "mongod.exe"),
            os.path.join(db_root, "bin", "mongod"),
        ]
        for c in candidates:
            if os.path.exists(c):
                return c

    # 3) fiftyone 包自带的 db 子模块中的 mongod
    try:
        import fiftyone.db as fo_db_inner
        db_root = os.path.dirname(fo_db_inner.__file__)
        candidates = [
            os.path.join(db_root, "bin", "mongod.exe"),
            os.path.join(db_root, "bin", "mongod"),
        ]
        for c in candidates:
            if os.path.exists(c):
                return c
    except (ImportError, AttributeError):
        pass

    # 4) fiftyone 包同级目录下的 fiftyone_db
    try:
        import fiftyone as fo
        fo_root = os.path.dirname(fo.__file__)  # site-packages/fiftyone
        site_packages = os.path.dirname(fo_root)  # site-packages
        candidates = [
            os.path.join(site_packages, "fiftyone_db", "bin", "mongod.exe"),
            os.path.join(site_packages, "fiftyone_db", "bin", "mongod"),
        ]
        for c in candidates:
            if os.path.exists(c):
                return c
    except ImportError:
        pass

    # 5) Python 环境的 Scripts 目录（conda env 的 Scripts）
    scripts_dir = os.path.join(sys.prefix, "Scripts")
    candidates = [
        os.path.join(scripts_dir, "mongod.exe"),
        os.path.join(sys.prefix, "bin", "mongod.exe"),
        os.path.join(sys.prefix, "bin", "mongod"),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c

    # 6) 常见 Windows MongoDB 安装路径
    candidates = [
        r"C:\Program Files\MongoDB\Server\*\bin\mongod.exe",
        r"C:\mongodb\bin\mongod.exe",
    ]
    import glob as _glob
    for pattern in candidates:
        for c in _glob.glob(pattern):
            return c

    raise FileNotFoundError(
        "找不到 mongod 可执行文件。请确认以下任一方式已安装：\n"
        "  1) pip install fiftyone-db（推荐，随 FiftyOne 自动安装）\n"
        "  2) 安装 MongoDB Community Server 并加入 PATH\n"
        "  3) 将 mongod 所在目录加入系统 PATH 环境变量"
    )


def parse_json(config_abspath):
    """从 fiftyone.json 解析 MongoDB 启动参数。

    返回 (bind_ip, port, dbpath, logpath)。
    """
    with open(config_abspath, "r") as fp:
        config = json.load(fp)

    database_uri = config.get("database_uri", "mongodb://127.0.0.1:27017/?directConnection=true")
    database_dir = config.get("database_dir", "")

    m = re.search(
        r"/((\d|[1-9]\d|1\d{2}|2[0-4]\d|25[0-5])\."
        r"(\d|[1-9]\d|1\d{2}|2[0-4]\d|25[0-5])\."
        r"(\d|[1-9]\d|1\d{2}|2[0-4]\d|25[0-5])\."
        r"(\d|[1-9]\d|1\d{2}|2[0-4]\d|25[0-5])"
        r"\:([0-9]|[1-9]\d{1,3}|[1-5]\d{4}|6[0-4]\d{3}|65[0-4]\d{2}|655[0-2]\d|6553[0-5]))/",
        database_uri,
    )
    bind_ip, port = m.group(1).split(":")

    dbpath = os.path.realpath(database_dir)
    os.makedirs(dbpath, exist_ok=True)

    logpath = os.path.join(dbpath, "log", "mongo.log")
    os.makedirs(os.path.dirname(logpath), exist_ok=True)

    return bind_ip, port, dbpath, logpath


def start_mongodb(config_path: str, wait: bool = True, timeout: int = 15) -> str | None:
    """启动 MongoDB 守护进程，返回 mongod 进程 PID。

    如果 MongoDB 已经在运行则跳过启动。
    """
    import subprocess
    import socket

    bind_ip, port, dbpath, logpath = parse_json(config_path)

    # 检查端口是否已在使用（MongoDB 可能已在运行）
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(1)
    try:
        s.connect((bind_ip, int(port)))
        s.close()
        print(f"MongoDB 已在 {bind_ip}:{port} 运行，跳过启动。")
        return None
    except Exception:
        pass
    finally:
        s.close()

    mongod = _find_mongod()
    cmd = [
        mongod,
        "--dbpath", dbpath,
        "--logpath", logpath,
        "--port", port,
        "--bind_ip", bind_ip,
    ]

    print(f"启动 MongoDB: {' '.join(cmd)}")

    # Windows 上用 CREATE_NEW_PROCESS_GROUP 避免子进程随父进程退出
    creationflags = 0
    if sys.platform == "win32":
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creationflags,
    )

    if wait:
        # 等待 MongoDB 就绪
        deadline = time.time() + timeout
        while time.time() < deadline:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(1)
            try:
                s.connect((bind_ip, int(port)))
                s.close()
                print(f"MongoDB 已就绪 ({bind_ip}:{port})")
                return proc.pid
            except Exception:
                pass
            finally:
                s.close()
            time.sleep(0.5)

        print(f"警告: MongoDB 在 {timeout}s 内未就绪，继续启动 FiftyOne...")
        return proc.pid

    return proc.pid


def mongo_server(config_abspath):
    """以阻塞方式启动 MongoDB（供 multiprocessing.Process 使用）。"""
    bind_ip, port, dbpath, logpath = parse_json(config_abspath)
    mongod = _find_mongod()
    cmd = [
        mongod,
        "--dbpath", dbpath,
        "--logpath", logpath,
        "--port", port,
        "--bind_ip", bind_ip,
    ]
    os.system(" ".join(cmd))


def app_server(config_abspath):
    os.environ["FIFTYONE_CONFIG_PATH"] = config_abspath

    import fiftyone as fo

    session = fo.launch_app()
    while True:
        time.sleep(300)


def main():
    global config_abspath
    from multiprocessing import Process
    p = Process(target=mongo_server, args=(config_abspath,))
    p.daemon = True
    p.start()
    time.sleep(10)
    # p = Process(target=app_server, args=(config_abspath, ))
    # p.daemon = True
    # p.start()
    while True:
        time.sleep(300)


if __name__ == "__main__":
    main()
