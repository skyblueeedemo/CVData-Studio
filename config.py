"""
CV Data Studio 配置加载模块
从 config/config.json 读取主配置，从 config/fiftyone.json 读取 FiftyOne 配置，
合并后提供统一属性访问入口。

用法:
    from config import get_config
    cfg = get_config()
    print(cfg.server.host)
    print(cfg.fiftyone.app_port)    # 来自 config/fiftyone.json
"""

import json
import os
from pathlib import Path

# 项目根目录（config.py 所在目录）
_PROJECT_ROOT = Path(__file__).resolve().parent

# 配置文件路径
_CONFIG_DIR = _PROJECT_ROOT / "config"
_CONFIG_FILE = _CONFIG_DIR / "config.json"
_FIFTYONE_CONFIG_FILE = _CONFIG_DIR / "fiftyone.json"


class _ConfigNode:
    """将 dict 转为属性访问的对象，支持嵌套。"""
    def __init__(self, data: dict):
        self._data = data
        for key, value in data.items():
            if isinstance(value, dict):
                setattr(self, key, _ConfigNode(value))
            else:
                setattr(self, key, value)

    def __repr__(self) -> str:
        return f"ConfigNode({self._data})"

    def as_dict(self) -> dict:
        return self._data


def _load_json(path: Path) -> dict:
    """加载 JSON 文件，不存在时抛出明确错误。"""
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_config(config_path: str | Path | None = None) -> _ConfigNode:
    """加载主配置和 FiftyOne 配置，合并后返回可属性访问的配置对象。

    config.json 为主配置，fiftyone.json 为 FiftyOne 专用配置（唯一数据源）。
    """
    if config_path is None:
        config_path = _CONFIG_FILE
    else:
        config_path = Path(config_path)

    data = _load_json(config_path)

    # 合并 FiftyOne 配置：fiftyone.json 是 FiftyOne 配置的唯一数据源
    fo_data = _load_json(_FIFTYONE_CONFIG_FILE)
    data["fiftyone"] = {
        "app_host": fo_data.get("default_app_address", "127.0.0.1"),
        "app_port": fo_data.get("default_app_port", 8003),
        "database_dir": fo_data.get("database_dir", ""),
    }

    return _ConfigNode(data)


def get_fiftyone_config_path() -> str:
    """获取 FiftyOne 配置文件（config/fiftyone.json）的绝对路径。

    在返回前自动将相对路径的 database_dir 转为绝对路径写入配置，
    确保 FiftyOne 能正确找到数据目录。

    database_uri 由用户在 fiftyone.json 中直接编辑，本函数不做干预。
    """
    fo_config = _load_json(_FIFTYONE_CONFIG_FILE)
    modified = False

    # 将相对路径的 database_dir 转为绝对路径
    db_dir = fo_config.get("database_dir", "")
    if db_dir and not os.path.isabs(db_dir):
        abs_db_dir = str((_PROJECT_ROOT / db_dir).resolve())
        fo_config["database_dir"] = abs_db_dir
        modified = True

    if modified:
        with open(_FIFTYONE_CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(fo_config, f, ensure_ascii=False, indent=4)

    return str(_FIFTYONE_CONFIG_FILE.resolve())


# 模块级单例，首次 import 即加载
_config: _ConfigNode | None = None


def get_config() -> _ConfigNode:
    """获取配置单例。"""
    global _config
    if _config is None:
        _config = load_config()
    return _config


def validate_config(cfg: _ConfigNode | None = None) -> list[str]:
    """校验配置中的关键路径是否存在，返回警告信息列表。

    在应用启动时调用，给出友好提示但不阻断启动。
    """
    if cfg is None:
        cfg = get_config()

    warnings: list[str] = []
    root = _PROJECT_ROOT

    checks: list[tuple[str, str, str]] = [
        ("数据根目录", cfg.paths.default_label, "paths.default_label"),
        ("模型存放目录", cfg.model.root_dir, "model.root_dir"),
        ("README 文件", cfg.paths.readme, "paths.readme"),
        ("UI 样式文件", cfg.ui.css, "ui.css"),
        ("日志文件目录", "log", "paths.log"),
    ]

    for label, rel_path, key in checks:
        abs_path = root / rel_path if not os.path.isabs(rel_path) else Path(rel_path)
        if not abs_path.exists():
            warnings.append(f"[配置警告] {label}不存在: {abs_path} (配置项: {key})")

    return warnings


# 便捷常量
def project_root() -> Path:
    """项目根目录绝对路径。"""
    return _PROJECT_ROOT
