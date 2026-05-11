"""CVData-Studio 统一日志模块

提供三个层级的日志功能：
1. flow_api 装饰器 — 用于标注业务方法，自动计时并记录到文件和控制台
2. get_app_logger() — 应用级日志，输出到 log/cvds_log.log（UI 日志查看器读取）
3. get_logger() — 模型级日志（保持向后兼容）
"""

import logging
import logging.handlers
import time
import os
import sys


# 日志目录
LOG_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)))
APP_LOG_FILE = os.path.join(LOG_DIR, "cvds_log.log")

# 应用级日志格式
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# 应用级 logger（单例）
_app_logger: logging.Logger | None = None


def _get_app_logger() -> logging.Logger:
    """获取或创建应用级 logger，同时输出到文件和控制台"""
    global _app_logger
    if _app_logger is not None:
        return _app_logger

    logger = logging.getLogger("CVDataStudio")
    logger.setLevel(logging.DEBUG)

    # 文件处理器 — INFO 级别，写入 cvds_log.log（供 UI 日志查看器读取）
    file_handler = logging.FileHandler(APP_LOG_FILE, mode="a", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT, DATE_FORMAT))
    logger.addHandler(file_handler)

    # 控制台处理器 — DEBUG 级别
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.DEBUG)
    console_handler.setFormatter(logging.Formatter(LOG_FORMAT, DATE_FORMAT))
    logger.addHandler(console_handler)

    _app_logger = logger
    return logger


def flow_api(func):
    """装饰器：包装业务方法，自动记录执行时间和异常

    用于 CVDataStudio 类的业务方法，替代 print() 的原始方式。
    执行时间同时输出到控制台和日志文件。
    """
    def wrapper(self, *args, **kwargs):
        logger = _get_app_logger()
        tick = time.time()
        try:
            result = func(self, *args, **kwargs)
        except Exception as e:
            tock = time.time()
            logger.error(
                "CV Data Studio Running: %s Failed after %.2fs — %s: %s",
                func.__name__, (tock - tick), type(e).__name__, e
            )
            raise
        else:
            tock = time.time()
            logger.info(
                "CV Data Studio Running: %s Finished Time %.2fs",
                func.__name__, (tock - tick)
            )
            return result
    return wrapper


# ===== 以下保持向后兼容 =====


def timeit(self: logging.Logger, period_name: str, tick: float | None) -> float | None:
    """记录时间段耗时（模型训练等场景）"""
    if self.level <= logging.INFO and tick is not None:
        tock = time.time()
        self.info(f"{period_name}耗时为：{(tock - tick) * 1000:>8.2f}ms")
        return tock
    return None


def begin_time(self: logging.Logger) -> float | None:
    """开始计时"""
    if self.level <= logging.INFO:
        return time.time()
    return None


def get_logger(model_cfg: dict, log_level: str) -> logging.Logger:
    """创建模型级 logger（保持向后兼容）"""
    setattr(logging.Logger, "begin_time", begin_time)
    setattr(logging.Logger, "timeit", timeit)

    logger = logging.getLogger(model_cfg.get("model_name", "model"))

    if model_cfg.get("log_level", "") == "":
        model_cfg["log_level"] = log_level

    level = getattr(logging, model_cfg["log_level"].upper(), logging.INFO)
    if level <= logging.DEBUG:
        logger.setLevel(logging.DEBUG)
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
        logger.addHandler(h)
    else:
        logger.setLevel(level)
        dir_name = os.path.join(LOG_DIR, "once_logs")
        os.makedirs(dir_name, exist_ok=True)
        file_name = os.path.join(dir_name, model_cfg.get("model_name", "model") + ".log")
        h = logging.FileHandler(file_name, "w", encoding="utf-8")
        h.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
        logger.addHandler(h)
    return logger
