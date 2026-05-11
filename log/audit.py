"""操作审计日志模块

记录每次操作的用户名、操作类型、时间、目标目录等信息到 log/audit.log。
格式为 JSON Lines（每行一个 JSON 对象），方便 grep / jq 查询。

用法:
    from log.audit import audit_log, get_operator

    # 设置当前操作人
    set_operator("张三")

    # 记录操作
    audit_log("数据增强", "/data/imgs", status="完成", details={"count": 100, "mode": "batch"})

    # 查询
    records = read_audit_log(limit=50)
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime


AUDIT_LOG_FILE = os.path.join(os.path.dirname(os.path.realpath(__file__)), "audit.log")

# 线程安全的操作人存储
_operator: threading.local = threading.local()


def set_operator(name: str) -> None:
    """设置当前线程的操作人姓名"""
    _operator.name = name


def get_operator() -> str:
    """获取当前操作人姓名"""
    return getattr(_operator, "name", "未设置")


def audit_log(
    action: str,
    target_path: str = "",
    *,
    status: str = "执行",
    details: dict | None = None,
) -> None:
    """记录一条审计日志

    Args:
        action: 操作类型，如 "数据增强"、"AI预标注"、"格式转换"
        target_path: 操作目标目录
        status: 执行状态，"开始"/"完成"/"失败"
        details: 额外信息 dict
    """
    operator = get_operator()
    record = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "operator": operator,
        "action": action,
        "target": target_path,
        "status": status,
    }
    if details:
        record["details"] = details

    try:
        os.makedirs(os.path.dirname(AUDIT_LOG_FILE), exist_ok=True)
        with open(AUDIT_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass  # 审计日志写入失败不应影响主流程


def read_audit_log(limit: int = 100) -> list[dict]:
    """读取最近的审计日志记录"""
    if not os.path.exists(AUDIT_LOG_FILE):
        return []
    records: list[dict] = []
    try:
        with open(AUDIT_LOG_FILE, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
    except Exception:
        return []
    return records[-limit:]


def audit_decorator(action: str):
    """装饰器：自动记录被装饰函数的执行审计

    用法:
        @audit_decorator("数据增强")
        def image_dir_aug(data_path, ...):
            ...
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            # 尝试从第一个位置参数提取路径
            target = ""
            for arg in args:
                if isinstance(arg, str) and (os.path.isabs(arg) or "/" in arg or "\\" in arg):
                    target = arg
                    break

            audit_log(action, target, status="开始")
            try:
                result = func(*args, **kwargs)
                audit_log(action, target, status="完成")
                return result
            except Exception as e:
                audit_log(action, target, status="失败", details={"error": str(e)})
                raise
        return wrapper
    return decorator
