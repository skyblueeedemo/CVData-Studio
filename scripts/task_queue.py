"""异步任务队列 — 后台执行耗时操作并推送进度

使用 concurrent.futures.ThreadPoolExecutor，无需额外依赖。
与 Gradio 集成：任务提交后返回 task_id，UI 通过轮询 get_task_progress() 获取进度。

用法:
    from scripts.task_queue import task_manager

    def my_heavy_work(data_dir, progress_callback=None):
        for i, item in enumerate(items):
            do_work(item)
            if progress_callback:
                progress_callback(i / len(items), f"处理中 {i+1}/{len(items)}")
        return "完成"

    task_id = task_manager.submit("数据增强", my_heavy_work, "/data/imgs")
    # UI 用 task_id 轮询进度
    status = task_manager.get_task(task_id)
"""

from __future__ import annotations

import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, Future
from typing import Any, Callable


class TaskInfo:
    """单个任务的运行状态"""
    def __init__(self, task_id: str, name: str):
        self.task_id = task_id
        self.name = name
        self.progress: float = 0.0
        self.message: str = "等待中..."
        self.status: str = "pending"  # pending / running / done / failed
        self.result: Any = None
        self.error: str | None = None
        self.started_at: float | None = None
        self.finished_at: float | None = None

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "name": self.name,
            "progress": self.progress,
            "message": self.message,
            "status": self.status,
            "error": self.error,
        }


class TaskManager:
    """异步任务管理器（单例）"""

    _instance: TaskManager | None = None
    _lock = threading.Lock()

    def __new__(cls) -> TaskManager:
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if self._initialized:
            return
        self._executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="cvds-task")
        self._tasks: dict[str, TaskInfo] = {}
        self._initialized = True

    def submit(
        self,
        name: str,
        func: Callable,
        *args,
        **kwargs,
    ) -> str:
        """提交一个后台任务，返回 task_id"""
        task_id = str(uuid.uuid4())[:8]
        task = TaskInfo(task_id, name)
        self._tasks[task_id] = task

        def _progress_callback(pct: float, msg: str = "") -> None:
            task.progress = min(pct, 1.0)
            task.message = msg

        kwargs["progress_callback"] = _progress_callback

        def _wrapper() -> Any:
            task.status = "running"
            task.started_at = time.time()
            task.message = "开始执行..."
            try:
                result = func(*args, **kwargs)
                task.result = result
                task.status = "done"
                task.progress = 1.0
                task.message = "完成"
                return result
            except Exception as e:
                task.status = "failed"
                task.error = str(e)
                task.message = f"失败: {e}"
                raise
            finally:
                task.finished_at = time.time()

        future: Future = self._executor.submit(_wrapper)
        future.add_done_callback(lambda f: None)  # 吞掉异常（已在 wrapper 中处理）
        return task_id

    def get_task(self, task_id: str) -> TaskInfo | None:
        """查询任务状态"""
        return self._tasks.get(task_id)

    def list_tasks(self, limit: int = 10) -> list[dict]:
        """列出最近的任务（最新在前）"""
        tasks = sorted(self._tasks.values(), key=lambda t: t.started_at or 0, reverse=True)
        return [t.to_dict() for t in tasks[:limit]]

    def clear_completed(self) -> int:
        """清理已完成/失败的任务记录，返回清理数量"""
        to_remove = [
            tid for tid, t in self._tasks.items()
            if t.status in ("done", "failed")
        ]
        for tid in to_remove:
            del self._tasks[tid]
        return len(to_remove)


# 全局单例
task_manager = TaskManager()
