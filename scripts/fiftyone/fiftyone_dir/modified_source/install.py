"""
modified_source 安装脚本（精简版）

将必要的自定义 FiftyOne 模块复制到 FiftyOne site-packages 目录。
仅在需要 custom cocofitow 评估方法时使用。

=== 各文件状态 ===
需要：
  - coco_fitow.py   — 自定义评估引擎（statistics.py::fitow_eval 使用）
  - detection.py    — cocofitow 方法路由（evaluate_detections 入口点）

不需要（死代码/微小视觉修改）：
  - stages.py       — SelectSql 类，项目未使用
  - collections.py  — select_sql() 方法，项目未使用
  - utils.py        — normalize_path HTTP URL 修复，项目未使用
  - plotly.py       — 热力图 None 处理 + 绿色高亮，可本地化

=== 长期计划 ===
将 coco_fitow.py 重构为独立模块，不再需要 monkey-patch FiftyOne 源码。
"""

import json
from shutil import copy
import os
import site


def _get_fo_site_packages() -> str:
    """尝试定位 FiftyOne 的 site-packages 目录"""
    for sp in site.getsitepackages():
        fo_eval = os.path.join(sp, "fiftyone", "utils", "eval")
        if os.path.isdir(fo_eval):
            return sp
    # 默认路径（Linux 服务器）
    return "/opt/conda/envs/fo/lib/python3.8/site-packages"


def install_modified_source(workspace_root: str | None = None) -> None:
    """安装必要的 FiftyOne 自定义模块"""
    if workspace_root is None:
        workspace_root = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.realpath(__file__))))))

    modified_dir = os.path.join(workspace_root, "scripts", "fiftyone",
                                "fiftyone_dir", "modified_source")
    sp = _get_fo_site_packages()

    # 仅复制实际使用的文件
    copies = [
        ("detection.py", "fiftyone/utils/eval/detection.py"),
        ("coco_fitow.py", "fiftyone/utils/eval/coco_fitow.py"),
    ]

    for src_name, dst_rel in copies:
        src = os.path.join(modified_dir, src_name)
        dst = os.path.join(sp, dst_rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.exists(src):
            copy(src, dst)
            print(f"[modified_source] Installed: {src_name} -> {dst}")
        else:
            print(f"[modified_source] WARNING: {src_name} not found at {src}")

    print("[modified_source] Installation complete (slim mode)")


if __name__ == "__main__":
    install_modified_source()
