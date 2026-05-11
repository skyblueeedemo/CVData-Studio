"""其他 Tab — 日志查看器 + 审计日志 + 任务队列状态"""

import gradio as gr
from log.audit import read_audit_log
from scripts.task_queue import task_manager


def _format_audit_log() -> str:
    """格式化最近的审计日志为文本"""
    records = read_audit_log(limit=50)
    if not records:
        return "暂无审计记录"
    lines = []
    for r in records:
        lines.append(
            f"[{r['timestamp']}] {r['operator']} | {r['action']} | {r['status']}"
            + (f" | {r.get('target', '')}" if r.get('target') else "")
        )
    return "\n".join(reversed(lines))


def _format_task_status() -> str:
    """格式化任务队列状态"""
    tasks = task_manager.list_tasks(limit=10)
    if not tasks:
        return "暂无后台任务"
    lines = []
    for t in tasks:
        bar = "█" * int(t["progress"] * 10) + "░" * (10 - int(t["progress"] * 10))
        lines.append(
            f"[{t['task_id']}] {t['name']} | {t['status']} | {bar} {int(t['progress']*100)}%"
            + (f" | {t.get('error', '')}" if t.get('error') else "")
        )
    return "\n".join(lines)


def create_other_tab(cvds: "CVDataStudio") -> None:
    """创建其他 Tab，包含日志查看、审计日志、任务队列功能"""
    with gr.Tab("其他"):
        # 系统日志查看
        log_radio = gr.Radio([True, False], value=False, label="系统日志查看")
        log_txt_acc = gr.Accordion("", open=False, visible=False)
        with log_txt_acc:
            log_txt = gr.Text("", label="终端显示", max_lines=30, lines=30)

        log_radio.change(fn=cvds.update_accordion, inputs=log_radio, outputs=log_txt_acc)
        log_radio.change(fn=cvds.update_log, inputs=log_radio, outputs=log_txt)

        gr.Markdown("---")

        # 审计日志查看
        gr.Markdown("### 操作审计日志")
        audit_btn = gr.Button("刷新审计记录", variant="secondary")
        audit_output = gr.Text(_format_audit_log(), label="最近操作记录", max_lines=20, lines=10,
                               interactive=False, every=10)

        audit_btn.click(fn=lambda: _format_audit_log(), outputs=audit_output)

        gr.Markdown("---")

        # 后台任务队列
        gr.Markdown("### 后台任务队列")
        task_btn = gr.Button("刷新任务状态", variant="secondary")
        task_clear_btn = gr.Button("清理已完成任务", variant="secondary")
        task_output = gr.Text(_format_task_status(), label="任务列表", max_lines=15, lines=8,
                              interactive=False, every=5)

        task_btn.click(fn=lambda: _format_task_status(), outputs=task_output)
        task_clear_btn.click(
            fn=lambda: (task_manager.clear_completed(), _format_task_status())[1],
            outputs=task_output,
        )
