"""首页 Tab — 展示 README 内容 + 服务状态"""

import gradio as gr


def create_home_tab(cvds: "CVDataStudio") -> None:
    """创建首页 Tab，渲染 README.md 内容，展示服务健康状态"""
    with gr.Tab("首页"):
        # 服务健康状态
        gr.Markdown(
            f"**服务状态**：{cvds.fiftyone_health_check()}"
        )
        gr.Markdown("---")
        gr.Markdown(cvds.log_md())
