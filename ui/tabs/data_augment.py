"""数据增强 Tab — imgaug 单张/多张图像增强（支持异步后台任务）"""

import gradio as gr

from scripts.augimgs.COCO_ImageAugWithBox import image_aug, image_dir_aug, check_dir
from scripts.task_queue import task_manager
from log.audit import audit_log


def _submit_aug_task(data_dir, x1, x2, y1, y2, ml1, ml2, count, preview, flip) -> str:
    """提交后台增强任务"""
    def _run(data_dir, x1, x2, y1, y2, ml1, ml2, count, preview, flip, progress_callback=None):
        audit_log("数据增强", data_dir, status="开始",
                  details={"x_offset": f"{x1}~{x2}", "y_offset": f"{y1}~{y2}", "count": count})
        result = image_dir_aug(data_dir, x1, x2, y1, y2, ml1, ml2, count, preview, flip)
        audit_log("数据增强", data_dir, status="完成")
        return result

    task_id = task_manager.submit(
        "批量数据增强",
        _run,
        data_dir, x1, x2, y1, y2, ml1, ml2, count, preview, flip,
    )
    return f"已提交后台任务，任务ID: {task_id}\n可在「其他」Tab 查看进度"


def create_data_augment_tab(cvds: "CVDataStudio") -> None:
    """创建数据增强 Tab，包含单张和多张增强两种模式"""
    with gr.Tab("数据增强"):
        gr.Markdown("""
                    1.暂时只支持XY轴偏移与明亮度调整。

                    2.请确保输入的路径存在且可访问。
                    """)
        with gr.Column():
            with gr.Row():
                x1 = gr.Slider(minimum=-1, maximum=1, value=-0.05, interactive=True, label="偏移X1")
                x2 = gr.Slider(minimum=-1, maximum=1, value=0.05, interactive=True, label="偏移X2")
            with gr.Row():
                y1 = gr.Slider(minimum=-1, maximum=1, value=-0.05, interactive=True, label="偏移Y1")
                y2 = gr.Slider(minimum=-1, maximum=1, value=0.05, interactive=True, label="偏移Y2")
            with gr.Row():
                ml1 = gr.Slider(minimum=-1, maximum=1, value=0.8, interactive=True, label="明亮度1")
                ml2 = gr.Slider(minimum=0, maximum=2, value=1.2, interactive=True, label="明亮度2")

            flip = gr.Slider(minimum=0, maximum=1, value=0, step=0.01, interactive=True,
                             label="水平翻转")
            count = gr.Slider(minimum=1, maximum=50, value=1, step=1, interactive=True,
                              label="增强次数")
        with gr.Tab("单张数据增强"):
            with gr.Row():
                image_input1 = gr.Image(label="原图")
                image_output1 = gr.Gallery(label="增强后的数据", columns=4)
            image_button1 = gr.Button("开始增强", variant="primary")
            image_button1.click(image_aug, inputs=[image_input1, x1, x2, y1, y2, ml1, ml2, count,
                                                    flip], outputs=image_output1)

        with gr.Tab("多张数据增强"):
            with gr.Column():
                with gr.Row():
                    image_input2 = gr.Textbox(cvds.label_path, label="待增强数据文件夹路径",
                                              info="目录要求:'/文件A/文件B/coco.py'  输入'/文件A'即可")
                    info_output = gr.Textbox("", label="提示信息", lines=2, max_lines=2)
                image_radio = gr.Radio(["否", "是"], value="否", label="预览增强图片",
                                       info="默认选择'否',选择'是'非常耗时,不建议打开")
                image_output2 = gr.Gallery(label="增强后的数据", columns=4)
                image_button3 = gr.Button("校验增强目录", variant="primary")
                image_button2 = gr.Button("开始增强", variant="primary")
                # 异步后台任务按钮
                image_button_async = gr.Button("提交后台增强任务", variant="secondary")
                async_status = gr.Textbox("", label="后台任务状态", interactive=False)

        with gr.Accordion("注意事项"):
            gr.Markdown("需要目录中有coco.json文件")

        image_button2.click(image_dir_aug, inputs=[image_input2, x1, x2, y1, y2, ml1, ml2, count,
                                                    image_radio, flip], outputs=image_output2)
        image_button3.click(check_dir, inputs=image_input2, outputs=info_output)
        image_button_async.click(
            _submit_aug_task,
            inputs=[image_input2, x1, x2, y1, y2, ml1, ml2, count, image_radio, flip],
            outputs=async_status,
        )
