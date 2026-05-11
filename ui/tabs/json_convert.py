"""JSON互转 Tab — VIA/COCO/YOLO 格式双向转换（BOX + MASK）"""

import gradio as gr

from scripts.viajson.via2coco import run_viatococo
from scripts.viajson.coco2via import main_coco2via
from scripts.viajson.coco2yolo import coco_to_txt
from scripts.viajson.yolo_to_via_project import run_yolo2via
from scripts.viajson.mask_viacoco import convertMASK_VIA2COCO, convertMASK_COCO2VIA


def create_json_convert_tab(cvds: "CVDataStudio") -> None:
    """创建 JSON互转 Tab，包含 BOX 和 MASK 两套格式转换"""
    with gr.Tab("JSON互转(box/mask)"):
        gr.Markdown("""
                    1.请先确认json文件是否存在，注意名称不需要填写'.json'。

                    2.请确保输入的路径存在且可访问。
                    """)
        with gr.Tab("BOX"):
            with gr.Tab("via2coco"):
                with gr.Column():
                    with gr.Row():
                        json_dir_input = gr.Textbox(cvds.label_path, label="输入地址",
                                                    info="生成的coco格式可支持mmdet训练",
                                                    max_lines=7, lines=7)
                        with gr.Column():
                            with gr.Row():
                                json_vianame_input1 = gr.Textbox("via_project",
                                                                  label="project名称",
                                                                  info="不需要输入'.json'")
                                json_coconame_input1 = gr.Textbox("coco", label="COCO名称",
                                                                   info="不需要输入'.json'")
                            with gr.Row():
                                json_supercategory_input1 = gr.Dropdown(
                                    choices=cvds.super, value=cvds.super[0], label="模板名称")
                                super_text = gr.Textbox(label="添加模板")
                                super_btn = gr.Button("添加", icon=cvds.refresh_icon_path)

                    json_info_output = gr.Textbox(label="输出信息", lines=15, max_lines=15)
                    json_vc_ok_button = gr.Button("确认", variant="primary")
                super_btn.click(cvds.add_super_caty, inputs=[super_text],
                                outputs=[json_supercategory_input1])
                json_supercategory_input1.change(fn=None, inputs=[json_supercategory_input1],
                                                  outputs=[json_supercategory_input1])
            json_vc_ok_button.click(run_viatococo,
                                    inputs=[json_dir_input, json_vianame_input1,
                                            json_coconame_input1, json_supercategory_input1],
                                    outputs=json_info_output)

            with gr.Tab("coco2via"):
                with gr.Column():
                    with gr.Row():
                        json_dir_input = gr.Textbox(cvds.label_path, label="输入地址",
                                                    info="输入图片地址，内有json文件，生成后的via文件可通过html打开",
                                                    scale=5)
                        json_coconame_input2 = gr.Textbox("coco", label="COCO名称",
                                                           info="不需要输入'.json'", scale=1)
                        json_vianame_input2 = gr.Textbox("via_project", label="via名称",
                                                          info="不需要输入'.json'", scale=1)
                        json_supercategory_input2 = gr.Dropdown(
                            ["default","other"], label="模板名称",
                            info="不输入,默认为default", scale=1)
                    json_info_output = gr.Textbox(label="输出信息", lines=15, max_lines=15)
                    json_cv_ok_button = gr.Button("确认", variant="primary")
            json_cv_ok_button.click(main_coco2via,
                                    inputs=[json_dir_input, json_coconame_input2,
                                            json_vianame_input2, json_supercategory_input2],
                                    outputs=json_info_output)

            with gr.Tab("coco2yolo"):
                with gr.Column():
                    with gr.Row():
                        json_dir_input = gr.Textbox(cvds.label_path, label="输入地址",
                                                    info="输入图片地址，内有coco文件", scale=5)
                        json_coconame_input2 = gr.Textbox("via_export_coco", label="COCO名称",
                                                           info="不需要输入'.json'", scale=1)
                    json_info_output = gr.Textbox(label="输出信息", lines=15, max_lines=15)
                    json_cy_ok_button = gr.Button("确认", variant="primary")
            json_cy_ok_button.click(coco_to_txt,
                                    inputs=[json_dir_input, json_coconame_input2],
                                    outputs=json_info_output)

            with gr.Tab("yolo2via"):
                with gr.Row():
                    json_yc_input_text = gr.Text(cvds.label_path, label="数据地址", scale=5)
                    json_yc_input_vianame = gr.Text("via_project", label="VIA名称", scale=1)
                    json_yc_input_super = gr.Dropdown(choices=cvds.super, value=cvds.super[0],
                                                       label="模板名称", scale=1)
                    super_yc_text = gr.Textbox(label="添加模板", scale=1)
                    superyc__btn = gr.Button("添加", icon=cvds.refresh_icon_path, scale=1)
                json_yc_input_df = gr.DataFrame(label="标注模板",
                                                 headers=["算法标签", "中文名称"],
                                                 datatype=["str", "str"], row_count=5,
                                                 column_count=(2, "fixed"))
                json_yc_info_output = gr.Textbox(label="输出信息", lines=5, max_lines=5)
                json_yc_ok_button = gr.Button("确认", variant="primary")
            json_yc_ok_button.click(run_yolo2via,
                                    inputs=[json_yc_input_text, json_yc_input_vianame,
                                            json_yc_input_super, json_yc_input_df],
                                    outputs=json_yc_info_output)

        with gr.Tab("MASK"):
            with gr.Tab("via2coco"):
                with gr.Column():
                    with gr.Row():
                        json_dir_input = gr.Textbox(cvds.label_path, label="输入地址",
                                                    info="生成的coco格式可支持mmdet训练",
                                                    max_lines=7, lines=7)
                        with gr.Column():
                            with gr.Row():
                                json_vianame_input1 = gr.Textbox("via_project",
                                                                  label="project名称",
                                                                  info="不需要输入'.json")
                                json_coconame_input1 = gr.Textbox("coco", label="COCO名称",
                                                                   info="不需要输入'.json'")
                            with gr.Row():
                                json_supercategory_input1 = gr.Dropdown(
                                    choices=cvds.super, value=cvds.super[0], label="模板名称")
                                super_text = gr.Textbox(label="添加模板")
                                super_btn = gr.Button("添加", icon=cvds.refresh_icon_path)

                    json_info_output = gr.Textbox(label="输出信息", lines=15, max_lines=15)
                    json_vc_ok_button = gr.Button("确认", variant="primary")
                super_btn.click(cvds.add_super_caty, inputs=[super_text],
                                outputs=[json_supercategory_input1])
                json_supercategory_input1.change(fn=None, inputs=[json_supercategory_input1],
                                                  outputs=[json_supercategory_input1])
            json_vc_ok_button.click(convertMASK_VIA2COCO,
                                    inputs=[json_dir_input, json_vianame_input1,
                                            json_coconame_input1, json_supercategory_input1],
                                    outputs=json_info_output)

            with gr.Tab("coco2via"):
                with gr.Column():
                    with gr.Row():
                        json_dir_input = gr.Textbox(cvds.label_path, label="输入地址",
                                                    info="输入图片地址，内有json文件，生成后的via文件可通过html打开",
                                                    scale=5)
                        json_coconame_input2 = gr.Textbox("coco", label="COCO名称",
                                                           info="不需要输入'.json'", scale=1)
                        json_vianame_input2 = gr.Textbox("via_project", label="via名称",
                                                          info="不需要输入'.json'", scale=1)
                        json_supercategory_input2 = gr.Dropdown(
                            ["default","other"], label="模板名称",
                            info="不输入,默认为default", scale=1)
                    json_info_output = gr.Textbox(label="输出信息", lines=15, max_lines=15)
                    json_cv_ok_button = gr.Button("确认", variant="primary")
            json_cv_ok_button.click(convertMASK_COCO2VIA,
                                    inputs=[json_dir_input, json_vianame_input2,
                                            json_coconame_input2, json_supercategory_input2],
                                    outputs=json_info_output)
