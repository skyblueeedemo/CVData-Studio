"""提取标签 Tab — 从 VIA 标注文件中按标签提取图片"""

import gradio as gr

from scripts.viajson.via_get_labels import run_quqian


def create_label_extract_tab(cvds: "CVDataStudio") -> None:
    """创建提取标签 Tab，支持按标签名提取图片并可选导出 COCO"""
    with gr.Tab("提取标签"):
        gr.Markdown('''
                    1.默认使用via_project.json取标签。

                    2.请确保输入的路径存在且可访问。
                    ''')
        with gr.Column():
            with gr.Row():
                get_imgs_input1 = gr.Textbox(cvds.label_path, label="数据地址", scale=5)
                get_imgs_input7 = gr.Textbox("via_project", label="JSON名称", scale=1)
            with gr.Row():
                get_imgs_input2 = gr.Textbox(cvds.label_path, label="保存地址", scale=5)
                get_imgs_input6 = gr.Dropdown(choices=cvds.super, value=cvds.super[0],
                                               label="模板名称")
                super_text = gr.Textbox(label="添加模板")
                super_btn = gr.Button("添加", icon=cvds.refresh_icon_path,
                                      elem_classes='refreshbutton')
                super_btn.click(cvds.add_super_caty, inputs=[super_text],
                                outputs=[get_imgs_input6])
                get_imgs_input6.change(fn=None, inputs=[get_imgs_input6],
                                       outputs=[get_imgs_input6])
            with gr.Row():
                get_imgs_input3 = gr.Textbox("", label="标签名称", info="多标签可使用空格分隔开",
                                              scale=6, lines=7, max_lines=7)
                with gr.Column(min_width=190):
                    get_imgs_input4 = gr.Radio([True, False], value=True, label="其他标签保留",
                                                scale=1)
                    get_imgs_input8 = gr.Radio([True, False], value=True, label="原来模板保留",
                                                scale=1)

                with gr.Column(min_width=190):
                    get_imgs_input9 = gr.Radio([True, False], value=True, label="图片是否复制",
                                                scale=1)
                    get_imgs_input5 = gr.Radio([True, False], value=True, label="转换COCO",
                                                scale=1)
                img_info = gr.Accordion("图片宽高", open=False, visible=False)
                with img_info:
                    get_imgs_input10 = gr.Textbox("", label="width", scale=1)
                    get_imgs_input11 = gr.Textbox("", label="height", scale=1)
            get_imgs_info = gr.Textbox("", label="输出信息", lines=10, max_lines=10)
            get_imgs_btm = gr.Button("开始取图", variant="primary")

        get_imgs_input9.change(fn=cvds.update_box, inputs=[get_imgs_input9, get_imgs_input5],
                                outputs=img_info)
        get_imgs_input5.change(fn=cvds.update_box, inputs=[get_imgs_input9, get_imgs_input5],
                                outputs=img_info)
        get_imgs_btm.click(run_quqian, inputs=[get_imgs_input1, get_imgs_input7, get_imgs_input6,
                                                get_imgs_input2, get_imgs_input3, get_imgs_input4,
                                                get_imgs_input5, get_imgs_input8, get_imgs_input9,
                                                get_imgs_input10, get_imgs_input11],
                           outputs=get_imgs_info)
