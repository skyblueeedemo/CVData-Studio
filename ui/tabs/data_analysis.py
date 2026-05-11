"""数据分析 Tab — COCO 标签统计、图表可视化、参数进阶"""

import gradio as gr

from scripts.calimgs.coco_label import print_statistics


def create_data_analysis_tab(cvds: "CVDataStudio") -> dict:
    """创建数据分析 Tab，返回跨 Tab 共享的组件引用字典"""
    components = {}

    with gr.Tab("数据分析"):
        gr.Markdown("""
                    1.注意避免文件夹内多个coco文件,筛选条件为含有'coco'字符,结尾为'json'。

                    2.请确保输入的路径存在且可访问。
                    """)
        with gr.Tab("COCO标签"):
            with gr.Column():
                with gr.Row():
                    cal_input1 = gr.Textbox(cvds.label_path, label="数据地址", info="需coco文件", scale=5)
                    cal_input_imgdir_rule = gr.Text(label="检索关键词", info="目录下关键词所有数据")
                    cal_ok_btm = gr.Button("确认")
                cal_info_df = gr.Dataframe(headers=["算法标签", "标签数量", "图片数量", "平均占比"],
                                           datatype=["str", "str", "str", "str"], row_count=10,
                                           column_count=(4, "fixed"))
            with gr.Tab("标签条形图"):
                gr_bar_plot = gr.BarPlot(title="标签条形图", x_title="Label", y_title="Number",
                                          height=400, min_width=1400)
            with gr.Tab("标签散点图"):
                gr_scatter_plot = gr.ScatterPlot(title="标签散点图", x_title="Label", y_title="Number",
                                                  height=400, min_width=1400)
            with gr.Tab("标签折线图"):
                gr_line_plot = gr.LinePlot(title="标签折线图", x_title="Label", y_title="Number",
                                            height=400, min_width=1400)

        with gr.Tab("参数进阶"):
            with gr.Row():
                imgs_num = gr.Textbox("", label="imgs_num", scale=1)
                epoch = gr.Textbox("30", label="epoch", scale=1)
                bs = gr.Textbox("1", label="batch_size", scale=1)
                warmup = gr.Textbox("", label="warmup", scale=2)
                ok_btn = gr.Button("确认", scale=1)

        cal_ok_btm.click(print_statistics, inputs=[cal_input1, cal_input_imgdir_rule],
                          outputs=[cal_info_df, imgs_num, gr_scatter_plot, gr_line_plot, gr_bar_plot])
        ok_btn.click(cvds.add_warmup, inputs=[imgs_num, epoch, bs], outputs=warmup)

    # 返回跨 Tab 共享的组件引用（供 AI预标注 的"一键分析"使用）
    components["cal_info_df"] = cal_info_df
    components["imgs_num"] = imgs_num
    components["gr_scatter_plot"] = gr_scatter_plot
    components["gr_line_plot"] = gr_line_plot
    components["gr_bar_plot"] = gr_bar_plot
    # cal_input_imgdir_rule 也被 AI预标注引用
    components["cal_input_imgdir_rule"] = cal_input_imgdir_rule

    return components
