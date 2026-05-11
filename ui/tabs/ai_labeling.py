"""AI预标注 Tab — MMDetection 模型上传/初始化/推理/一键入库（支持异步后台任务）"""

import datetime

import gradio as gr

from scripts.calimgs.coco_label import print_statistics
from scripts.task_queue import task_manager
from log.audit import audit_log


def _submit_labeling_task(cvds, data_path, score, outfilemode) -> str:
    """提交后台预标注任务"""
    def _run(data_path, score, outfilemode, progress_callback=None):
        audit_log("AI预标注", data_path, status="开始",
                  details={"score": score, "mode": outfilemode})
        cvds.mminfer.model_infer(data_path, float(score), outfilemode)
        audit_log("AI预标注", data_path, status="完成")
        return f"AI预标注 {data_path} 已完成"

    task_id = task_manager.submit(
        "AI批量预标注",
        _run,
        data_path, score, outfilemode,
    )
    return f"已提交后台任务，任务ID: {task_id}\n可在「其他」Tab 查看进度"


def create_ai_labeling_tab(cvds: "CVDataStudio", analysis_components: dict) -> None:
    """创建 AI预标注 Tab，analysis_components 来自数据分析 Tab 的共享组件"""
    with gr.Tab("AI预标注"):
        gr.Markdown('''
            1.默认生成via_infer.json与coco_label.json，预标注前请检查数据路径下的json文件是否重名！

            2.请确保输入的路径存在且可访问。
        ''')
        labeling_acc = gr.Accordion(label="请将配置文件与模型文件需同时上传(目前仅支持MMDET)",
                                     visible=False, open=False)
        with labeling_acc:
            with gr.Row():
                txt_model_name = gr.Text("", label="模型名称", info="为自己上传的模型起个名字", scale=5)
                btn_labeling_upload = gr.Button("上传")
            labeling_file = gr.Files(label="模型上传(uploading结束后再上传)")
        with gr.Row():
            drop_labeling_mn = gr.Dropdown(cvds.init_model_dir(), label="模型选择", scale=2)
            drop_labeling_gpu = gr.Dropdown(cvds.get_gpu_info(), label="显卡选择", scale=1)
            btn_labeling_f5 = gr.Button(value="", icon=cvds.refresh_icon_path,
                                        elem_classes='refreshbutton')
            btn_labeling_init = gr.Button("启动", scale=1)
            btn_labeling_stop = gr.Button("停止", scale=1)
            rad_labeling_upload_model = gr.Radio([True, False], value=False, label="上传模型", scale=1)
        with gr.Tab("预标注"):
            with gr.Row():
                labeling_input_data = gr.Text("", label="数据路径", scale=4)
                txt_labeling_input_score = gr.Text("0.9", label="阈值", scale=1)
                rad_outfile = gr.Radio(["ALL"], value="ALL", label="生成JSON文件", scale=1)
            btn_labeling_ok = gr.Button("开始标注", variant="primary")
            btn_labeling_async = gr.Button("提交后台预标注任务", variant="secondary")
            labeling_async_status = gr.Textbox("", label="后台任务状态", interactive=False)
        with gr.Tab("在线使用"):
            with gr.Row():
                input_imgs = gr.Image(label="上传图片")
                output_imgs = gr.Image(label="结果图片")
            btn_labeling_infer = gr.Button("开始推理", variant="primary")
        with gr.Row():
            datetimestr = datetime.datetime.now()
            time_str = datetimestr.strftime("%Y%m%d%H%M%S")
            labeling_dbname_input = gr.Textbox(label="数据库名称", value="labeling_" + time_str,
                                               info="不可使用中文", scale=1, visible=False)
            labeling_input_imgdir_rule = gr.Text(label="检索关键词", info="目录下关键词所有数据",
                                                  visible=False)
            labeling_json_input1 = gr.Radio([True, False], value=True, label="初始化数据库",
                                             info="是否保留过往数据信息", scale=1, visible=False)
            labeling_json_input10 = gr.Radio([True, False], value=False, label="备份数据库",
                                              info="默认为否，有需要可自行打开", scale=1, visible=False)
            labeling_json_input2 = gr.Radio([True, False], value=True, label="图片数据入库",
                                             info="只录入图片，无其他信息", scale=1, visible=False)
            labeling_json_input_uniqe = gr.Radio([True, False], value=False, label="图片是否去重",
                                                  info="不建议，录不进去再开", scale=1, visible=False)
            labeling_json_input5 = gr.Radio(["VIA", "COCO", "TXT"], value="VIA", label="入库模式",
                                             info="选择标注格式", scale=1, visible=False)
            labeling_json_input4 = gr.Radio([True, False], value=True, label="标注有效性入库",
                                             info="区分是否为空图", scale=1, visible=False)
            labeling_json_input3 = gr.Radio([True, False], value=True, label="标注框入库",
                                             info="是否导入标注信息", scale=1, visible=False)
            labeling_json_input9 = gr.Textbox(cvds.label_path, label="导出地址", scale=7, visible=False)
            labeling_json_input6 = gr.Radio([True, False], value=False, label="导出数据库",
                                             info="导出.db文件本地查看", scale=2, visible=False)
            labeling_json_input7 = gr.Radio([True, False], value=False, label="删除数据库",
                                             info="可以选择初始化数据库覆盖或选择删除", scale=2, visible=False)
            labeling_json_input8 = gr.Radio(["equal", "in", "all"], value="equal", label="删除模式",
                                             info="equal删除全称 in删除包含 all删除全部", scale=2, visible=False)

        with gr.Row():
            btn_labeling_ruku = gr.Button("一键入库", variant="primary")
            btn_labeling_fenxi = gr.Button("一键分析", variant="primary")

        txt_labeling_info_output = gr.Text("", label="结果输出", lines=5, max_lines=5)

        # Event bindings
        rad_labeling_upload_model.change(cvds.update_accordion, inputs=rad_labeling_upload_model,
                                          outputs=labeling_acc)
        btn_labeling_upload.click(cvds.labeling_copy_files, inputs=[labeling_file, txt_model_name],
                                   outputs=[txt_labeling_info_output])
        btn_labeling_f5.click(cvds.labeling_update_drop, inputs=None,
                              outputs=[drop_labeling_mn, drop_labeling_gpu])
        drop_labeling_mn.change(fn=None, inputs=drop_labeling_mn, outputs=drop_labeling_mn)
        drop_labeling_gpu.change(fn=None, inputs=drop_labeling_gpu, outputs=drop_labeling_gpu)

        btn_labeling_init.click(cvds.labeling_model_init, inputs=[drop_labeling_mn, drop_labeling_gpu],
                                 outputs=txt_labeling_info_output)
        btn_labeling_stop.click(cvds.labeling_model_init_stop, inputs=None,
                                 outputs=txt_labeling_info_output)
        btn_labeling_ok.click(cvds.labeling_model_infer,
                              inputs=[labeling_input_data, txt_labeling_input_score, rad_outfile],
                              outputs=[txt_labeling_info_output])
        btn_labeling_async.click(
            lambda dp, sc, md: _submit_labeling_task(cvds, dp, sc, md),
            inputs=[labeling_input_data, txt_labeling_input_score, rad_outfile],
            outputs=[labeling_async_status],
        )
        btn_labeling_ruku.click(cvds._ff_build,
                                inputs=[labeling_input_data, labeling_input_imgdir_rule,
                                        labeling_dbname_input, labeling_json_input10,
                                        labeling_json_input1,
                                        labeling_json_input2, labeling_json_input3,
                                        labeling_json_input4, labeling_json_input5,
                                        labeling_json_input6, labeling_json_input7,
                                        labeling_json_input8, labeling_json_input9,
                                        labeling_json_input_uniqe],
                                outputs=txt_labeling_info_output)
        btn_labeling_fenxi.click(
            print_statistics,
            inputs=[labeling_input_data, analysis_components["cal_input_imgdir_rule"]],
            outputs=[analysis_components["cal_info_df"], analysis_components["imgs_num"],
                     analysis_components["gr_scatter_plot"], analysis_components["gr_line_plot"],
                     analysis_components["gr_bar_plot"]])
        btn_labeling_infer.click(cvds.labeling_model_single_infer,
                                 inputs=[input_imgs, txt_labeling_input_score],
                                 outputs=[txt_labeling_info_output, output_imgs])
