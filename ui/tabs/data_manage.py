"""数据管理 Tab — FiftyOne 数据库录入/管理/发图"""

import gradio as gr

from config import get_config
from scripts.fiftyone.constructflow import db_tags, send_image
from scripts.fiftyone.fiftyone_dir.construct_flow import ConstructFlow

cfg = get_config()


def create_data_manage_tab(cvds: "CVDataStudio") -> None:
    """创建数据管理 Tab，包含数据库录入、管理、发图三个子模式"""
    with gr.Tab("数据管理"):
        gr.Markdown("""
                    1.文件夹内图片名称尽量保证唯一性，否则导入失败，需要打开强制去重功能，会出现框与图不符情况!

                    2.请确保输入的路径存在且可访问。
                    """)
        with gr.Column():
            with gr.Row():
                ff_imagedir_input = gr.Textbox(cvds.label_path, label="输入地址",
                                               info="数据与JSON文件所在地址,支持多个文件夹同时录入", scale=5)
                ff_input_imgdir_rule = gr.Text(label="检索关键词", info="目录下关键词所有数据")
                ff_build_button = gr.Button("构建数据")
                gr.Button("51客户端", link=f'http://{cfg.fiftyone.app_host}:{cfg.fiftyone.app_port}/')

            with gr.Tab("数据库录入"):
                with gr.Row():
                    ff_dbname_input = gr.Textbox(label="数据库名称", info="不可使用中文", scale=1)
                    ff_json_input1 = gr.Radio([True, False], value=False, label="初始化数据库",
                                              info="是否保留过往数据信息", scale=1)
                    ff_json_input10 = gr.Radio([True, False], value=False, label="备份数据库",
                                               info="默认为否，有需要可自行打开", scale=1)
                    ff_json_input2 = gr.Radio([True, False], value=False, label="图片数据入库",
                                              info="只录入图片，无其他信息", scale=1)
                    ff_json_input_uniqe = gr.Radio([True, False], value=False, label="图片是否去重",
                                                   info="不建议，录不进去再开", scale=1)
                    ff_json_input5 = gr.Radio(["VIA", "COCO", "TXT"], value="VIA", label="入库模式",
                                              info="选择标注格式", scale=1)
                    ff_json_input4 = gr.Radio([True, False], value=False, label="标注有效性入库",
                                              info="区分是否为空图", scale=1)
                    ff_json_input3 = gr.Radio([True, False], value=False, label="标注框入库",
                                              info="是否导入标注信息", scale=1)
            with gr.Tab("数据库管理"):
                with gr.Column():
                    with gr.Row():
                        ff_json_sqlname = gr.Dropdown(label="数据库名称", scale=1)
                        ff_json_sqlname_text = gr.Textbox(label="关键词")
                        ff_json_sqlnamef5 = gr.Button("获取", icon=cvds.refresh_icon_path,
                                                      elem_classes='refreshbutton', scale=1)
                        ff_json_input9 = gr.Textbox(cvds.label_path, label="导出地址", scale=7)
                    with gr.Row():
                        ff_json_input6 = gr.Radio([True, False], value=False, label="导出数据库",
                                                  info="导出.db文件本地查看,不填则默认地址", scale=2)
                        ff_btn_db = gr.Button("导出", scale=1)
                        ff_json_input7 = gr.Radio([True, False], value=False, label="删除数据库",
                                                  info="可以选择初始化数据库覆盖，或者选择删除", scale=2)
                        ff_json_input8 = gr.Radio(["equal", "in", "all"], value="equal", label="删除模式",
                                                  info="equal删除全称 in删除包含 all删除全部", scale=2)
                        ff_btn_del = gr.Button("删除", scale=1)
                ff_json_sqlnamef5.click(ConstructFlow.search_datasets, inputs=ff_json_input8,
                                        outputs=ff_json_sqlname)
                ff_json_sqlname.change(None, inputs=[ff_json_sqlname], outputs=[ff_json_sqlname])
            with gr.Tab("数据库发图"):
                with gr.Column():
                    with gr.Row():
                        ff_json_sqlname1 = gr.Dropdown(label="数据库名称", scale=1)
                        ff_json_sqlnamef51 = gr.Button("获取", icon=cvds.refresh_icon_path,
                                                       elem_classes='refreshbutton', scale=1)
                        ff_json_input15 = gr.Dropdown(label="数据库标签", scale=3)
                        ff_json_input13 = gr.Textbox("", label="发图日期", scale=2)
                        ff_json_input_options = gr.Radio([True, False], value=False, label="添加模板", scale=1)
                    ff_json_input_options_Acc = gr.Accordion("VIA文件标注模板(中文可不填)", open=False,
                                                             visible=False)
                    with ff_json_input_options_Acc:
                        ff_json_via_df = gr.Dataframe(headers=["算法标签", "中文名称"],
                                                       datatype=["str", "str"], row_count=5,
                                                       column_count=(2, "fixed"))
                    with gr.Row():
                        ff_json_input12 = gr.Textbox(cvds.label_path, label="发图地址", scale=6)
                        ff_json_input14 = gr.Button("发图", scale=1)

        ff_info_output = gr.Textbox(label="输出信息", lines=10, max_lines=10)

        # Event bindings for 数据库发图
        ff_json_sqlnamef51.click(ConstructFlow.search_datasets, inputs=ff_json_input8,
                                 outputs=ff_json_sqlname1)
        ff_json_sqlname1.change(fn=db_tags, inputs=[ff_json_sqlname1],
                                outputs=[ff_json_input15, ff_json_input13])
        ff_json_input15.change(None, inputs=[ff_json_input15], outputs=[ff_json_input15])

        ff_json_input14.click(send_image,
                              inputs=[ff_json_sqlname1, ff_json_input15, ff_json_input12,
                                      ff_json_input13, ff_json_via_df],
                              outputs=ff_info_output)

        # Event bindings for 构建/导出/删除
        ff_build_button.click(cvds._ff_build,
                              inputs=[ff_imagedir_input, ff_input_imgdir_rule, ff_dbname_input,
                                      ff_json_input10, ff_json_input1,
                                      ff_json_input2, ff_json_input3, ff_json_input4, ff_json_input5,
                                      ff_json_input6, ff_json_input7, ff_json_input8, ff_json_input9,
                                      ff_json_input_uniqe, ff_json_sqlname_text],
                              outputs=ff_info_output)
        ff_btn_del.click(cvds._ff_build,
                         inputs=[ff_imagedir_input, ff_input_imgdir_rule, ff_json_sqlname,
                                 ff_json_input10, ff_json_input1,
                                 ff_json_input2, ff_json_input3, ff_json_input4, ff_json_input5,
                                 ff_json_input6, ff_json_input7, ff_json_input8, ff_json_input9,
                                 ff_json_input_uniqe, ff_json_sqlname_text],
                         outputs=ff_info_output)
        ff_btn_db.click(cvds._ff_build,
                        inputs=[ff_imagedir_input, ff_input_imgdir_rule, ff_json_sqlname,
                                ff_json_input10, ff_json_input1,
                                ff_json_input2, ff_json_input3, ff_json_input4, ff_json_input5,
                                ff_json_input6, ff_json_input7, ff_json_input8, ff_json_input9,
                                ff_json_input_uniqe, ff_json_sqlname_text],
                        outputs=ff_info_output)

        ff_json_input_options.change(cvds.update_accordion, inputs=ff_json_input_options,
                                     outputs=ff_json_input_options_Acc)
