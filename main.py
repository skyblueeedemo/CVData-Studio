from __future__ import annotations

import os
os.environ["NO_PROXY"] = "localhost,127.0.0.1"


import os
import numpy as np
import gradio as gr
import shutil
import GPUtil

from threading import Event

from config import get_config, validate_config, get_fiftyone_config_path
from scripts.labeling.code.mmdet_labeling_infer import MM_Infer_Labeling
from scripts.fiftyone.constructflow import GRConstuctFlow
from scripts.fiftyone.fiftyone_app import fiftyone_start
from log.log import flow_api
from log.audit import audit_log, set_operator

from ui.tabs import (
    create_home_tab,
    create_data_manage_tab,
    create_data_analysis_tab,
    create_ai_labeling_tab,
    create_data_augment_tab,
    create_label_extract_tab,
    create_json_convert_tab,
    create_other_tab,
)

cfg = get_config()
css = cfg.ui.css

class CVDataStudio():
    def __init__(self) -> None:
        self.init_mm_mode = False
        self.name_list = [cfg.app.title, "（ฅᵔ·͈༝·͈ᵔฅ）"]
        self.super = ["default","other"]
        self.label_path = cfg.paths.default_label
        self.refresh_icon_path = "ui/imgs/刷新按钮.png"
        self.md = cfg.paths.readme
        self.log_path = cfg.paths.log
        self.root_model_path = cfg.model.root_dir
        self.event = Event()

        # 设置 FiftyOne 配置文件路径（从主配置动态生成）
        os.environ["FIFTYONE_CONFIG_PATH"] = get_fiftyone_config_path()

        # 加载51
        fiftyone_start()

    def fiftyone_health_check(self) -> str:
        """检测 FiftyOne 服务状态：MongoDB 可达性 + App 端口监听。"""
        import socket
        from config import get_config
        fo_cfg = get_config().fiftyone
        lines: list[str] = []

        # 1) MongoDB 连通性
        try:
            import fiftyone.core.odm as fo_odm
            conn = fo_odm.get_db_client()
            conn.admin.command("ping")
            lines.append("✅ MongoDB：已连接")
        except Exception as e:
            lines.append(f"❌ MongoDB：无法连接 ({e})")

        # 2) FiftyOne App 端口
        host = fo_cfg.app_host
        port = fo_cfg.app_port
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(2)
            s.connect((host, port))
            s.close()
            lines.append(f"✅ FiftyOne App：{host}:{port} 可达")
        except Exception as e:
            lines.append(f"❌ FiftyOne App：{host}:{port} 不可达 ({e})")

        return "  |  ".join(lines)

    @flow_api
    def init_model_dir(self) -> list[str]:
        model_list: list[str] = []
        for dir in os.listdir(self.root_model_path):
            if "." not in dir:
                model_list.append(dir)
        return model_list
    
    @flow_api
    def get_gpu_info(self) -> list[str]:
        try:
            gpus = GPUtil.getGPUs()
            less_than_70_list: list[str] = []
            
            for gpu in gpus:
                gpu_name = f"GPU {gpu.id}"
                if gpu.memoryUsed / gpu.memoryTotal < 0.7:
                    less_than_70_list.append(gpu_name)

            return less_than_70_list
        
        except Exception as e:
            print("获取显卡信息失败:", e)
            return ["GPU erro"]
   
    @flow_api
    def update_title(self, value: str) -> gr.HTML:
        return gr.HTML(value=f"""<h1 align="center">{value}</h1>""")

    @flow_api
    def add_name(self, name: str) -> gr.Dropdown:
        if name !="":
            set_operator(name)
            if name not in self.name_list:
                self.name_list.append(name)
        return gr.Dropdown(choices=self.name_list)
    
    def log_md(self) -> str:
        with open(self.md, 'r', encoding='utf-8') as file:
            md_text = file.read()

        return md_text
    
    def open_folder(self, folder_path: str) -> gr.Button | None:
        if os.path.exists(folder_path):
            return gr.Button(link=folder_path)
    
    def image_info(self, display: object) -> object:
        return display
    
    @flow_api
    def _ff_build(self,ff_imagedir_input,ff_input_imgdir_rule,ff_dbname_input,ff_json_input10,ff_json_input1,
                ff_json_input2,ff_json_input3,ff_json_input4,ff_json_input5,
                ff_json_input6,ff_json_input7,ff_json_input8,ff_json_input9,ff_json_input_uniqe,ff_json_sqlname_text):
        print(ff_json_sqlname_text)
        if os.path.exists(ff_imagedir_input):
            if len(ff_json_sqlname_text) != 0:
                ff_dbname = ff_json_sqlname_text
            else:
                ff_dbname = ff_dbname_input
            cf = GRConstuctFlow(ff_dbname, back_up=ff_json_input10)
            cf.run( origin_dir= ff_imagedir_input,imgdir_rule=ff_input_imgdir_rule,file_uniqe=ff_json_input_uniqe,
                    init_dateset = ff_json_input1,merge_origin = ff_json_input2,  
                    merge_label  = ff_json_input3,label_attr = ff_json_input4,via_coco_mode=ff_json_input5,
                    to_sql = ff_json_input6, to_sql_dir = ff_json_input9,
                    del_db = ff_json_input7, del_mode = ff_json_input8
            )
            audit_log("数据入库", ff_imagedir_input, status="完成", details={"db": ff_dbname, "mode": ff_json_input5})
            return "Fiftyone数据库任务已完成!"
        else:
            return "路径不存在，请检查输入路径是否正确。"
    
    @flow_api
    def add_super_caty(self, defau: str) -> gr.Dropdown:
        if defau not in self.super and defau != "":
            self.super.append(defau)
        return gr.Dropdown(choices=self.super)
    
    @flow_api
    def add_warmup(self, num: str, epoch: str, bs: str) -> str:
        w1 = int(num) * int(epoch) // int(bs) * 0.05
        w2 = int(num) * int(epoch) // int(bs) * 0.1

        return str(w1)+"---"+str(w2)
    
    @flow_api
    def plot_forecast(self,final_year, companies, noise, show_legend, point_style="circle"):
        import matplotlib.pyplot as plt
        start_year = 2020
        x = np.arange(start_year, final_year + 1)
        year_count = x.shape[0]
        plt_format = ({"cross": "X", "line": "-", "circle": "o--"})[point_style]
        fig = plt.figure()
        ax = fig.add_subplot(111)
        for i, company in enumerate(companies):
            series = np.arange(0, year_count, dtype=float)
            series = series**2 * (i + 1)
            series += np.random.rand(year_count) * noise
            ax.plot(x, series, plt_format)
        if show_legend:
            plt.legend(companies)
        return fig
    
    @flow_api
    def update_box(self, a: bool, b: bool) -> gr.Accordion:
        if a == False and b == True:
            return gr.Accordion(open=True,visible=True)
        else:
            return gr.Accordion(open=False,visible=False)

    @flow_api
    def update_accordion(self, a: bool) -> gr.Accordion:
        if a == True:
            return gr.Accordion(open=True,visible=True)
        else:
            return gr.Accordion(open=False,visible=False)

    def update_log(self, a: bool) -> str | None:
        if a:
            with open(self.log_path, 'r') as f:
                return f.read()
    
    @flow_api
    def labeling_copy_files(self, file: list, model_name: str) -> str:
        model_dir = cfg.model.root_dir
        new_model_dir = os.path.join(model_dir, model_name)
        if not os.path.exists(new_model_dir):
            os.makedirs(new_model_dir)
        else:
            return "模型名字重复！！无法上传，请更改。"
        
        # 复制文件到目标目录
        for fi in file:
            shutil.copy(fi.name, new_model_dir)
        
        return f" {model_name} 模型已成功上传！"
    
    @flow_api
    def labeling_update_drop(self) -> tuple[gr.Dropdown, gr.Dropdown]:
        return gr.Dropdown(choices=self.init_model_dir()),gr.Dropdown(choices=self.get_gpu_info())

    def file_info(self, dir: str) -> tuple[str | None, str | None]:
        ck = None
        cf = None
        for file in os.listdir(dir):
            if file.endswith(".pth"):
                ck = os.path.join(dir,file)
            elif file.endswith(".py"):
                cf = os.path.join(dir,file)
        # print(ck,cf)
        return ck,cf
    
    @flow_api
    def labeling_model_init(self, model_name: str, gpus: str) -> str:
        if model_name == "" or gpus == "":
            return "请选择模型/显卡"
        device = "cuda:"+gpus[-1]
        model_dir1 = os.path.join(self.root_model_path,model_name)
        checkpoint,config = self.file_info(model_dir1)
        if checkpoint == None or config == None:
            return "配置文件不完整，模型无法启动"
        
        self.mminfer = MM_Infer_Labeling()
        self.mminfer.model_init(config, checkpoint, device)

        return f"{model_name} 模型初始化已完成"
    
    @flow_api
    def labeling_model_init_stop(self) -> str:
        """停止模型推理，卸载模型并释放 GPU 显存。"""
        if hasattr(self, 'mminfer'):
            del self.mminfer
            import torch
            torch.cuda.empty_cache()
            audit_log("模型停止", "", status="完成")
            return "模型已停止，GPU 显存已释放"
        return "当前无正在运行的模型"
    
    @flow_api
    def labeling_model_infer(self, data_path: str, score: str, outfilemode: str) -> str:
        audit_log("AI预标注", data_path, status="开始", details={"score": score, "mode": outfilemode})
        self.mminfer.model_infer(data_path,float(score),outfilemode)
        audit_log("AI预标注", data_path, status="完成")

        return f"AI预标注 {data_path} 已完成"
    
    @flow_api
    def labeling_model_single_infer(self, imgs, score: str) -> tuple[str, object]:
        result,res_image =  self.mminfer.model_single_infer(imgs,float(score))
        audit_log("AI单张推理", "", status="完成", details={"score": score})

        return f"该图算法结果为：{result}",res_image

    def gr_ui(self):
        with gr.Blocks(title=cfg.app.title) as demo:
            gr.HTML(f'<h1 align="center">{cfg.app.title}</h1>')

            # 创建各功能 Tab
            create_home_tab(self)
            create_data_manage_tab(self)
            analysis_components = create_data_analysis_tab(self)
            create_ai_labeling_tab(self, analysis_components)
            create_data_augment_tab(self)
            create_label_extract_tab(self)
            create_json_convert_tab(self)
            create_other_tab(self)

        return demo

if __name__ == "__main__":
    # 启动前校验配置路径
    warnings = validate_config()
    if warnings:
        print("\n=== 配置路径校验 ===")
        for w in warnings:
            print(f"  {w}")
        print("=" * 40 + "\n")

    gt = CVDataStudio()
    demo = gt.gr_ui()
    demo.launch(
        server_name=cfg.server.host,
        server_port=cfg.server.port,
        share=cfg.server.share,
        theme=gr.themes.Soft(),
        css=css
    )
