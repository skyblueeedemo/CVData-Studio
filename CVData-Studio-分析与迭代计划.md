# CVData-Studio 项目分析与迭代升级计划

> 文档生成时间：2026-05-10  
> 当前代码状态：Python 3.10 本地可运行，部分功能未跑通  
> 原始版本：Python 3.8 编写

---

## 一、项目概述

CVData-Studio 是一个基于 **Gradio** 构建的计算机视觉数据生产工具平台，定位为模型训练前的数据处理"第一站"。平台支持多人多任务同时操作，集成了数据管理、AI 预标注、数据统计、数据增强、标注格式转换等核心功能。

### 技术栈

| 层级 | 技术 |
|------|------|
| UI 框架 | Gradio（Web UI） |
| 数据管理 | FiftyOne + MongoDB |
| AI 推理 | MMDetection 3.3.0 + mmcv 2.1.0 |
| 数据增强 | imgaug |
| 深度学习 | PyTorch 2.1.2 / torchvision 0.16.2 |
| GPU 管理 | GPUtil |
| 配置管理 | 自研 JSON 加载器（config.py） |
| 日志 | 自研装饰器（log/log.py） |
| Python 版本 | 原 3.8，现升至 3.10 |

---

## 二、项目目录结构

```
CVData-Studio/
├── main.py                             # 主入口，Gradio UI 组装（~310行）
├── config.py                           # 配置加载模块，JSON 加载 + 路径校验
├── requirements.txt                    # 依赖声明（14 个包版本锁定）
├── Dockerfile                          # Docker 镜像定义（CUDA 11.8 + PyTorch 2.1）
├── docker-compose.yml                  # Docker 三服务编排
├── README.md                           # 项目说明文档
├── config/
│   ├── config.json                     # 主配置（server/paths/model/ui）
│   └── fiftyone.json                   # FiftyOne 专用配置（唯一数据源）
├── log/
│   ├── log.py                          # 三层日志系统（装饰器 + 应用级 logger）
│   └── audit.py                        # 操作审计日志（JSON Lines）
├── ui/
│   ├── style.css                       # Gradio 自定义样式
│   ├── imgs/                           # UI 图片资源
│   └── tabs/                           # 功能 Tab 模块（8 个独立文件）
│       ├── home.py                     # 首页（README + 健康检查）
│       ├── data_manage.py              # 数据管理（FiftyOne 录入/管理/发图）
│       ├── data_analysis.py            # 数据分析（COCO 统计/图表/参数进阶）
│       ├── ai_labeling.py              # AI 预标注（MMDetection 模型/推理/后台任务）
│       ├── data_augment.py             # 数据增强（imgaug 单张/多张/后台任务）
│       ├── label_extract.py            # 提取标签（VIA 取图/COCO 导出）
│       ├── json_convert.py             # JSON 互转（BOX + MASK 双向转换）
│       └── other.py                    # 其他（日志/审计/任务队列查看器）
└── scripts/
    ├── augimgs/
    │   └── COCO_ImageAugWithBox.py     # 数据增强（imgaug，多线程）
    ├── calimgs/
    │   ├── coco_label.py               # COCO 标签统计分析
    │   └── cal_datasets.py             # 数据集计算辅助工具
    ├── fiftyone/
    │   ├── constructflow.py            # Gradio 层 FiftyOne 数据流（GRConstuctFlow）
    │   ├── fiftyone_app.py             # FiftyOne + MongoDB 启动
    │   └── fiftyone_dir/               # FiftyOne 核心封装
    │       ├── construct.py            # FitowBaseImporter 基类 + TXT 导入器
    │       ├── construct_flow.py       # ConstructFlow 核心类（数据库操作）
    │       ├── statistics.py           # 数据统计
    │       ├── server_start.py         # MongoDB 显式启动（端口 8003）
    │       ├── extends/                # VIA/COCO/YOLO 格式工具
    │       └── modified_source/        # FiftyOne 源码修改版（仅 coco_fitow + detection）
    ├── labeling/
    │   ├── code/
    │   │   └── mmdet_labeling_infer.py # MMDetection 推理标注（兼容 2.x/3.x）
    │   └── models/                     # 用户上传的模型存放目录
    ├── viajson/
    │   ├── via2coco.py                 # VIA → COCO 格式转换
    │   ├── coco2via.py                 # COCO → VIA 格式转换
    │   ├── coco2yolo.py                # COCO → YOLO 格式转换
    │   ├── yolo_to_via_project.py      # YOLO → VIA 格式转换
    │   ├── via_get_labels.py           # 标签提取工具
    │   ├── mask_viacoco.py             # Mask 格式 VIA ↔ COCO 转换
    │   └── yolo_data_txt.py            # YOLO ↔ TXT 格式处理
    ├── task_queue.py                   # 异步任务队列（ThreadPoolExecutor）
    └── tests/
        ├── __init__.py
        └── test_viajson.py             # VIA/COCO 核心函数单元测试
```

---

## 三、各模块功能说明

### 3.1 首页（README 展示）

直接读取 `README.md` 渲染为 Markdown，作为平台介绍页。

### 3.2 数据管理（FiftyOne 集成）

通过 FiftyOne + MongoDB 管理图像数据集，分三个子模式：

- **数据库录入**：扫描目录，将图片、VIA/COCO/TXT(YOLO) 标注信息、标注有效性一键入库
- **数据库管理**：查询数据库列表、导出 `.db` 文件、按关键词/全量删除数据库
- **数据库发图**：按 Tag 筛选标注图，导出为 VIA 格式用于发外标注

核心类：`GRConstuctFlow`（继承 `ConstructFlow`），通过 `run()` 方法串联各步骤。

MongoDB 运行于独立端口 8003（由 `server_start.py::start_mongodb()` 管理），FiftyOne 通过 `config/fiftyone.json` 中的 `database_uri` 连接。

### 3.3 数据分析

- 扫描目录中所有含 `coco` 字符的 JSON 文件，统计标签数量、图片数量、平均占比
- 支持条形图、散点图、折线图可视化（基于 Gradio 内置 Plot 组件）
- 附带"参数进阶"功能：根据数据量、epoch、batch_size 计算 warmup 步数

### 3.4 AI 预标注

- 上传 MMDetection 模型（`.pth` 权重 + `.py` 配置）到服务器
- 选择模型、GPU 后初始化推理器
- **预标注模式**：对整个目录批量推理，输出 `via_infer.json` 和 `coco_label.json`
- **在线使用**：上传单张图片，实时返回检测结果图
- 完成后支持"一键入库"（进入 FiftyOne）和"一键分析"（统计标签）

### 3.5 数据增强

基于 `imgaug` 实现，多线程处理：
- 支持 XY 轴偏移、明亮度调整、水平翻转
- 单张图片增强（预览模式）
- 多张图片增强（扫描目录中含 `coco.json` 的文件夹批量处理）

### 3.6 提取标签（取图）

从 VIA 标注文件中按标签名提取图片：
- 可保留/排除其他标签
- 可选择是否复制图片
- 支持导出为 COCO 格式，并可手动指定图片宽高

### 3.7 JSON 互转（BOX / MASK）

支持以下格式双向转换：
- VIA ↔ COCO（检测框 + 实例分割 Mask 两套）
- COCO → YOLO
- YOLO → VIA

### 3.8 其他

- 日志查看器（读取 `log/cvds_log.log` 文件内容展示）

---

## 四、已知问题与兼容性分析

### 4.1 Gradio API 废弃问题（主要 Bug 来源）

Gradio 4.x 版本移除了 `ComponentClass.update()` 静态方法，统一改为直接返回组件实例。当前代码大量使用旧式写法，**是功能不跑通的核心原因**。

受影响位置：

| 文件 | 废弃写法 | 正确写法（Gradio 4+） |
|------|---------|----------------------|
| `main.py` | `gr.HTML.update(...)` | `gr.HTML(...)` |
| `main.py` | `gr.Dropdown.update(choices=...)` | `gr.Dropdown(choices=...)` |
| `main.py` | `gr.Accordion.update(open=..., visible=...)` | `gr.Accordion(open=..., visible=...)` |
| `main.py` | `gr.Button.update(link=...)` | `gr.Button(link=...)` |
| `scripts/fiftyone/constructflow.py` | `gr.Dropdown.update(choices=..., value=...)` | `gr.Dropdown(choices=..., value=...)` |
| `scripts/calimgs/coco_label.py` | `gr.ScatterPlot.update(...)` 等 | 直接返回 `pd.DataFrame` |

### 4.2 FiftyOne `search_datasets` 调用问题

`main.py` 中调用 `ConstructFlow.search_datasets` 时作为静态方法使用，但 `construct_flow.py` 中该方法定义为普通实例方法且抛出 `NotImplementedError`，`GRConstuctFlow` 子类也未实现该方法，导致"获取数据库名称"功能无效。

### 4.3 `db_tags` 函数返回值数量不匹配

`constructflow.py` 中的 `db_tags()` 函数 `return` 了三个值，但 `main.py` UI 中 `ff_json_sqlname1.change` 只绑定了两个 `outputs`，会触发 Gradio 运行时报错。

### 4.4 Python 3.10 下潜在兼容性

- `imgaug` 库官方对 Python 3.10+ 支持不完善（部分依赖 `numpy` 内部 API 变化），在 3.10 下可能出现警告或运行错误，建议关注或替换
- `collections.Mapping` 等在 3.10 中已彻底移除（需用 `collections.abc.Mapping`），如 FiftyOne 修改源码中有此用法需核查

### 4.5 `modified_source` 维护风险

`scripts/fiftyone/fiftyone_dir/modified_source/` 存放的是 FiftyOne 源码的魔改版（`collections.py` 36万行、`stages.py` 24万行等），维护成本极高，一旦 FiftyOne 升级即失效。

---

## 五、迭代升级计划

---

### 阶段一：兼容性修复 ✅ 已完成

**目标**：让所有已有功能在 Python 3.10 + 最新 Gradio 环境下正常运行。

**完成时间**：2026-05-10

#### 任务清单

1. ✅ **修复全部 `gr.XXX.update()` 调用** — 15 处修改，4 个文件
2. ✅ **实现 `search_datasets` 方法** — 改为 @staticmethod
3. ✅ **修复 `db_tags` 返回值** — 统一返回 2 个值
4. ✅ **验证 imgaug 兼容性** — numpy==1.23.5 锁定
5. ✅ **统一 `requirements.txt`** — 14 个依赖版本锁定

---

### 阶段二：代码重构与质量提升 ✅ 已完成

**目标**：降低维护成本，提升代码可读性与健壮性，消除技术债。

**完成时间**：2026-05-10

#### 任务清单

1. ✅ **`main.py` 拆分重构** — 607→265 行，拆分为 8 个 Tab 模块
2. ✅ **消除 `modified_source` 依赖** — 评估 7 个文件，精简为 2 个核心文件
3. ✅ **统一日志系统** — 三层架构（应用级/装饰器/模型级），输出到 log/cvds_log.log
4. ✅ **配置项补全与校验** — validate_config()，JSON 配置体系
5. ✅ **类型注解补全** — Python 3.10 风格 `X | Y` 语法

---

### 阶段三：功能完善与新特性 ✅ 完成

**目标**：补全待定功能，提升平台实用性。

**周期预估**：3~4 周 | 已完成 (2026-05-11)

#### 任务清单

1. ✅ **数据管理 - 入库模式增加 TXT 格式支持** (2026-05-11)
   - 新增 `TxtLabelImporter` / `TxtLabelTypes` 自定义导入器，支持 .txt YOLO 标注直接入库
   - 新增 `GRFileAttrTXTDatasetImporter` 标注有效性检查
   - UI 入库模式扩展为 ["VIA", "COCO", "TXT"]

2. ✅ **AI 预标注 - 模型停止功能** (2026-05-11)
   - 实现 `labeling_model_init_stop()`：del mminfer + torch.cuda.empty_cache()

3. ✅ **数据统计 - 补全标注框统计** (2026-05-11)
   - 恢复注释掉的标注框统计，修复 `image_id` 类型混用（`str`/`int`），统一 ID 归一化

4. ❌ **多用户支持增强** (已移除)
   - 经测试判定为多余功能，已删除 `config/users.json`，还原为内存列表

5. ❌ **数据增强扩展** (已取消)
   - 功能已取消，残留的"还没想好"按钮已删除

6. ✅ **FiftyOne 状态健康检查** (2026-05-11)
   - MongoDB ping + App 端口探测，首页显示服务状态（✅/❌）

---

### 阶段四：工程化与部署优化 ✅ 完成

**目标**：支持团队协作部署，提升系统稳定性与可观测性。

**完成时间**：2026-05-11

#### 任务清单

1. ✅ **Docker 化部署**
   - 编写 `Dockerfile`（CUDA 11.8 + PyTorch 2.1.2）和 `docker-compose.yml`（Gradio + MongoDB）
   - 移除全部硬编码服务器限制（6 个 UI Tab + 4 个 viajson 脚本 + main.py），改为通用路径检查提示

2. ✅ **异步任务队列**
   - 新增 `scripts/task_queue.py`，基于 `ThreadPoolExecutor` 实现后台任务 + 进度追踪
   - 数据增强 Tab 和 AI 预标注 Tab 各增加"提交后台任务"按钮

3. ✅ **单元测试覆盖**
   - 新增 `scripts/tests/test_viajson.py`，覆盖 `init_coco`、`findlabelnum`、`print_statistics`、`plot` 等核心函数
   - 测试 `image_id` str/int 混用、rule 过滤等边界场景

4. ✅ **操作审计日志**
   - 新增 `log/audit.py`，JSON Lines 格式记录操作人/操作类型/时间/目录
   - `main.py` 的 `add_name`、`_ff_build`、模型初始化和推理方法均已接入审计
   - 「其他」Tab 新增审计日志查看器和后台任务状态面板

> ❌ 已移除：API 化（FastAPI REST 封装）— 讨论后决定暂不实施

---

### 阶段五：Bug 修复与环境适配 ✅ 完成

**目标**：修复阶段一至四遗留的兼容性和配置问题，适配 MMDetection 3.3 环境。

**完成时间**：2026-05-12

#### 任务清单

1. ✅ **COCO 统计兼容官方 COCO 格式**
   - 移除 `"coco" in each_file` 文件名过滤器，改为 JSON 结构检测（`images`/`annotations`/`categories`）
   - 修复前 `instances_train2017.json` 等文件无法被统计

2. ✅ **GPU 0 可选择**
   - `main.py::get_gpu_info()` 移除 `if gpu_name != "GPU 0"` 硬编码过滤

3. ✅ **过期 import 路径修复**
   - `mmdet_labeling_infer.py` 中 `scripts.datatools_viajson` → `scripts/viajson`

4. ✅ **MongoDB 专用端口 8003**
   - 修复 `server_start.py` 两处 bug：`mongod` 命令缺失、字段名 `fo_data` → `database_dir`
   - 新增 `start_mongodb()` 和 `_find_mongod()`，6 级自动发现 + 端口占用检测 + 就绪轮询
   - `fiftyone_app.py` 启动顺序：启动 MongoDB → 等待就绪 → 启动 FiftyOne App
   - `config.py::get_fiftyone_config_path()` 简化，仅做路径解析
   - 最终实现 Gradio 后端和 FiftyOne 桌面端共享同一 MongoDB

5. ✅ **MMDetection 3.x 兼容适配**
   - `inference_detector` 返回 `DetDataSample`（3.x）vs `list[ndarray]`（2.x）
   - 类别名 `model.dataset_meta['classes']`（3.x）vs `model.CLASSES`（2.x）
   - bbox 不再含 score 列（3.x 中 score 为独立张量）
   - 新增 `_parse_result()` / `_get_class_names()` / `_detect_mmdet_version()` 兼容方法

---

## 六、当前进度

```
阶段一（兼容性修复）  ████████████████████  ✅ 完成 (2026-05-10)
阶段二（代码重构）    ████████████████████  ✅ 完成 (2026-05-10)
配置系统重构          ████████████████████  ✅ 完成 (2026-05-10)
阶段三（功能完善）    ████████████████████  ✅ 完成 (2026-05-11)
  ✅ 3.1 TXT格式入库
  ✅ 3.2 模型停止功能
  ✅ 3.3 标注框统计
  ❌ 3.4 多用户支持（已移除）
  ❌ 3.5 数据增强扩展（已取消）
  ✅ 3.6 FiftyOne健康检查
阶段四（工程化）      ████████████████████  ✅ 完成 (2026-05-11)
阶段五（Bug修复）     ████████████████████  ✅ 完成 (2026-05-12)
  ✅ 5.1 COCO统计兼容官方格式
  ✅ 5.2 GPU 0 可选择
  ✅ 5.3 过期import路径修复
  ✅ 5.4 MongoDB专用端口8003
  ✅ 5.5 MMDetection 3.x兼容适配
```

---

## 七、快速启动参考

```bash
# 1. 创建环境
conda create -n py310_gdt python==3.10 -y
conda activate py310_gdt

# 2. 安装依赖
pip install torch==2.1.2 torchvision==0.16.2
pip install gradio imgaug GPUtil
pip install mmdet==3.3.0
pip install openmim && mim install mmcv==2.1.0
pip install fiftyone-desktop

# 3. 修改配置
# 编辑 config/config.json，设置 server.host、paths.default_label 等
# 编辑 config/fiftyone.json，设置 database_uri、default_app_port 等

# 4. 启动
python main.py
# Gradio 主界面 http://127.0.0.1:8001
# FiftyOne App  http://127.0.0.1:8002
# MongoDB       mongodb://127.0.0.1:8003
```

---

*本文档由代码分析自动生成，如有遗漏请结合实际代码补充