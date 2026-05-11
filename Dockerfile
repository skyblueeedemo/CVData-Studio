# CVData-Studio Dockerfile
# 基于 CUDA 11.8 + Ubuntu 22.04，支持 GPU 推理
FROM nvidia/cuda:11.8-cudnn8-runtime-ubuntu22.04

# 避免交互式安装
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# 安装 Python 3.10 和系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3.10-dev \
    python3-pip \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    wget \
    && rm -rf /var/lib/apt/lists/* \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1 \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.10 1 \
    && python -m pip install --upgrade pip

WORKDIR /app

# 先安装 PyTorch（大文件，利用 Docker 缓存层）
RUN pip install --no-cache-dir torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118

# 安装 openmim 后用 mim 装 mmcv
RUN pip install --no-cache-dir openmim && mim install mmcv==2.1.0

# 安装其余依赖
RUN pip install --no-cache-dir \
    gradio>=4.0.0 \
    fiftyone \
    mmdet==3.3.0 \
    numpy==1.23.5 \
    pandas>=2.0.0 \
    opencv-python>=4.8.0 \
    Pillow>=10.0.0 \
    matplotlib>=3.7.0 \
    imgaug>=0.4.0 \
    GPUtil>=1.4.0 \
    PyYAML>=6.0 \
    openpyxl>=3.1.0

# 复制应用代码
COPY . .

# 创建数据目录
RUN mkdir -p /data /app/log

EXPOSE 8001 8002

CMD ["python", "main.py"]
