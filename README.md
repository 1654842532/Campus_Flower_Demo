# 🌸 校园花草智能分割与识别系统 (终极版)

本项目基于目前最前沿的计算机视觉“大一统”零样本分割架构，实现对复杂背景下多目标校园花草的智能抠图与精准识别。

## 💡 核心架构图
1. **YOLO-World (开放词汇检测)：** 接收纯文本提示 `["flower"]`，实现零样本（Zero-shot）全图花朵目标精准定位。
2. **SAM 2.1 (精细分割)：** 接收 YOLO 输出的 Bounding Box，实现像素级的高精度背景滤除。
3. **ConvNeXt (百类细分)：** 对抠出的纯净花朵进行特征提取，在 Oxford 102 数据集上微调，实现高精度品种分类。

---

## 🛠️ 环境配置指南 (Windows / RTX 50 系显卡适配)

### 1. 基础环境准备
```bash
git clone [https://github.com/1654842532/Campus_Flower_Demo.git](https://github.com/1654842532/Campus_Flower_Demo.git)
cd Campus-Flower-Recognition
conda create -n flower_demo python=3.10 -y
conda activate flower_demo
2. 核心深度学习框架安装
由于 RTX 50 系显卡架构较新，需安装 PyTorch Nightly 版本：

Bash
conda install pytorch torchvision pytorch-cuda=12.4 -c pytorch-nightly -c nvidia -y
3. 安装依赖与 UI 库
Bash
pip install gradio opencv-python matplotlib ultralytics
4. 解决国内网络限制 (关键步骤)
本项目依赖 OpenAI 的 CLIP 模型和 Meta 的 SAM 2.1，强烈建议使用离线源码包安装：

安装 CLIP： 去 CLIP 官方 GitHub 下载 ZIP 源码包，解压到项目目录下，进入该文件夹并在终端运行 pip install -e .。完成后返回项目根目录。

安装 SAM 2.1： 去 SAM 2 官方 GitHub 下载 ZIP 源码包，同样解压后进入目录运行 pip install -e .。完成后返回项目根目录。

5. 权重文件放置
在项目根目录新建 weights 文件夹，并放入以下三个权重文件（请向项目维护者索取或自行下载）：

yolov8s-world.pt (YOLO-World 权重)

sam2.1_hiera_small.pt (SAM 2.1 权重)

best_flower_model.pth (ConvNeXt 自定义微调分类权重，放在根目录即可)

6. 一键启动 Web 演示
Bash
python app.py