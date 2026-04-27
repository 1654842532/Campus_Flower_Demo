# 🌸 校园花草智能分割与识别系统

本项目基于 ConvNeXt 微调分类模型与 SAM 2.1 (Segment Anything 2.1) 分割模型，实现对复杂背景下校园花草的智能抠图与识别。

## 🛠️ 环境配置指南 (针对 Windows)

1. **克隆项目并进入目录：**
   ```bash
   git clone [https://github.com/你的用户名/Campus-Flower-Recognition.git](https://github.com/你的用户名/Campus-Flower-Recognition.git)
   cd Campus-Flower-Recognition
创建 Conda 环境：

Bash
conda create -n flower_demo python=3.10 -y
conda activate flower_demo
安装 PyTorch (使用 Nightly 版本以支持 RTX 50 系显卡)：

Bash
conda install pytorch torchvision pytorch-cuda=12.4 -c pytorch-nightly -c nvidia -y
安装 UI 与图像处理依赖：

Bash
pip install gradio opencv-python matplotlib
安装 SAM 2：
为了避免网络问题，推荐从 SAM 2 GitHub 官方 下载 ZIP 源码包，解压到项目目录后运行：

Bash
cd segment-anything-2-main
pip install -e .
cd ..
下载预训练权重：

在项目根目录新建 weights 文件夹。

下载 SAM 2.1 权重并放入该文件夹：

Bash
curl -L -o weights/sam2.1_hiera_small.pt [https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt)
注意： 分类模型的权重 best_flower_model.pth 请向团队成员索取，并放置在项目根目录下。

启动 Web 演示：

Bash
python app.py