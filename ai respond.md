# 问题(权重训练完成，SAM和demo部署)

太棒了！🎉 恭喜你成功跑完了整个训练流程！

从你的日志可以看出几个非常完美的细节：
1. **早停机制完美触发：** 模型在第 38 轮左右（推导得出，因为 Epoch 53 停止，减去 15 轮耐心值）其实就已经达到了很好的状态。Epoch 50 跑出了 **95.69%** 的验证集准确率，这对于 102 分类的任务来说是一个**非常高**的分数！
2. **有效防止过拟合：** 你的训练集准确率（Train Acc）已经飙到了 98%~99%，如果继续死记硬背下去，验证集准确率反而会下降（事实上 Epoch 51-53 验证集 Loss 已经在反弹了）。早停机制及时“锁死”并保存了泛化能力最强的 `best_flower_model.pth`。

现在，咱们的“最强大脑（分类器）”已经就位了。接下来进入最激动人心的阶段：**接入 SAM 模型实现智能抠图，并用 Gradio 搭建带可视化界面的 Web Demo。**

---

### 第一步：安装 SAM 2 与 UI 依赖

在你的 `flower_demo` 环境中，我们需要安装 Facebook 的 Segment Anything 2 (SAM 2) 以及用于构建网页界面的 Gradio。

在终端运行以下命令：
```bash
# 安装网页界面库和图像处理库
pip install gradio opencv-python matplotlib

# 安装 SAM 2 官方库
pip install git+https://github.com/facebookresearch/segment-anything-2.git
```
*(⚠️ **Windows 避坑预警**：安装 SAM 2 时，如果你的电脑没有安装 Microsoft C++ 生成工具，可能会报红色的编译错误。如果遇到大片红字报错，**请立刻把报错发给我**，我教你免编译的极简安装法！)*

---

### 第二步：下载 SAM 2 预训练权重

SAM 2 也需要一个“大脑”来执行分割任务。我们在你的 `flower_demo` 文件夹下新建一个文件夹叫 `weights`，然后把权重下载进去。

在终端运行以下命令（使用 Windows 自带的 curl 下载 small 版本，兼顾速度和精度）：
```bash
mkdir weights
curl -L -o weights/sam2_hiera_small.pt https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_small.pt
```

---

### 第三步：编写终极 Demo 脚本 (`app.py`)

现在，在你的 `flower_demo` 目录下新建一个文件 `app.py`。这个脚本将把**SAM 2 抠图**和**你的 ConvNeXt 分类器**串联起来，并呈现在网页上。

请将以下代码全部复制进 `app.py`：

```python
import gradio as gr
import torch
import torch.nn as nn
from torchvision import models, transforms
import cv2
import numpy as np
from PIL import Image
import json

# 尝试导入 SAM 2，如果报错请联系我
try:
    from sam2.build_sam import build_sam2
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
except ImportError:
    print("⚠️ 警告: SAM 2 未正确安装。")

# ==========================================
# 1. 全局配置与模型加载
# ==========================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 正在使用设备: {DEVICE}")

# --- 加载分类模型 ---
print("正在加载你的花草分类模型...")
classifier = models.convnext_tiny(weights=None) # 不下载预训练权重了，用我们自己训练的
n_inputs = classifier.classifier[2].in_features
classifier.classifier[2] = nn.Linear(n_inputs, 102) 
# 加载你刚才训练好的最佳权重
classifier.load_state_dict(torch.load("best_flower_model.pth", map_location=DEVICE))
classifier = classifier.to(DEVICE)
classifier.eval()

# 分类模型的图像预处理 (必须和验证集一致)
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# 加载类别名称 (这里做个简单的兜底，如果没有 json 文件就直接显示序号)
try:
    with open('cat_to_name.json', 'r', encoding='utf-8') as f:
        cat_to_name = json.load(f)
except FileNotFoundError:
    cat_to_name = {str(i): f"类别 {i}" for i in range(102)}

# --- 加载 SAM 2 分割模型 ---
print("正在加载 SAM 2 分割模型...")
sam2_checkpoint = "weights/sam2_hiera_small.pt"
model_cfg = "sam2_hiera_s.yaml" # small 对应的配置文件
sam2_model = build_sam2(model_cfg, sam2_checkpoint, device=DEVICE)
mask_generator = SAM2AutomaticMaskGenerator(sam2_model)
print("✅ 所有模型加载完毕！")


# ==========================================
# 2. 核心流水线逻辑 (分割 -> 裁剪 -> 分类)
# ==========================================
def process_pipeline(image_pil):
    # 将 PIL 图像转为 OpenCV 格式 (SAM 2 需要的格式)
    image_cv = np.array(image_pil)
    image_rgb = cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB)
    
    # 步骤 1: 使用 SAM 2 生成所有 Mask
    masks = mask_generator.generate(image_rgb)
    
    if len(masks) == 0:
        return "未检测到任何物体", image_pil
    
    # 步骤 2: 启发式筛选最像花朵的 Mask (这里简单取面积最大且靠近中心的物体)
    # 实际应用中，你可以根据面积占比来过滤掉整个背景的 Mask
    best_mask = None
    max_area = 0
    img_area = image_rgb.shape[0] * image_rgb.shape[1]
    
    for mask in masks:
        area = mask['area']
        # 过滤掉超过图片总面积 90% 的 Mask (大概率是背景)
        if area > max_area and area < img_area * 0.9: 
            max_area = area
            best_mask = mask['segmentation']
            
    if best_mask is None:
        best_mask = masks[0]['segmentation'] # 兜底方案

    # 步骤 3: 抠图 (背景置黑)
    mask_3d = np.repeat(best_mask[:, :, np.newaxis], 3, axis=2)
    isolated_img = np.where(mask_3d, image_rgb, 0).astype(np.uint8)
    
    # 找到物体的边界框并裁剪出来，送给分类器
    coords = np.argwhere(best_mask)
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0)
    cropped_plant_cv = isolated_img[y0:y1, x0:x1]
    
    # 转回 PIL 格式供分类器使用
    cropped_pil = Image.fromarray(cropped_plant_cv)
    
    # 步骤 4: 送入你的分类模型
    input_tensor = preprocess(cropped_pil).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        outputs = classifier(input_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        
    # 获取 Top-5 预测结果
    top5_prob, top5_catid = torch.topk(probabilities, 5)
    
    # 组装返回给前端的数据
    result_dict = {}
    for i in range(5):
        prob = top5_prob[i].item()
        # Oxford 102 的文件夹索引通常从 1 开始，我们需要映射一下
        cat_id = str(top5_catid[i].item() + 1) if str(top5_catid[i].item() + 1) in cat_to_name else str(top5_catid[i].item())
        name = cat_to_name.get(cat_id, f"类别 {cat_id}")
        result_dict[name] = prob
        
    return result_dict, cropped_pil


# ==========================================
# 3. 搭建 Gradio 可视化界面
# ==========================================
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        <div style="text-align: center;">
        <h1>🌸 校园花草智能分割与识别系统</h1>
        <p>基于 <b>SAM 2 (Segment Anything)</b> 与 <b>ConvNeXt (迁移学习)</b> 联合驱动</p>
        </div>
        """
    )
    
    with gr.Row():
        with gr.Column(scale=1):
            input_image = gr.Image(type="pil", label="1. 上传实拍花草图片")
            submit_btn = gr.Button("🚀 启动智能流水线 (抠图+识别)", variant="primary")
            
        with gr.Column(scale=1):
            output_crop = gr.Image(type="pil", label="2. SAM 2 智能抠图结果")
            output_label = gr.Label(num_top_classes=5, label="3. 分类模型预测结果")
            
    submit_btn.click(
        fn=process_pipeline,
        inputs=input_image,
        outputs=[output_label, output_crop]
    )

if __name__ == "__main__":
    print("🌐 正在启动 Web 服务...")
    demo.launch(server_name="0.0.0.0", server_port=7860, share=True)
```

---

### 第四步：见证奇迹

所有代码准备好后，在终端运行：
```bash
python app.py
```

运行成功后，终端会打印出一个 `http://127.0.0.1:7860` 的本地链接，以及一个 `https://xxxx.gradio.live` 的公网链接。
你可以直接在电脑浏览器打开本地链接，或者把公网链接发给你的老师和同学用手机体验！

去随便网上找一张背景有点杂乱的花朵照片传进去试试，看看 SAM 2 是如何自动把它抠出来，然后被你的模型精准识别的。如果在此过程中遇到了刚才警告的 SAM 2 编译报错，把错误信息甩给我，我立刻给你兜底方案！






























































































































