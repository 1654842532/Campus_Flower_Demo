import gradio as gr
import torch
import torch.nn as nn
from torchvision import models, transforms
import cv2
import numpy as np
from PIL import Image
import json
from ultralytics import YOLOWorld  # 导入免训练的 YOLO-World
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

# ==========================================
# 1. 初始化所有模型
# ==========================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 加载 YOLO-World (开放词汇检测) ---
print("正在加载 YOLO-World 开放词汇检测模型...")
# 自动下载小型预训练权重，速度快精度高
# 明确告诉代码去 weights 文件夹下找本地文件，彻底阻断联网下载
yolo_model = YOLOWorld("weights/yolov8s-world.pt")
# 核心魔法：直接用自然语言告诉它我们要找什么！
yolo_model.set_classes(["flower"]) 

# --- 加载 SAM 2.1 模型 ---
print("正在加载 SAM 2.1 智能分割模型...")
sam2_checkpoint = "weights/sam2.1_hiera_small.pt"
model_cfg = "configs/sam2.1/sam2.1_hiera_s.yaml"
sam2_model = build_sam2(model_cfg, sam2_checkpoint, device=DEVICE)
sam2_predictor = SAM2ImagePredictor(sam2_model) 

# --- 加载 ConvNeXt 分类模型 ---
print("正在加载 花草品种分类模型...")
classifier = models.convnext_tiny(weights=None)
n_inputs = classifier.classifier[2].in_features
classifier.classifier[2] = nn.Linear(n_inputs, 102) 
classifier.load_state_dict(torch.load("best_flower_model.pth", map_location=DEVICE))
classifier = classifier.to(DEVICE)
classifier.eval()

preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

try:
    with open('cat_to_name.json', 'r', encoding='utf-8') as f:
        cat_to_name = json.load(f)
except FileNotFoundError:
    cat_to_name = {str(i): f"类别 {i}" for i in range(102)}


# ==========================================
# 2. 核心大一统流水线
# ==========================================
def process_pipeline(image_pil):
    image_cv = np.array(image_pil)
    image_rgb = cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB)
    
    final_image = image_rgb.copy()
    result_text = ""
    
    # 步骤 1：YOLO-World 零样本检测 "flower"
    # conf=0.1 稍微降低阈值，确保能抓到尽可能多的花，反正有分类器兜底
    yolo_results = yolo_model.predict(image_rgb, conf=0.1) 
    boxes = yolo_results[0].boxes.xyxy.cpu().numpy() 
    
    if len(boxes) == 0:
        return image_pil, "YOLO-World 未检测到任何花朵目标。"
    
    # 告诉 SAM 2 我们要处理这张图了
    sam2_predictor.set_image(image_rgb)
    
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = map(int, box)
        
        # 步骤 2：把 YOLO-World 找出的框，喂给 SAM 2 抠图
        masks, scores, _ = sam2_predictor.predict(
            box=np.array([x1, y1, x2, y2]),
            multimask_output=False 
        )
        best_mask = masks[0]
        
        # 可视化：绿色半透明 Mask
        color = np.array([50, 205, 50], dtype=np.uint8) 
        mask_overlay = np.where(best_mask[..., None], color, final_image)
        final_image = cv2.addWeighted(final_image, 0.6, mask_overlay, 0.4, 0)
        
        # 步骤 3：背景置黑并裁剪，送去分类
        mask_3d = np.repeat(best_mask[:, :, np.newaxis], 3, axis=2)
        isolated_img = np.where(mask_3d, image_rgb, 0).astype(np.uint8)
        
        cropped_plant_cv = isolated_img[y1:y2, x1:x2]
        if cropped_plant_cv.size == 0: continue 
            
        cropped_pil = Image.fromarray(cropped_plant_cv)
        input_tensor = preprocess(cropped_pil).unsqueeze(0).to(DEVICE)
        
        with torch.no_grad():
            outputs = classifier(input_tensor)
            prob = torch.nn.functional.softmax(outputs[0], dim=0)
            
        top1_prob, top1_catid = torch.topk(prob, 1)
        cat_id = str(top1_catid.item() + 1) if str(top1_catid.item() + 1) in cat_to_name else str(top1_catid.item())
        class_name = cat_to_name.get(cat_id, f"类别 {cat_id}")
        confidence = top1_prob.item()
        
        # 可视化：画边界框
        cv2.rectangle(final_image, (x1, y1), (x2, y2), (255, 0, 0), 3)
        result_text += f"目标 #{i+1}: {class_name} (置信度: {confidence*100:.1f}%)\n"

    final_image_pil = Image.fromarray(final_image)
    return final_image_pil, result_text


# ==========================================
# 3. Gradio 界面
# ==========================================
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        <div style="text-align: center;">
        <h1>🌸 校园花草智能分割与识别系统 (终极版)</h1>
        <p>架构：<b>YOLO-World (开放词汇检测)</b> + <b>SAM 2.1 (精细分割)</b> + <b>ConvNeXt (百类细分)</b></p>
        </div>
        """
    )
    
    with gr.Row():
        with gr.Column(scale=1):
            input_image = gr.Image(type="pil", label="上传包含多朵花草的照片")
            submit_btn = gr.Button("🚀 执行大一统流水线", variant="primary")
            
        with gr.Column(scale=1):
            output_image = gr.Image(type="pil", label="流水线处理结果 (定位框 + 抠图掩膜)")
            output_text = gr.Textbox(label="详细分类报告", lines=5)
            
    submit_btn.click(
        fn=process_pipeline,
        inputs=input_image,
        outputs=[output_image, output_text]
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=True)