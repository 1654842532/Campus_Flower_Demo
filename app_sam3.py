import gradio as gr
import torch
import torch.nn as nn
from torchvision import models, transforms
import cv2
import numpy as np
from PIL import Image
import json
import os

# --- 导入 SAM 3 ---
try:
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    HAS_SAM3 = True
except Exception as e:
    print(f"⚠️ 警告: SAM 3 导入失败！真正的底层原因是: {e}")
    HAS_SAM3 = False

# ==========================================
# 1. 全局配置与模型加载
# ==========================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TARGET_DTYPE = torch.float32

print(f"🚀 正在使用设备: {DEVICE}")

# --- 加载分类模型 ---
classifier = models.convnext_tiny(weights=None)
n_inputs = classifier.classifier[2].in_features
classifier.classifier[2] = nn.Linear(n_inputs, 102)

MODEL_PATH = "best_flower_model.pth"
if os.path.exists(MODEL_PATH):
    classifier.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
classifier = classifier.to(DEVICE).to(TARGET_DTYPE)
classifier.eval()

preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

try:
    with open("cat_to_name.json", "r", encoding="utf-8") as f:
        cat_to_name = json.load(f)
except FileNotFoundError:
    cat_to_name = {str(i): f"类别 {i}" for i in range(102)}

# --- 加载 SAM 3 模型 ---
if HAS_SAM3:
    print(f"正在加载 SAM 3.1 分割模型...")
    try:
        BPE_PATH = os.path.join(os.getcwd(), "sam3-main", "sam3", "assets", "bpe_simple_vocab_16e6.txt.gz")
        if not os.path.exists(BPE_PATH):
            BPE_PATH = "sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz"

        CHECKPOINT_PATH = "C:\\Users\\deana\\Desktop\\sam3.1_multiplex.pt"
        if os.path.exists(CHECKPOINT_PATH):
            sam3_model = build_sam3_image_model(checkpoint_path=CHECKPOINT_PATH, bpe_path=BPE_PATH, load_from_HF=False) 
        else:
            sam3_model = build_sam3_image_model(bpe_path=BPE_PATH) 

        sam3_model = sam3_model.to(DEVICE, dtype=TARGET_DTYPE)
        sam3_processor = Sam3Processor(sam3_model)
        print("✅ SAM 3.1 加载完毕！")
    except Exception as e:
        print(f"❌ SAM 3 加载失败: {e}")
        HAS_SAM3 = False

# ==========================================
# 2. 核心流水线逻辑
# ==========================================
def process_pipeline(image_pil, text_prompt="flower"):
    if not HAS_SAM3:
        return {"SAM 3 未加载": 0.0}, image_pil

    # 简单的中转英支持 (SAM 3 主要是英文提示)
    prompt_map = {"花": "flower", "叶子": "leaf", "玫瑰": "rose", "植物": "plant"}
    text_prompt = prompt_map.get(text_prompt, text_prompt)

    # 缩放图片
    max_size = 1024
    if max(image_pil.size) > max_size:
        image_pil.thumbnail((max_size, max_size), Image.LANCZOS)

    try:
        # 启用 cuda 自动混合精度，完美化解类型冲突
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            inference_state = sam3_processor.set_image(image_pil)
            print(f"🔍 正在寻找: {text_prompt}...")
            output = sam3_processor.set_text_prompt(state=inference_state, prompt=text_prompt)
        
        masks = output["masks"]
        scores = output["scores"]

        if masks is None or len(masks) == 0:
            return {"未找到目标": 0}, image_pil

        # 1. 鲁棒的 Mask 获取逻辑
        best_idx = torch.argmax(scores)
        # 确保 Mask 形状为 (H, W)
        best_mask = masks[best_idx].cpu().float().numpy()
        if best_mask.ndim == 3: # 处理 (1, H, W) 的情况
            best_mask = best_mask[0]
        
        # 2. 形状对齐检查
        image_np = np.array(image_pil.convert("RGB"))
        h, w = image_np.shape[:2]
        if best_mask.shape != (h, w):
            print(f"📏 掩码形状不匹配，正在调整: {best_mask.shape} -> {(h, w)}")
            best_mask = cv2.resize(best_mask, (w, h), interpolation=cv2.INTER_LINEAR)

        # 3. 抠图逻辑 (修正维度对齐)
        mask_binary = (best_mask > 0.5).astype(np.uint8)
        isolated_img = cv2.bitwise_and(image_np, image_np, mask=mask_binary)

        # 4. 裁剪逻辑
        coords = np.argwhere(mask_binary > 0)
        if len(coords) == 0:
            return {"分割为空": 0}, image_pil
            
        y0, x0 = coords.min(axis=0)
        y1, x1 = coords.max(axis=0)
        cropped_plant_cv = isolated_img[y0:y1, x0:x1]
        cropped_pil = Image.fromarray(cropped_plant_cv)

        # 5. 分类识别 (去掉强硬的 to(TARGET_DTYPE)，让 autocast 智能接管)
        input_tensor = preprocess(cropped_pil).unsqueeze(0).to(DEVICE)
        
        # 加上 autocast 魔法护甲
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            outputs = classifier(input_tensor)
            probabilities = torch.nn.functional.softmax(outputs[0], dim=0)

        top5_prob, top5_catid = torch.topk(probabilities, 5)
        result_dict = {cat_to_name.get(str(top5_catid[i].item() + 1), f"类别 {top5_catid[i].item()}"): top5_prob[i].item() for i in range(5)}

        return result_dict, cropped_pil

    except Exception as e:
        print(f"❌ 运行中报错: {e}")
        return {f"运行错误: {str(e)}": 0}, image_pil
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

# ==========================================
# 3. 搭建 Gradio 界面
# ==========================================
with gr.Blocks() as demo:
    gr.Markdown("<h1 style='text-align: center;'>🌸 校园花草智能分割与识别系统 (SAM 3.1 兼容增强版)</h1>")
    with gr.Row():
        with gr.Column():
            input_image = gr.Image(type="pil", label="1. 上传图片")
            prompt_input = gr.Textbox(value="flower", label="2. 想寻找的物体 (建议输入英文，如 flower, leaf)")
            submit_btn = gr.Button("🚀 智能识别", variant="primary")
        with gr.Column():
            output_crop = gr.Image(type="pil", label="SAM 3.1 智能抠图结果")
            output_label = gr.Label(num_top_classes=5, label="识别结果")

    submit_btn.click(fn=process_pipeline, inputs=[input_image, prompt_input], outputs=[output_label, output_crop])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
