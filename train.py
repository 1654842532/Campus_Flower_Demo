import torch
import torch.nn as nn
from torchvision import models, datasets, transforms
from torch.utils.data import DataLoader
import os

# ==========================================
# 1. 超参数与配置 (全局变量)
# ==========================================
EPOCHS = 400           # 按你的要求调整为 100 轮
PATIENCE = 15          
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SAVE_PATH = "best_flower_model.pth"

def main():
    print(f"当前使用设备: {DEVICE}")

    # ==========================================
    # 2. 数据增强与加载
    # ==========================================
    train_transforms = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    val_transforms = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 这里 download=True 没关系，因为前面你已经把文件放好了，它会直接跳过下载
    train_dataset = datasets.Flowers102(root='./data', split='train', download=True, transform=train_transforms)
    val_dataset = datasets.Flowers102(root='./data', split='val', download=True, transform=val_transforms)

    # 这里的 num_workers=4 在有了 if __name__ == '__main__': 保护后，在 Windows 上就能正常运行了
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    # ==========================================
    # 3. 模型构建 (ConvNeXt-Tiny)
    # ==========================================
    model = models.convnext_tiny(weights='DEFAULT')
    n_inputs = model.classifier[2].in_features
    model.classifier[2] = nn.Linear(n_inputs, 102) 
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)

    # ==========================================
    # 4. 训练循环与早停机制
    # ==========================================
    best_val_loss = float('inf')
    early_stop_counter = 0

    print("🚀 开始训练...")
    for epoch in range(EPOCHS):
        # --- 训练阶段 ---
        model.train()
        train_loss = 0.0
        train_correct = 0
        total_samples = 0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            train_correct += torch.sum(preds == labels.data)
            total_samples += inputs.size(0)
            
        epoch_train_loss = train_loss / total_samples
        epoch_train_acc = train_correct.double() / total_samples

        # --- 验证阶段 ---
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_samples = 0
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += torch.sum(preds == labels.data)
                val_samples += inputs.size(0)
                
        epoch_val_loss = val_loss / val_samples
        epoch_val_acc = val_correct.double() / val_samples
        
        print(f"Epoch {epoch+1}/{EPOCHS} | "
              f"Train Loss: {epoch_train_loss:.4f} Acc: {epoch_train_acc:.4f} | "
              f"Val Loss: {epoch_val_loss:.4f} Acc: {epoch_val_acc:.4f}")

        # --- 早停机制逻辑 ---
        if epoch_val_loss < best_val_loss:
            print(f"✅ 验证集 Loss 从 {best_val_loss:.4f} 下降到 {epoch_val_loss:.4f}，保存当前最佳模型！")
            best_val_loss = epoch_val_loss
            torch.save(model.state_dict(), SAVE_PATH)
            early_stop_counter = 0 
        else:
            early_stop_counter += 1
            print(f"⚠️ 验证集 Loss 未下降，早停计数: {early_stop_counter}/{PATIENCE}")
            
        if early_stop_counter >= PATIENCE:
            print(f"🛑 连续 {PATIENCE} 轮验证集 Loss 未改善，触发早停机制。训练结束！")
            break

    print(f"🎉 训练完成！最佳模型权重已保存至: {SAVE_PATH}")

# Windows 下多进程的保命符
if __name__ == '__main__':
    main()