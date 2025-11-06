#!/usr/bin/env python3
"""
Example training script for Color-Aware YOLO11 model.

This script demonstrates how to train the color-aware YOLO11 model
on your dataset with all augmentations disabled (as in the original request).
"""

from ultralytics import YOLO
import os

# Configuration
HOME = "/content/drive/MyDrive/Seg-Outputs/yolo/20"  # 修改为你的输出目录
dataset_location = "/content/drive/MyDrive/AITO/20-yolo-resize-pad"  # 修改为你的数据集路径

# Create output directory if it doesn't exist
# os.makedirs(HOME, exist_ok=True)
# os.chdir(HOME)

# Load the Color-Aware YOLO11 model
# 使用颜色感知增强的YOLO11l-seg模型
print("Loading Color-Aware YOLO11l-seg model...")
model = YOLO('ultralytics/cfg/models/11/yolo11l-seg-coloraware.yaml')

# Alternative: Load from pretrained weights (if available)
# model = YOLO('yolo11l-seg.pt')  # 如果想从预训练权重开始

print(f"Model loaded. Task: {model.task}")

# Train the model
print("Starting training...")
results = model.train(
    task='segment',
    data=f'{dataset_location}/dataset.yaml',
    epochs=10,  # 可以根据需要调整训练轮数
    imgsz=640,
    plots=True,

    # 完全关闭所有增强 (与原始代码保持一致)
    # Disable all augmentations to test pure model performance
    augment=False,
    mosaic=0.0,
    fliplr=0.0,
    flipud=0.0,
    scale=0.0,
    translate=0.0,
    degrees=0.0,
    shear=0.0,
    perspective=0.0,
    hsv_h=0.0,
    hsv_s=0.0,
    hsv_v=0.0,
    mixup=0.0,
    copy_paste=0.0,
    erasing=0.0,
    auto_augment=None,

    # Additional recommended settings for color-aware model
    # 颜色感知模型的额外建议设置
    batch=16,  # 根据GPU内存调整
    device=0,  # GPU设备ID，如果有多个GPU可以使用 [0,1,2,3]
    workers=8,  # 数据加载的工作进程数
    patience=50,  # Early stopping patience
    save=True,
    save_period=-1,  # 每隔多少epoch保存一次checkpoint，-1表示只保存最后和最佳
    cache=False,  # 是否缓存图像到内存
    optimizer='AdamW',  # 优化器选择: SGD, Adam, AdamW, NAdam, RAdam, RMSProp
    lr0=0.01,  # 初始学习率
    lrf=0.01,  # 最终学习率 (lr0 * lrf)
    momentum=0.937,  # SGD momentum/Adam beta1
    weight_decay=0.0005,  # 权重衰减
    warmup_epochs=3.0,  # 预热轮数
    warmup_momentum=0.8,  # 预热初始momentum
    warmup_bias_lr=0.1,  # 预热初始偏置学习率
    box=7.5,  # box loss gain
    cls=0.5,  # cls loss gain
    dfl=1.5,  # dfl loss gain

    # Validation settings
    val=True,
    plots=True,
    save_json=False,  # 保存结果为JSON
    save_hybrid=False,  # 保存hybrid版本的label（用于自动标注）
)

print("Training completed!")
print(f"Results saved to: {results.save_dir}")

# Print results summary
print("\n" + "="*60)
print("Training Summary")
print("="*60)
if hasattr(results, 'results_dict'):
    for key, value in results.results_dict.items():
        print(f"{key}: {value}")

print("\n最佳模型保存在: ", results.save_dir / 'weights' / 'best.pt')
print("最后模型保存在: ", results.save_dir / 'weights' / 'last.pt')

# Optional: Run validation on the best model
print("\n运行验证...")
metrics = model.val()
print(f"mAP50: {metrics.seg.map50}")
print(f"mAP50-95: {metrics.seg.map}")

# Optional: Test inference
# print("\n运行推理测试...")
# results = model.predict(
#     source=f'{dataset_location}/test/images',  # 测试图像路径
#     save=True,
#     save_txt=True,
#     save_conf=True,
#     conf=0.25,  # 置信度阈值
#     iou=0.7,  # NMS IOU阈值
# )
# print("推理完成！")
