# ============================================================
#  YOLOv11s 训练脚本 —— 船舶目标检测（模型升级 + 增强调优版）
#  替代旧的 YOLOX 自定义训练流程，使用 Ultralytics API
#  针对 RTX 4070 Super 12GB 优化
#  变更: n->s, imgsz 640->960, 新增 MixUp/CutMix/scale/perspective, AdamW, warmup
# ============================================================

import os
import sys

from ultralytics import YOLO

# ======================== 配置区 ========================

# 预训练权重路径（yolo11s 官方权重作为起点，微调至 vessel 场景）
MODEL_PATH = r"E:\DeepSORVF-main\detection_yolox\\model_data\\yolo11s.pt"

# 数据集配置文件（YOLO 格式）
DATA_YAML = r"E:\DeepSORVF-main\detection_yolox\datas\\vessel.yaml"

# ---- 训练超参数 ----
EPOCHS = 400          # 总训练轮数（s 模型更大，适当延长）
IMG_SIZE = 960        # 输入图像尺寸（提升至 960 以检测小/遮挡目标）
BATCH_SIZE = 16       # 批大小（imgsz 增大需对应降低，12GB 显存安全值）
LR0 = 0.01            # 初始学习率
DEVICE = 0            # GPU 编号，CPU 训练用 "cpu"
AMP = True            # 自动混合精度（Ada Lovelace tensor core 提速~2x）
COS_LR = True         # Cosine 退火学习率，收敛更平滑

# ---- 优化器与预热 ----
OPTIMIZER = "AdamW"   # AdamW 收敛更稳定，对遮挡难例的梯度更新更合理
WARMUP_EPOCHS = 5.0   # 预热轮数（配合大分辨率需要更长预热）

# ---- 早停策略 ----
PATIENCE = 50         # val loss 连续 N 轮不降则自动停止（更大模型收敛更慢，给予更多耐心）

# ---- 数据增强 ----
MOSAIC = 1.0          # mosaic 增强概率（1.0 表示开启，模拟遮挡效果好）
MIXUP = 0.15          # 图片混合，提升对部分遮挡目标的鲁棒性
CUTMIX = 0.1          # 区域级混合，模拟局部遮挡
SCALE = 0.9           # 尺度变化（从默认 0.5 提升，模拟远/近距离目标）
PERSPECTIVE = 0.0005  # 微小透视变换
# close_mosaic 按 epoch 总数 10% 自动计算，让模型在最后阶段适应真实分布
CLOSE_MOSAIC = max(10, EPOCHS // 10)

# ---- 保存策略 ----
SAVE = True           # 保存训练权重
SAVE_PERIOD = -1      # 每 N 个 epoch 保存一次（-1 表示仅保存 best + last）
PROJECT = "runs/detect"
NAME = "vessel_train_s"  # 新名称，不覆盖原 n 模型结果

# ============================================================

def main():
    """主训练流程"""
    print(f"[INFO] 加载模型: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)

    print(f"[INFO] 数据集: {DATA_YAML}")
    print(f"[INFO] 训练参数: epochs={EPOCHS}, imgsz={IMG_SIZE}, batch={BATCH_SIZE}, lr0={LR0}")
    print(f"[INFO] 优化器: {OPTIMIZER},  warmup_epochs={WARMUP_EPOCHS}")
    print(f"[INFO] 数据增强: mosaic={MOSAIC}, mixup={MIXUP}, cutmix={CUTMIX}, scale={SCALE}, perspective={PERSPECTIVE}")
    print(f"[INFO] 混合精度: {AMP},  Cosine LR: {COS_LR},  patience={PATIENCE}")
    print(f"[INFO] close_mosaic={CLOSE_MOSAIC}  (epoch={EPOCHS})")
    print(f"[INFO] 设备: {DEVICE}")
    print(f"[INFO] 输出目录: {os.path.join(PROJECT, NAME)}")
    print("-" * 60)

    results = model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        lr0=LR0,
        device=DEVICE,
        amp=AMP,
        cos_lr=COS_LR,
        patience=PATIENCE,
        optimizer=OPTIMIZER,
        warmup_epochs=WARMUP_EPOCHS,
        mosaic=MOSAIC,
        mixup=MIXUP,
        cutmix=CUTMIX,
        scale=SCALE,
        perspective=PERSPECTIVE,
        close_mosaic=CLOSE_MOSAIC,
        save=SAVE,
        save_period=SAVE_PERIOD,
        project=PROJECT,
        name=NAME,
        exist_ok=True,
        pretrained=True,
        verbose=True,
    )

    print("-" * 60)
    print("[DONE] 训练完成！")
    best_path = os.path.join(PROJECT, NAME, "weights", "best.pt")
    last_path = os.path.join(PROJECT, NAME, "weights", "last.pt")
    if os.path.exists(best_path):
        print(f"        最佳模型: {best_path}")
    if os.path.exists(last_path):
        print(f"        最终模型: {last_path}")


if __name__ == "__main__":
    main()