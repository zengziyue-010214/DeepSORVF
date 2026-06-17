# YOLOv11 船舶目标检测

基于 Ultralytics YOLOv11 的内河船舶目标检测模块，替代旧的 YOLOX 自定义训练流程。

## 目录结构

```
detection_yolox/
├── yolo.py              # YOLO 模型封装类
├── train.py             # 训练脚本
├── check predict.py     # 推理测试脚本（支持单图/视频/摄像头/FPS/文件夹）
├── model_data/          # 模型权重 & 类别文件
├── datas/               # 训练数据集 (YOLO 格式)
├── data2/               # 小规模测试数据集 (YOLO 格式)
├── LICENSE              # 开源协议
└── README.md
```

## 环境

核心依赖：`ultralytics`, `torch`, `opencv-python`, `Pillow`

## 训练

1. 数据集按 YOLO 格式放置于 `datas/`，并配置 `datas/vessel.yaml`
2. 编辑 `train.py` 中的训练参数（模型、分辨率、epoch 等）
3. 运行：
   ```bash
   python train.py
   ```

## 推理测试

使用 `check predict.py`，四种模式：

```bash
# 单张图片交互式预测
python "check predict.py" --mode predict

# 视频检测（摄像头）
python "check predict.py" --mode video --video 0

# 视频检测（文件）并保存结果
python "check predict.py" --mode video --video path/to/video.mp4 --save output.mp4

# FPS 基准测试
python "check predict.py" --mode fps --image path/to/img.png --test_interval 100

# 文件夹批量检测
python "check predict.py" --mode dir_predict --dir_in input/ --dir_out output/
```

可选参数：
- `--model` : 指定模型权重路径（默认使用 yolo.py 内置路径）
- `--conf` : 置信度阈值（默认 0.25）
- `--iou` : IoU 阈值（默认 0.5）

## 模型封装

`yolo.py` 提供 `YOLO` 类，`detect_image(image)` 方法接收 PIL Image，返回检测列表：
```python
[(x1, y1, x2, y2, class_name, confidence_score), ...]
```

主流水线通过 `utils/VIS_utils.py` 调用此接口。