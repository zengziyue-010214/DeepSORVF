# -----------------------------------------------------------------------#
#   check_predict.py —— YOLOv11 船舶目标检测测试脚本
#   适配 Ultralytics YOLO，支持单图/视频/摄像头/文件夹/FPS 模式
# -----------------------------------------------------------------------#
import argparse
import os
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# 添加当前目录到 sys.path，确保能导入同目录下的 yolo.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from yolo import YOLO


def draw_boxes_pil(image, detections, class_names):
    """在 PIL Image 上绘制检测框并返回带标注的图像"""
    image = image.copy()
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except Exception:
        font = ImageFont.load_default()

    for (x1, y1, x2, y2, name, score) in detections:
        draw.rectangle([(x1, y1), (x2, y2)], outline="red", width=3)
        label = f"{name} {score:.2f}"
        bbox = draw.textbbox((x1, y1 - 20), label, font=font)
        draw.rectangle(bbox, fill="red")
        draw.text((x1, y1 - 20), label, fill="white", font=font)
    return image


def draw_boxes_cv2(frame, detections):
    """在 OpenCV BGR 帧上绘制检测框（原地修改）"""
    for (x1, y1, x2, y2, name, score) in detections:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{name} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - th - 4), (x1 + tw, y1), (0, 255, 0), -1)
        cv2.putText(frame, label, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return frame


def mode_predict(yolo, args):
    """单张图片预测（交互式）"""
    while True:
        img_path = input("Input image filename (q to quit): ").strip().strip('"')
        if img_path.lower() == "q":
            break
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"Open Error: {e}")
            continue

        detections = yolo.detect_image(image)
        result = draw_boxes_pil(image, detections, yolo.class_names)

        if args.save:
            save_path = args.save if args.save.endswith((".jpg", ".png")) else "output.jpg"
            result.save(save_path)
            print(f"Saved to {save_path}")
        result.show()


def mode_video(yolo, args):
    """视频 / 摄像头检测"""
    cap = cv2.VideoCapture(args.video if args.video != "0" else 0)
    if not cap.isOpened():
        print(f"Error: Cannot open video source: {args.video}")
        return

    out = None
    if args.save:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(args.save, fourcc, args.video_fps, (w, h))

    fps_smooth = 0.0
    while True:
        t1 = time.time()
        ret, frame = cap.read()
        if not ret:
            print("视频读取完毕")
            break

        # 转 RGB -> PIL -> 检测
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        detections = yolo.detect_image(pil_img)

        # 在 BGR 帧上绘制
        frame = draw_boxes_cv2(frame, detections)

        # FPS
        elapsed = time.time() - t1
        fps_smooth = 0.9 * fps_smooth + 0.1 * (1.0 / elapsed) if fps_smooth else 1.0 / elapsed
        cv2.putText(frame, f"FPS: {fps_smooth:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("YOLOv11 Detection", frame)
        if out:
            out.write(frame)

        if cv2.waitKey(1) & 0xFF == 27:  # ESC
            break

    cap.release()
    if out:
        out.release()
    cv2.destroyAllWindows()


def mode_fps(yolo, args):
    """FPS 基准测试"""
    img_path = args.image
    if not os.path.exists(img_path):
        print(f"Error: Image not found: {img_path}")
        return

    image = Image.open(img_path).convert("RGB")
    count = args.test_interval

    # 预热
    for _ in range(10):
        yolo.detect_image(image)

    t0 = time.time()
    for _ in range(count):
        yolo.detect_image(image)
    elapsed = time.time() - t0

    avg_ms = (elapsed / count) * 1000
    fps = count / elapsed
    print(f"Model: {yolo.model_path}")
    print(f"Image: {img_path}  |  size: {image.size}")
    print(f"Iterations: {count}")
    print(f"Total time: {elapsed:.2f}s  |  Avg: {avg_ms:.1f}ms  |  FPS: {fps:.1f}")


def mode_dir_predict(yolo, args):
    """遍历文件夹检测并保存"""
    src_dir = args.dir_in
    dst_dir = args.dir_out

    if not os.path.isdir(src_dir):
        print(f"Error: Input directory not found: {src_dir}")
        return

    os.makedirs(dst_dir, exist_ok=True)
    exts = {".bmp", ".dib", ".png", ".jpg", ".jpeg", ".pbm", ".pgm", ".ppm", ".tif", ".tiff"}
    files = [f for f in os.listdir(src_dir) if os.path.splitext(f)[1].lower() in exts]

    if not files:
        print(f"No image files found in {src_dir}")
        return

    print(f"Processing {len(files)} images from {src_dir} -> {dst_dir}")
    t0 = time.time()
    for i, fname in enumerate(files, 1):
        img_path = os.path.join(src_dir, fname)
        image = Image.open(img_path).convert("RGB")
        detections = yolo.detect_image(image)
        result = draw_boxes_pil(image, detections, yolo.class_names)
        result.save(os.path.join(dst_dir, fname))
        if i % 10 == 0:
            print(f"  [{i}/{len(files)}] {fname}")

    elapsed = time.time() - t0
    print(f"Done. {len(files)} images in {elapsed:.1f}s ({len(files)/elapsed:.1f} img/s)")


def main():
    parser = argparse.ArgumentParser(description="YOLOv11 船舶目标检测测试")
    parser.add_argument("--mode", type=str, default="video",
                        choices=["predict", "video", "fps", "dir_predict"],
                        help="运行模式: predict / video / fps / dir_predict")
    parser.add_argument("--model", type=str, default=None,
                        help="模型权重路径 (默认使用 yolo.py 内置路径)")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="置信度阈值 (default: 0.25)")
    parser.add_argument("--iou", type=float, default=0.5,
                        help="IoU 阈值 (default: 0.5)")

    # video 模式
    parser.add_argument("--video", type=str, default="0",
                        help="视频路径或摄像头编号 (default: 0 即摄像头)")
    parser.add_argument("--video_fps", type=float, default=25.0,
                        help="保存视频的帧率 (default: 25)")

    # fps 模式
    parser.add_argument("--image", type=str, default="input1/1.png",
                        help="FPS 测试用图片路径 (default: input1/1.png)")
    parser.add_argument("--test_interval", type=int, default=100,
                        help="FPS 测试迭代次数 (default: 100)")

    # dir_predict 模式
    parser.add_argument("--dir_in", type=str, default="input1/",
                        help="输入图片文件夹 (default: input1/)")
    parser.add_argument("--dir_out", type=str, default="output/",
                        help="输出图片文件夹 (default: output/)")

    # 通用
    parser.add_argument("--save", type=str, default="",
                        help="保存路径 (predict: 图片, video: 视频)")

    args = parser.parse_args()

    # 构建 YOLO 实例
    kwargs = dict(confidence=args.conf, iou=args.iou)
    if args.model:
        kwargs["model_path"] = args.model
    yolo = YOLO(**kwargs)

    print(f"Mode: {args.mode}  |  Model: {yolo.model_path}")
    print(f"Classes: {yolo.class_names}  |  conf={args.conf}  iou={args.iou}")
    print("-" * 50)

    if args.mode == "predict":
        mode_predict(yolo, args)
    elif args.mode == "video":
        mode_video(yolo, args)
    elif args.mode == "fps":
        mode_fps(yolo, args)
    elif args.mode == "dir_predict":
        mode_dir_predict(yolo, args)


if __name__ == "__main__":
    main()