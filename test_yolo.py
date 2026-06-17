"""
YOLOv11 detection test script for FVessel dataset videos.
Usage: D:\Anaconda\envs\yolov8\python.exe test_yolo.py --video <path>
"""
import cv2, time, argparse
from ultralytics import YOLO

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, default="./17.04.30-17.10.30/2025_08_07_17_04_30_17_10_30_b.mp4")
    parser.add_argument("--weights", type=str, default="E:\DeepSORVF-main\\runs\detect\\vessel_train_s\weights\\best.pt")
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--show", action="store_true", default=True, help="Show video with detections")
    parser.add_argument("--no-show", action="store_false", dest="show")
    args = parser.parse_args()

    print(f"Loading model: {args.weights}")
    model = YOLO(args.weights)
    classes = list(model.names.values())
    print(f"Classes: {classes}")

    cap = cv2.VideoCapture(args.video)
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total / video_fps if video_fps > 0 else 0
    print(f"Video: {total} frames, {video_fps:.0f}fps, {duration:.0f}s")

    frame_count = 0
    det_frames = 0
    total_dets = 0
    times = []

    print("\nRunning detection...")
    t_start = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1

        t0 = time.time()
        results = model(frame, conf=args.conf, verbose=False)
        dt = time.time() - t0
        times.append(dt)

        boxes = results[0].boxes
        n = len(boxes) if boxes is not None else 0
        total_dets += n
        if n > 0:
            det_frames += 1

        # Draw boxes
        if boxes is not None:
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{classes[0]} {conf:.2f}", (x1, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        if args.show:
            cv2.imshow("YOLOv11 Test", frame)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
                break

        if frame_count % 200 == 0:
            avg = sum(times[-200:]) / len(times[-200:])
            fps = 1.0 / avg if avg > 0 else 0
            print(f"  Frame {frame_count}/{total} | {n} ships | {avg*1000:.1f}ms ({fps:.0f} fps)")

    t_total = time.time() - t_start
    cap.release()
    cv2.destroyAllWindows()

    avg_time = sum(times) / len(times) if times else 0
    fps_avg = 1.0 / avg_time if avg_time > 0 else 0
    print(f"\n=== Results ===")
    print(f"Frames processed:  {frame_count}")
    print(f"Total detections:  {total_dets}")
    print(f"Frames with ships: {det_frames}/{frame_count} ({100*det_frames/frame_count:.1f}%)")
    print(f"Avg inference:     {avg_time*1000:.1f}ms ({fps_avg:.0f} fps)")
    print(f"Total time:        {t_total:.1f}s")

if __name__ == "__main__":
    main()