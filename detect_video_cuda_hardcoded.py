from __future__ import annotations

import time
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent

# Hardcoded configuration. Change these paths/values directly when needed.
MODEL_PATH = ROOT / "runs" / "detect" / "runs" / "train" / "tea_disease_yolov8" / "weights" / "best.pt"
VIDEO_PATH = ROOT / "be298553c12a9e0a6bda21d1946804de.mp4"
OUTPUT_PATH = ROOT / "runs" / "video_cuda_detect" / "5443a9f8ab26146b59e935bd14a2b54c_detected.mp4"

DEVICE = "cuda:0"
IMG_SIZE = 640
CONF_THRES = 0.45
IOU_THRES = 0.45
USE_HALF = True
SHOW_WINDOW = True


def check_environment() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file does not exist: {MODEL_PATH}")

    if not VIDEO_PATH.exists():
        raise FileNotFoundError(f"Video file does not exist: {VIDEO_PATH}")

    if DEVICE.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available. Please install CUDA-enabled PyTorch or check the NVIDIA driver.")
        device_index = int(DEVICE.split(":", 1)[1]) if ":" in DEVICE else 0
        print(f"Using CUDA device: {torch.cuda.get_device_name(device_index)}")


def main() -> None:
    check_environment()

    model = YOLO(str(MODEL_PATH))
    model.to(DEVICE)

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {VIDEO_PATH}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(OUTPUT_PATH),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    frame_index = 0
    start_time = time.time()
    last_time = start_time

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            result = model.predict(
                source=frame,
                imgsz=IMG_SIZE,
                conf=CONF_THRES,
                iou=IOU_THRES,
                device=DEVICE,
                half=USE_HALF,
                verbose=False,
            )[0]

            annotated = result.plot()

            now = time.time()
            realtime_fps = 1.0 / max(now - last_time, 1e-6)
            last_time = now

            progress = frame_index + 1
            cv2.putText(
                annotated,
                f"Frame: {progress}/{total_frames}  FPS: {realtime_fps:.1f}  Device: {DEVICE}",
                (20, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            writer.write(annotated)

            if SHOW_WINDOW:
                cv2.imshow("YOLOv8 CUDA Video Detection", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break

            frame_index += 1
            if frame_index % 30 == 0:
                print(f"Processed {frame_index}/{total_frames} frames")
    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    elapsed = time.time() - start_time
    avg_fps = frame_index / elapsed if elapsed > 0 else 0
    print(f"Done. Processed frames: {frame_index}")
    print(f"Average FPS: {avg_fps:.2f}")
    print(f"Output saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
