from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "runs" / "detect" / "runs" / "train" / "tea_disease_yolov8" / "weights" / "best.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Realtime YOLOv8 video detection with CUDA.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to YOLOv8 .pt model.")
    parser.add_argument("--source", default="0", help="Camera id or video file path.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IOU threshold.")
    parser.add_argument("--device", default="cuda:0", help="CUDA device, e.g. cuda:0.")
    parser.add_argument("--save", action="store_true", help="Save annotated video.")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "realtime_cuda" / "result.mp4")
    return parser.parse_args()


def open_source(source: str) -> cv2.VideoCapture:
    if source.isdigit():
        return cv2.VideoCapture(int(source))
    return cv2.VideoCapture(source)


def require_cuda(device: str) -> None:
    if not device.startswith("cuda"):
        return

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. Please check NVIDIA driver, CUDA PyTorch installation, "
            "or run with --device cpu."
        )

    index = 0
    if ":" in device:
        index = int(device.split(":", 1)[1])
    print(f"Using CUDA device {index}: {torch.cuda.get_device_name(index)}")


def main() -> None:
    args = parse_args()
    model_path = args.model.resolve()

    if not model_path.exists():
        raise FileNotFoundError(f"Model file does not exist: {model_path}")

    require_cuda(args.device)

    model = YOLO(str(model_path))
    model.to(args.device)

    cap = open_source(str(args.source))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open source: {args.source}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if args.save:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(args.output),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )

    prev_time = time.time()
    window_name = "YOLOv8 CUDA Realtime Detection"

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            results = model.predict(
                source=frame,
                imgsz=args.imgsz,
                conf=args.conf,
                iou=args.iou,
                device=args.device,
                half=True,
                verbose=False,
            )

            annotated = results[0].plot()

            now = time.time()
            current_fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            cv2.putText(
                annotated,
                f"FPS: {current_fps:.1f} | Device: {args.device}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            if writer is not None:
                writer.write(annotated)

            cv2.imshow(window_name, annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
