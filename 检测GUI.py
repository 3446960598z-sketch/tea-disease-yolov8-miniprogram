from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from detection_core import DEFAULT_MODEL, DEFAULT_OUTPUT, YoloDetector, is_image, is_video

import cv2
from PyQt5.QtCore import QThread, Qt, pyqtSignal
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)


ROOT = Path(__file__).resolve().parent


class DetectWorker(QThread):
    finished = pyqtSignal(dict)
    failed = pyqtSignal(str)
    progress = pyqtSignal(int, int, Path)  # current_index, total, current_file

    def __init__(self, model_path: Path, source_paths: list[Path], output_dir: Path) -> None:
        super().__init__()
        self.model_path = model_path
        self.source_paths = source_paths
        self.output_dir = output_dir

    def run(self) -> None:
        try:
            detector = YoloDetector(self.model_path)
            all_results = []
            total = len(self.source_paths)
            for idx, path in enumerate(self.source_paths, 1):
                self.progress.emit(idx, total, path)
                if is_image(path):
                    result = detector.predict_image_file(path, self.output_dir)
                elif is_video(path):
                    result = detector.predict_video_file(path, self.output_dir)
                else:
                    raise RuntimeError(f"文件类型不支持: {path}")
                all_results.append(result)
            self.finished.emit({"results": all_results})
        except Exception as exc:
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("茶叶病害 YOLOv8 批量检测客户端")
        self.resize(1200, 760)

        self.model_path = DEFAULT_MODEL
        self.source_paths: list[Path] = []
        self.worker: DetectWorker | None = None

        self.model_input = QLineEdit(str(self.model_path))
        self.model_input.setReadOnly(True)

        self.source_input = QLineEdit()
        self.source_input.setReadOnly(True)

        self.input_preview = QLabel("输入预览")
        self.output_preview = QLabel("检测结果")
        for label in (self.input_preview, self.output_preview):
            label.setAlignment(Qt.AlignCenter)
            label.setMinimumSize(480, 360)
            label.setStyleSheet("QLabel { border: 1px solid #c8cdd2; background: #f6f7f9; color: #667085; }")

        self.status_label = QLabel("请选择图片或视频后开始检测")

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["类别ID", "类别名称", "置信度", "x1", "y1", "x2/y2"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)

        self._build_ui()

    def _build_ui(self) -> None:
        choose_model_btn = QPushButton("选择模型")
        choose_model_btn.clicked.connect(self.choose_model)

        choose_image_btn = QPushButton("选择图片")
        choose_image_btn.clicked.connect(self.choose_images)

        choose_video_btn = QPushButton("选择视频")
        choose_video_btn.clicked.connect(self.choose_video)

        detect_btn = QPushButton("开始检测")
        detect_btn.clicked.connect(self.start_detection)
        self.detect_btn = detect_btn

        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("模型："))
        model_row.addWidget(self.model_input)
        model_row.addWidget(choose_model_btn)

        source_row = QHBoxLayout()
        source_row.addWidget(QLabel("文件："))
        source_row.addWidget(self.source_input)
        source_row.addWidget(choose_image_btn)
        source_row.addWidget(choose_video_btn)
        source_row.addWidget(detect_btn)

        preview_row = QHBoxLayout()
        preview_row.addWidget(self.input_preview)
        preview_row.addWidget(self.output_preview)

        layout = QVBoxLayout()
        layout.addLayout(model_row)
        layout.addLayout(source_row)
        layout.addLayout(preview_row)
        layout.addWidget(self.status_label)
        layout.addWidget(self.table)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

    def choose_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择模型", str(ROOT), "PyTorch Model (*.pt)")
        if path:
            self.model_path = Path(path)
            self.model_input.setText(path)

    def choose_images(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "选择图片",
            str(ROOT),
            "Images (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff)",
        )
        if paths:
            self.source_paths = [Path(p) for p in paths]
            self.source_input.setText("; ".join(paths))
            self.status_label.setText(f"已选择 {len(paths)} 张图片")
            self.show_image(self.input_preview, self.source_paths[0])
            self.output_preview.setText("检测结果")
            self.clear_table()

    def choose_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择视频",
            str(ROOT),
            "Videos (*.mp4 *.avi *.mov *.mkv *.wmv *.flv)",
        )
        if path:
            self.source_paths = [Path(path)]
            self.source_input.setText(path)
            self.status_label.setText("已选择视频")
            self.show_video_first_frame(self.input_preview, self.source_paths[0])
            self.output_preview.setText("检测完成后保存视频文件")
            self.clear_table()

    def start_detection(self) -> None:
        if not self.source_paths:
            QMessageBox.warning(self, "提示", "请先选择图片或视频")
            return

        self.detect_btn.setEnabled(False)
        self.status_label.setText("正在加载模型并检测，请稍候...")
        self.clear_table()

        self.worker = DetectWorker(Path(self.model_input.text()), self.source_paths, DEFAULT_OUTPUT)
        self.worker.progress.connect(self.on_detection_progress)
        self.worker.finished.connect(self.on_detection_finished)
        self.worker.failed.connect(self.on_detection_failed)
        self.worker.start()

    def on_detection_progress(self, idx: int, total: int, path: Path) -> None:
        self.status_label.setText(f"正在检测 {idx}/{total}: {path.name}")
        self.show_image(self.input_preview, path)

    def on_detection_finished(self, data: dict) -> None:
        self.detect_btn.setEnabled(True)
        all_results = data["results"]
        # 显示最后一张图片结果
        last_result = all_results[-1]
        output_path = Path(last_result["output"])
        if last_result["type"] == "image":
            self.show_image(self.output_preview, output_path)
            self.fill_table(last_result["detections"])
        else:
            self.show_video_first_frame(self.output_preview, output_path)
            self.fill_table(last_result.get("first_frame_detections", []))
        self.status_label.setText(f"批量检测完成，共 {len(all_results)} 个文件，结果保存到 {DEFAULT_OUTPUT}")

    def on_detection_failed(self, message: str) -> None:
        self.detect_btn.setEnabled(True)
        self.status_label.setText("检测失败")
        QMessageBox.critical(self, "错误", message)

    def show_image(self, label: QLabel, path: Path) -> None:
        pixmap = QPixmap(str(path))
        if pixmap.isNull():
            label.setText("图片读取失败")
            return
        label.setPixmap(pixmap.scaled(label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def show_video_first_frame(self, label: QLabel, path: Path) -> None:
        cap = cv2.VideoCapture(str(path))
        ok, frame = cap.read()
        cap.release()

        if not ok:
            label.setText("视频读取失败")
            return

        temp_path = DEFAULT_OUTPUT / "preview.jpg"
        temp_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(temp_path), frame)
        self.show_image(label, temp_path)

    def fill_table(self, detections: list[dict]) -> None:
        self.table.setRowCount(len(detections))
        for row, item in enumerate(detections):
            values = [
                item["class_id"],
                item["class_name"],
                f"{item['confidence']:.3f}",
                item["x1"],
                item["y1"],
                f"{item['x2']}, {item['y2']}",
            ]
            for col, value in enumerate(values):
                table_item = QTableWidgetItem(str(value))
                table_item.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(row, col, table_item)

    def clear_table(self) -> None:
        self.table.setRowCount(0)


def main() -> None:
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()