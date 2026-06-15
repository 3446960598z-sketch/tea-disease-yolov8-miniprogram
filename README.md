# 基于 YOLOv8 的茶叶病害识别微信小程序

这是一个面向茶叶病害识别场景的 YOLOv8 项目，包含微信小程序端、Python 检测服务、ONNX/Cloud Run 部署版本、Web 前端演示和桌面检测客户端。用户可以在小程序中上传茶叶图片或视频，由后端模型完成病害检测并返回识别结果。

## 功能概览

- 微信小程序上传图片/视频并请求检测接口。
- Python Flask/FastAPI 风格检测服务封装 YOLO 推理能力。
- ONNX Runtime 服务端版本，便于轻量部署。
- Cloud Run / Docker 部署目录，便于云端发布。
- PyQt5 桌面检测客户端，支持本地选择图片或视频检测。
- 训练、推理、实时检测、视频检测等脚本。

## 目录结构

```text
tea-disease-yolov8-miniprogram/
├── wechat_miniprogram/       # 微信小程序前端
├── yolo_onnx_server/         # ONNX Runtime 检测服务
├── yolo_cloud_server/        # 云端 YOLO 检测服务
├── cloudrun_yolo/            # Cloud Run 部署包
├── yolo_web_frontend/        # Web 演示前端
├── yolo_onnx_server_0.0.2/   # ONNX 服务版本归档
├── detection_core.py         # 通用检测核心
├── server_api.py             # 本地检测 API 服务
├── pyqt5_detect_client.py    # 桌面客户端
├── train_yolov8.py           # YOLOv8 训练脚本
└── train_yolo26_merged_tea.py
```

## 快速运行

### 1. 安装依赖

建议使用虚拟环境：

```bash
python -m venv .venv
.venv\Scripts\activate
pip install flask ultralytics opencv-python pillow pyqt5
```

如果使用 ONNX 服务：

```bash
cd yolo_onnx_server
pip install -r requirements.txt
```

### 2. 启动本地检测服务

```bash
python server_api.py
```

默认服务地址：

```text
http://127.0.0.1:5000
```

小程序会调用检测接口上传图片或视频。真机调试时不能使用 `127.0.0.1`，需要将小程序中的服务地址改为电脑局域网 IP，例如：

```text
http://10.40.93.44:5000
```

### 3. 导入微信小程序

1. 打开微信开发者工具。
2. 选择“导入项目”。
3. 项目目录选择 `wechat_miniprogram/`。
4. AppID 使用测试号或自己的 AppID。
5. 如果本地调试 HTTP 服务，开发者工具中可勾选“不校验合法域名、web-view、TLS 版本以及 HTTPS 证书”。

### 4. 桌面客户端

```bash
python pyqt5_detect_client.py
```

客户端支持选择图片或视频进行检测，结果默认保存到本地输出目录。

## 模型说明

仓库保留了服务端运行所需的轻量模型文件，例如：

- `yolo_cloud_server/models/best.pt`
- `cloudrun_yolo/best.pt`
- `yolo_onnx_server/models/best.onnx`

训练过程中的中间权重、实验输出、检测结果视频和缓存文件未纳入仓库。若需要复现实验训练，可根据训练脚本自行准备数据集和权重。

## 常用脚本

```bash
python train_yolov8.py
python train_yolo26_merged_tea.py
python infer_yolov8_complete.py
python detect_video_cuda_hardcoded.py
python realtime_cuda_detect.py
```

## 部署说明

- `yolo_onnx_server/`：适合使用 ONNX Runtime 进行 CPU 推理部署。
- `yolo_cloud_server/`：封装了云端 API 服务和 Dockerfile。
- `cloudrun_yolo/`：面向 Google Cloud Run 等容器平台的部署包。
- `yolo_web_frontend/`：浏览器端上传演示页面。

## 注意事项

- 训练数据集、运行结果和大体积视频不提交到仓库。
- 真机调试需要保证手机和电脑在同一局域网，并放行本地服务端口。
- 如果部署到公网，建议使用 HTTPS，并在微信公众平台配置合法 request 域名。
