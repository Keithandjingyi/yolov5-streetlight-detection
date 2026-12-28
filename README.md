# YOLOv5 路灯亮灭检测训练教程

以路灯亮灭识别为例，分享如何用 YOLOv5s 训练一个自定义目标检测模型。内容覆盖视频抽帧、标注检查、迁移学习、验证和逐帧统计。换成自己的类别与数据，也可以用这套流程练习其他检测任务。

**仓库只提供代码和训练方法。** 不含实拍素材、业务标注或模型权重。没有数据集也可以先用脚本生成 20 张合成图，验证整个流程。

[快速体验](#快速体验) · [训练自己的数据](#训练自己的数据) · [如何读结果](#如何读结果) · [训练笔记](docs/training-notes.md) · [来源与许可](NOTICE.md)

## 任务与流程

每盏可判断状态的路灯标一个目标框。`0` 表示亮灯 `on`，`1` 表示灭灯 `off`。模型同时预测位置和视觉状态。判断设备是否故障，还需考虑亮灯计划、遮挡、曝光及连续多帧结果。

```mermaid
flowchart LR
    A[按视频或路段划分] --> B[抽帧与标注]
    B --> C[检查标签]
    C --> D[YOLOv5s 训练]
    D --> E[验证与选权重]
    E --> F[推理与逐帧统计]
```

## 快速体验

### 1. 环境准备

解压后进入含有 `train.py` 的仓库根目录。推荐使用独立 Python 3.10 或 3.11 环境。下面是 CPU 示例，GPU 用户请先按 [PyTorch 官方指南](https://pytorch.org/get-started/locally/) 安装匹配的 torch 和 torchvision，再安装其余依赖。

```bash
python -m venv .venv
```

在 Windows PowerShell 中执行 `.\.venv\Scripts\Activate.ps1`。在 macOS 或 Linux 中执行 `source .venv/bin/activate`。

```bash
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

旧版 YOLOv5 检查点包含 Python 模型对象。只使用自己训练或上游官方提供的可信权重和配置。这个教学版默认将实验记录写在本地。

### 2. 生成样本并训练一轮

```bash
python tools/make_demo.py
python tools/check_dataset.py --data data/demo.yaml
python train.py --scratch --data data/demo.yaml --epochs 1 --batch-size 4 --imgsz 256 --workers 0 --device cpu --name demo --noautoanchor --noplots
```

脚本使用几何图形绘制路灯，在 `datasets/demo/` 生成 16 张训练图和 4 张验证图，每张图各有一个亮灯和灭灯框。已有样本时直接从检查步骤继续。`--scratch` 使用随机初始化，无需下载权重。

### 3. 验证并推理

```bash
python val.py --data data/demo.yaml --weights runs/train/demo/weights/best.pt --imgsz 256 --workers 0 --device cpu --name demo
python detect.py --source datasets/demo/images/val --weights runs/train/demo/weights/best.pt --data data/demo.yaml --imgsz 256 --device cpu --name demo
```

第一次运行后，查看 `runs/train/demo/results.csv`、`runs/train/demo/weights/best.pt` 和 `runs/detect/demo/detections.csv`。一轮合成训练只用来检查流程，默认阈值下可能没有检测框。重复训练会生成 `demo2` 等新目录，验证时请改用对应路径。

## 训练自己的数据

### 1. 先划分来源，再抽帧

只使用有权使用的素材。将不同路段、拍摄日期或视频分别分配给训练集和验证集。不要把同一段视频的相邻帧随机分到两边。正式评估另留一组独立测试数据。

下面两条命令使用示例路径，需换成自己的本地文件。不同视频使用不同的前缀和输出目录。每隔 90 帧保存一张图，在 30 FPS 下约为每 3 秒一张。

```bash
python tools/extract_frames.py --source videos/road_a.mp4 --output datasets/streetlight/images/train/road_a --prefix road_a --every 90
python tools/extract_frames.py --source videos/road_b.mp4 --output datasets/streetlight/images/val/road_b --prefix road_b --every 90
```

### 2. 标注并检查

用 LabelImg 等标注工具选择 YOLO 格式。统一目标框范围、遮挡处理和亮灭判定规则。标签文件与图像同名，图片和标签的子目录保持一致。

```text
datasets/streetlight/
├── images/
│   ├── train/road_a/road_a_000000.jpg
│   └── val/road_b/road_b_000000.jpg
└── labels/
    ├── train/road_a/road_a_000000.txt
    └── val/road_b/road_b_000000.txt
```

每行依次填写类别编号、框中心 x、框中心 y、宽度、高度。后四项按图像宽高归一化。下面是手写的格式示例。

```text
0 0.250000 0.500000 0.100000 0.600000
1 0.750000 0.500000 0.100000 0.600000
```

[数据配置](data/streetlight.yaml) 的 `path` 相对仓库根目录解析。类别名使用引号，避免 YAML 把 `on` 和 `off` 解析为布尔值。

```yaml
path: datasets/streetlight
train: images/train
val: images/val
nc: 2
names: ['on', 'off']
```

```bash
python tools/check_dataset.py --data data/streetlight.yaml --check-groups
```

检查器会报告缺失或空标签、越界框、非法类别、跨集合相同图片等问题。`--check-groups` 根据 `视频前缀_帧号` 检查同源视频。如果确认空标签对应真正的背景图，可加 `--allow-background`。最后还需抽查图片，检查漏标和错标。

### 3. 用预训练权重微调

从 [Ultralytics YOLOv5 v7.0 Releases](https://github.com/ultralytics/yolov5/releases/tag/v7.0) 获取官方 `yolov5s.pt`，放到仓库根目录。设定以下参数作为起点，再按数据量、显存和验证结果调整。

```bash
python train.py --data data/streetlight.yaml --weights yolov5s.pt --epochs 100 --batch-size 4 --imgsz 640 --optimizer SGD --workers 0 --name streetlight
```

| 参数 | 起点 | 调整思路 |
| --- | --- | --- |
| `--imgsz` | 640 | 远处灯头过小时可尝试更大尺寸，同时比较显存与速度 |
| `--batch-size` | 4 | 按显存调整，单 GPU 可试 `-1` 自动估算 |
| `--epochs` | 100 | 观察验证曲线和过拟合情况 |
| `--workers` | 0 | 先保证能启动，再按数据加载速度增加 |
| `--optimizer` | SGD | 默认启用预热和线性学习率衰减 |

[默认超参数](data/hyps/hyp.scratch-low.yaml) 包括 Mosaic、翻转、平移、缩放和 HSV 扰动。亮灭判定对亮度敏感，请抽查增强后的样本。

### 4. 验证与检测

```bash
python val.py --data data/streetlight.yaml --weights runs/train/streetlight/weights/best.pt --imgsz 640 --workers 0 --verbose
python detect.py --weights runs/train/streetlight/weights/best.pt --source datasets/streetlight/images/val/road_b --conf-thres 0.25 --iou-thres 0.45 --name streetlight
```

`--source` 可以换成单张图片、图片目录或有权处理的本地视频。检测框上显示的 X、Y 是画面归一化中心坐标。加 `--save-txt --save-conf` 可以保存每个目标的坐标和置信度。

## 如何读结果

- `runs/train/streetlight/results.csv` 逐轮记录损失和验证指标。`best.pt` 由 `0.1 × mAP@0.5 + 0.9 × mAP@0.5:0.95` 选择，`last.pt` 对应最后一轮。
- `runs/detect/streetlight/detections.csv` 按输入文件和帧记录亮灭数量及两类平均置信度，某类没有检测框时其均值记为 0。逐帧相加会重复计算同一盏灯。
- 做其他类别时，更改数据 YAML 和标注编号即可重新训练。推理统计专门识别 `on` 和 `off`，迁移到其他任务时请同步修改 [detect.py](detect.py) 中的计数逻辑。

进一步阅读 [训练笔记](docs/training-notes.md)，了解网络架构、损失函数、指标含义和常见误区。

## 来源与许可

基于 [Ultralytics YOLOv5 v7.0](https://github.com/ultralytics/yolov5/tree/v7.0) 整理。源码遵循 [GNU GPL v3](LICENSE)。本教学版的修改和发布范围见 [NOTICE.md](NOTICE.md)，本地测试范围见 [验证说明](docs/verification.md)。
