# Lane Detection Pipeline / 车道线检测管线

[![Python](https://img.shields.io/badge/python-3.8%2B-blue)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/opencv-4.8%2B-green)](https://opencv.org/)
[![Tests](https://img.shields.io/badge/tests-pytest-green)]()

经典计算机视觉车道线检测——滑动窗口多项式拟合 + Kalman 滤波平滑 + 车道偏离预警（LDW）。与 Udacity 自动驾驶纳米学位的 Advanced Lane Finding 项目同源方法论。

Classical CV lane detection pipeline: multi-threshold → perspective transform → sliding window polynomial fit → Kalman smoothing → LDW. Same methodology taught in the Udacity Self-Driving Car Nanodegree and used in early Autoware perception stacks.

---

## 中文简介 / Overview

本项目用纯 OpenCV + NumPy 实现了一条完整的经典 CV 车道线检测管线，涵盖从图像预处理到预警输出的全流程。相比于深度学习方案，这种方法**无需标注数据、无需 GPU、可解释性强**，是理解和入门自动驾驶感知系统的最佳起点。

核心亮点：
- **四通道融合阈值**（HLS S-channel + LAB B-channel + Sobel-x + 梯度幅值），在各种光照和阴影条件下稳健提取车道像素
- **滑动窗口直方图搜索**，对虚线车道和局部遮挡具有天然鲁棒性
- **二次多项式拟合**，捕获弯道曲率的同时避免过拟合
- **Kalman 帧间滤波**，消除检测抖动，README 里"待实现"的 limitation 现已补齐
- **几何指标同步**，Kalman 平滑后的多项式会重新计算拟合曲线、曲率和车辆偏移，避免画面与告警使用旧数据
- **车道几何质量门控**，在 Kalman 更新前拒绝交叉、过窄、过宽或宽度剧烈变化的拟合，并暴露有界置信度与拒绝原因
- **有界时序回退**，短时遮挡或几何拒绝时最多预测 3 帧，置信度逐帧衰减并标记为 `prediction`；超时后停止输出，不无限沿用旧车道
- **可解释跟踪不确定性**，多项式先转换到归一化纵坐标再滤波，协方差投影为车道边界横向标准差（像素）；确定性基准检查 95% 区间覆盖率和遮挡期间的不确定性增长
- **车道偏离预警（LDW）**，基于横向偏移和曲率的实时分级告警
- **完整可视化**：6 面板调试视图（4 通道二值图 + 鸟瞰图 + 滑动窗口），便于调参演示

---

## Pipeline Overview / 管线流程

```
Camera Image → Multi-Threshold → Perspective Transform
    → Sliding Window Search → 2nd-Order Poly Fit
    → Geometry Quality Gate → Kalman Update / Bounded Prediction
    → Curvature + Offset → LDW
```

### 不确定性遮挡基准

固定随机种子的 140 帧随机游走实验包含两段观测缺失。图中上半部分是图像底部车道边界误差与
95% 协方差区间，下半部分是横向标准差；阴影表示无测量、仅预测的时段。默认参数下区间覆盖率
为 **92.9%**、误差 RMSE 为 **0.405 px**，遮挡峰值标准差为 **0.729 px**。这些结果只验证
合成噪声模型的一致性，不替代真实道路数据标定。

![Kalman tracker uncertainty benchmark](docs/assets/uncertainty-benchmark/uncertainty_benchmark.png)

| Stage | Technique | Purpose / 作用 |
|-------|-----------|---------|
| Thresholding | HLS S + LAB B + Sobel-x + Gradient Mag | 四通道融合，多光照下稳健提取黄/白车道像素 |
| Perspective | Trapezoid → Bird's-eye | 透视纠正，保证车道平行可测 |
| Lane Detection | Sliding window histogram search | 逐帧定位左右车道像素 |
| Polynomial Fit | 2nd-order (ax² + bx + c) | 平滑建模车道曲率 |
| Kalman Filter | 1D Kalman × 6 (3 coeffs × 2 sides) | 帧间平滑，消除检测抖动 |
| Metrics | Radius of curvature + lateral offset | 真实物理尺度（米） |
| LDW | Offset + curvature threshold | 三级告警：SAFE / WARN / DANGER |

---

## Quick Start / 快速开始

```bash
pip install -r requirements.txt

# 合成高速公路演示
python demo.py                        # 基本检测
python demo.py --debug                # 完整调试图（6 面板）
python demo.py --multi-frame          # 多帧 Kalman 滤波测试
python demo.py --save                 # 保存输出（无 GUI）
python -m experiments.uncertainty_benchmark  # 协方差覆盖率与遮挡实验

# 处理自己的图片
python lane_detector.py my_road.jpg
python lane_detector.py my_road.jpg --debug

# 处理视频
python lane_detector.py --video dashcam.mp4

# Run tests / 运行测试
pytest tests/ -v
```

---

## Usage Example / 代码示例

```python
from lane_detector import LaneDetector
import cv2

detector = LaneDetector()
img = cv2.cvtColor(cv2.imread("road.jpg"), cv2.COLOR_BGR2RGB)
lanes = detector.detect(img)

if lanes:
    print(f"Left curve: {lanes.left_curvature:.0f}m")
    print(f"Right curve: {lanes.right_curvature:.0f}m")
    print(f"Offset from center: {lanes.vehicle_offset:.2f}m")

    result = detector.draw_lane(img, lanes)
    result = detector.draw_info(result, lanes)
    cv2.imwrite("output.jpg", cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
```

---

## Project Structure / 项目结构

```
├── pipeline/
│   ├── preprocess.py        # Multi-threshold + perspective transform
│   ├── detect.py            # Sliding window lane pixel search + poly fit
│   └── postprocess.py       # Geometry gate + Kalman smoother + LDW assessment
├── lane_detector.py         # Full pipeline orchestrator + debug visualization
├── demo.py                  # Synthetic highway + multi-frame Kalman demo
├── tests/
│   └── test_pipeline.py     # pytest unit tests (20 tests)
├── test_highway.jpg         # Generated synthetic input
├── output_lane_result.jpg   # Annotated output
├── output_lane_debug.jpg    # 6-panel diagnostic view (--debug)
└── requirements.txt
```

---

## Key Design Decisions / 关键设计选择

- **四通道阈值 vs 单通道**：S-channel 提取黄色线、LAB B-channel 在阴影下更稳定、Sobel-x 捕获白色线的垂直特征、梯度幅值补充任意方向强边缘。四通道 OR 组合显著降低漏检率
- **滑动窗口 vs 卷积法**：对虚线车道和局部遮挡更鲁棒——每窗口以检测像素的质心重新居中，不会因中断而丢失车道
- **二次多项式 vs 三次/线性**：二次项捕获弯道柔和弯曲，三次项容易对噪声过拟合
- **Kalman 帧间平滑**：将 3 个多项式系数建模为独立随机游走过程，计算开销极低（6 个 1D Kalman），效果显著
- **同量纲滤波状态**：使用 `u=y/720` 表达二次多项式，使三个状态都描述像素尺度的横向位移；把状态协方差投影到图像底部后，叠加层直接显示 `±N px`，而不是难以解释的系数协方差迹
- **漏检处理**：原始像素不足或几何门控拒绝时，随机游走模型只桥接有限帧；预测结果清除旧像素与窗口信息，避免把上一帧分类证据冒充当前观测。预测状态的 LDW 叠加显示为 `PREDICTED_*`，提醒它不是新测量

---

## LDW: Lane Departure Warning / 车道偏离预警

三级分级告警系统：

| 级别 | 条件 | 含义 |
|------|------|------|
| **SAFE** | \|offset\| < 0.5m | 车辆在车道中心附近 |
| **WARN** | 0.5m ≤ \|offset\| < 1.2m 且曲率正常 | 正在靠近车道线 |
| **DANGER** | \|offset\| ≥ 1.2m | 即将压线或已压线 |

曲率感知：急弯时预警阈值更敏感，因为车辆有更大的偏离惯性。

---

## Limitations / 局限性

- 大雨、大雪、阳光直射下效果下降（传感器层面改进需要）
- 默认假设车道宽度 ≈3.7m 用于偏移标定
- 经典 CV 方法对极端复杂场景（如多车道高速、隧道出口）仍有局限

---

## License

MIT
