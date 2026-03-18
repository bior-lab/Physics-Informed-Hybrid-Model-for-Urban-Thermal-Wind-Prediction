# Physics-Informed Hybrid Model for Urban Thermal–Wind Prediction

本仓库提供了论文 **“Physics-Informed Hybrid Model for High-Resolution Prediction of Urban Thermal–Wind Environments Under Present and Future Climate Scenarios”** 的开源代码实现（CNN 版本）。

- 论文链接（ScienceDirect）：
  https://www.sciencedirect.com/science/article/abs/pii/S2210670726002027?via%3Dihub

---

## 1. 项目目标

该项目用于城市微气候场景下的高分辨率预测，核心任务是：

- 同时预测 **风速（Wind）** 与 **气温（Temperature）**；
- 融合 **静态空间特征**（如位置相关属性）与 **时序特征**（历史风温序列）；
- 支持当前气候与未来情景下的推理分析。

---

## 2. 方法概览（代码对应）

模型位于 `cnn_opensource/cnn_model.py`，主要流程如下：

1. 使用多层 1D CNN 从输入时间窗中提取时序特征；
2. 将 CNN 输出与静态特征进行拼接；
3. 通过全连接层回归未来时段的风速与温度序列。

默认参数（见 `train.py` / `predict.py`）：

- 输入时间窗：24
- 输出预测步长（horizon）：24
- 时序输入变量：2（风速、温度）
- 静态特征维度：10

---

## 3. 仓库结构

```text
.
├── cnn_opensource/
│   ├── cnn_model.py              # CNN 混合模型定义
│   ├── train.py                  # 训练与评估入口
│   ├── test.py                   # 批量推理/情景分析脚本
│   ├── predict.py                # 单样本可视化推理脚本
│   ├── models/
│   │   └── best_model.pth        # 预训练权重（已包含）
│   ├── scaler/
│   │   ├── static_scaler.joblib
│   │   └── ts_scaler.joblib
│   └── shared/
│       ├── data_loader.py
│       └── hyper_param.py
├── requirements.txt
└── README.md
```

---

## 4. 环境配置

建议使用 Python 3.10+（与 PyTorch 2.6.0 配套）。

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> 说明：若你的环境读取 `requirements.txt` 出现编码问题，可先将文件转为 UTF-8 后再安装。

---

## 5. 数据准备

代码中默认读取的数据路径包括：

- 训练脚本：`cnn_opensource/data/processed/`
  - `all_features_v3.npy`
  - `all_series_v3.npy`
- 推理脚本：`cnn_opensource/data/predata/`
  - `2019train_data_wind.csv` ~ `2023train_data_wind.csv`
  - `2019train_data_T2.csv` ~ `2023train_data_T2.csv`

请按上述文件名与目录组织数据，否则脚本会因找不到文件而失败。

---

## 6. 使用方式

### 6.1 训练 + 验证

```bash
python cnn_opensource/train.py
```

训练过程中会：

- 在 `cnn_opensource/runs/` 下记录 TensorBoard 日志；
- 在 `cnn_opensource/models/` 下保存周期性 checkpoint 与 `best_model.pth`。

### 6.2 批量情景预测

```bash
python cnn_opensource/test.py
```

可在脚本中修改 `predict_dict`（例如 2050/2070 温度情景）与 `step_size`，输出 JSON 结果。

### 6.3 单样本预测可视化

```bash
python cnn_opensource/predict.py
```

默认会读取指定年份与样本 ID 并绘制风速、温度的真实值与预测值对比曲线。

---

## 7. 结果解释建议

- 主要指标可参考 MAE / RMSE（训练脚本中已提供）；
- 建议分别评估风速和温度，并对不同年份/情景做对比；
- 对未来情景分析时，请记录输入假设（如年均温度设定），保证结果可复现。

---

## 8. 复现与注意事项

- 请固定随机种子、依赖版本、数据切分方式；
- 若在纯 CPU 环境运行，训练速度会显著下降；
- 当前代码中的数据读取路径与文件命名是强约束，请保持一致。

---

## 9. 引用

如果本仓库对你的研究有帮助，建议引用原论文（以期刊正式出版信息为准）：

- Physics-Informed Hybrid Model for High-Resolution Prediction of Urban Thermal–Wind Environments Under Present and Future Climate Scenarios.
- 链接：
  https://www.sciencedirect.com/science/article/abs/pii/S2210670726002027?via%3Dihub

---

## 10. 许可

本项目使用 `LICENSE` 中声明的开源许可。
