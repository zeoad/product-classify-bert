# Product Classify BERT — 智能商品标题分类系统

基于 `bert-base-chinese` 的电商商品标题 **30 类目自动分类系统**，涵盖数据质量审计与清洗、动态 Padding 训练、混合精度加速（AMP）、早停与断点续训、多指标评估、Top-K 置信度推理以及 FastAPI 在线服务部署。

## 核心亮点

- **完整端到端闭环**：通过统一 CLI 入口（`process` / `train` / `evaluate` / `predict` / `serve`）打通数据处理、训练、评估、推理与 Web 部署。
- **数据治理与防泄漏机制**：内置 [scripts/check_data.py](scripts/check_data.py) 数据审计脚本，自动检测表头错位（`valid.txt` 与 `train.txt`/`test.txt` 列序不一致）、`valid == test` 完全重复泄漏、重复标题与标签冲突，并支持去重 + 分层重划分。
- **面向长尾不均衡的训练策略**：
  - 30 类商品数据存在显著长尾分布（最大类与最小类样本比约 **592:1**）；
  - 支持平方根平滑逆频率类别加权损失（`USE_CLASS_WEIGHTS=true`）；
  - 使用 `AdamW`（解耦权重衰减 + 分层学习率）+ Linear Warmup 调度 + 梯度裁剪；
  - 支持按验证集 `Macro-F1` 或 `loss` 早停，以及完整的 Checkpoint 断点续训（含 optimizer / scheduler / scaler 状态）。
- **轻量高效与工程解耦**：
  - 按数据集长度分布（`p99=47`, `max=60`）将默认 `SEQ_LEN` 设为 `64`，结合 **Dynamic Padding** 降低无效计算；
  - 自动选择 GPU `bfloat16` / `float16` 混合精度（CPU 自动回退 FP32）；
  - 推理与服务仅依赖轻量 `id2label.json`，彻底解耦训练数据集磁盘文件。
- **生产级 HTTP API**：基于 FastAPI 提供 `/health`、`/predict`、`/predict/batch` 接口，返回 **Top-K 候选类目与 Softmax 置信度**，并附带 `Dockerfile` 与单元测试。

## 技术原理与能力体现

- **机器学习建模**：多分类任务建模、交叉熵与类别加权、过拟合/正则化、数据泄漏识别与分层采样、Macro/Weighted 指标选型与逐类错误分析。
- **Transformer 与迁移学习**：理解 BERT 双向编码器与自注意力机制，实践 CLS / Mean Pooling、Dropout、冻结编码器（特征提取）与全参数微调两种策略。
- **深度学习训练调优**：AdamW 解耦权重衰减与差分学习率、Linear Warmup、梯度裁剪、FP16/BF16 混合精度与 GradScaler 动态损失缩放、EarlyStopping、Checkpoint 断点续训、TensorBoard 训练曲线分析。
- **工程化落地**：PyTorch Dataset/DataLoader 与自定义 `collate_fn` 动态 Padding、FastAPI 置信度推理接口、Docker 化部署与单元测试。

## 技术架构

```text
原始 TSV 数据 (train / valid / test)
        │
        ▼  [scripts/check_data.py & src/preprocess/process.py]
数据审计 → 表头对齐 → 去重/冲突投票 → 分层重划 → BERT 分词 + 导出 id2label.json
        │
        ▼  [src/preprocess/dataset.py]
Dynamic Padding DataLoader (train shuffle / eval no-shuffle) + 可选类别权重
        │
        ▼  [src/model/classifier.py]
bert-base-chinese (12层 / 768维 / 12头) → CLS/Mean Pooling → Dropout → Linear(30)
        │
        ▼  [src/runner/train.py & evaluate.py]
AMP (BF16/FP16) + AdamW + Warmup + GradClip + EarlyStopping(Macro-F1) + Checkpoint + TensorBoard
        │
        ▼  [src/runner/predict.py & src/web/]
CLI 交互式预测  /  FastAPI 服务 (POST /predict, POST /predict/batch, GET /health)
```

## 目录结构

```text
product-classify-bert/
├── data/
│   ├── raw/                  # 原始 train.txt / valid.txt / test.txt（已 gitignore）
│   └── processed/            # 预处理后的 Arrow 数据集（已 gitignore）
├── pretrained/
│   └── bert-base-chinese/    # 本地预训练权重（已 gitignore）
├── models/                   # 最佳模型权重、checkpoint 与 id2label.json
├── logs/                     # TensorBoard 训练日志
├── scripts/
│   └── check_data.py         # 数据质量与泄漏审计脚本
├── src/
│   ├── configuration/        # 全局配置与环境变量覆盖
│   ├── preprocess/           # 数据清洗、分层切分、动态 Padding DataLoader
│   ├── model/                # BertTitleClassifier 模型定义
│   ├── runner/               # 训练、评估、单条/批量预测
│   ├── web/                  # FastAPI 服务（app / routers / schemas / service）
│   └── main.py               # 统一 CLI 入口
├── tests/
│   └── test_core.py          # 数据处理与 API 路由单元测试
├── Dockerfile
├── requirements.txt
└── README.md
```

## 快速开始

### 1. 安装依赖

```bash
conda create -n product-classify python=3.12 -y
conda activate product-classify
pip install -r requirements.txt
```

### 2. 准备数据与预训练模型

- 将 `train.txt`、`valid.txt`、`test.txt` 放入 `data/raw/`（来源：百度 AI Studio 电商商品标题分类数据集）。
- 将 Hugging Face 的 `bert-base-chinese` 下载并放置到 `pretrained/bert-base-chinese/`。

> 如需使用自定义路径或超参数，可通过环境变量覆盖（如 `PRETRAINED_DIR`、`BATCH_SIZE`、`USE_CLASS_WEIGHTS=true`、`POOLING=mean`）。

### 3. 数据审计与预处理

```bash
# 查看表头、长度分布、类别不均衡及泄漏情况
python scripts/check_data.py

# 执行清洗、去重、分层切分、分词并生成 id2label.json
python src/main.py process
```

### 4. 模型训练与评估

```bash
# 全参数微调训练（默认自动启用混合精度与断点续训）
python src/main.py train

# 可视化训练曲线
tensorboard --logdir logs

# 在测试集上评估并输出分类报告与 eval_metrics.json
python src/main.py evaluate --split test
```

### 5. 预测与部署服务

```bash
# 命令行交互式预测（输出 Top-3 候选与置信度）
python src/main.py predict

# 启动 FastAPI 服务（默认 http://localhost:8000，文档见 /docs）
python src/main.py serve
```

Docker 启动（需挂载 `models/` 与 `pretrained/`）：

```bash
docker build -t product-classify-bert .
docker run -p 8000:8000 -v $(pwd)/models:/app/models -v $(pwd)/pretrained:/app/pretrained product-classify-bert
```

### 6. 运行单元测试

```bash
pytest -v
```

## API 示例

`POST /predict`

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "好奇心钻装纸尿裤L40片9-14kg", "top_k": 3}'
```

响应示例：

```json
{
  "text": "好奇心钻装纸尿裤L40片9-14kg",
  "pred_id": 0,
  "pred_label": "母婴",
  "confidence": 0.9821,
  "top_k": [
    {"pred_id": 0, "pred_label": "母婴", "confidence": 0.9821},
    {"pred_id": 1, "pred_label": "家居", "confidence": 0.0085},
    {"pred_id": 2, "pred_label": "个护", "confidence": 0.0041}
  ]
}
```

> 注：以上 JSON 仅示意接口字段格式，实际预测值与置信度以训练完成的模型输出为准。

## 实验结果（待本地训练完成后填入）

| 模型 / 配置 | Accuracy | Macro-P | Macro-R | Macro-F1 | Weighted-F1 |
| --- | :---: | :---: | :---: | :---: | :---: |
| `bert-base-chinese` (Baseline) | TBD | TBD | TBD | TBD | TBD |
| + 数据去重重划 + AdamW Warmup | TBD | TBD | TBD | TBD | TBD |
| + 类别加权损失 (`USE_CLASS_WEIGHTS=true`) | TBD | TBD | TBD | TBD | TBD |

## 后续优化方向

- 对比 `RoBERTa-wwm-ext` / `MacBERT` 等中文预训练基座与知识蒸馏（TinyBERT / MiniRBT）；
- 引入 Label Smoothing / Focal Loss 进一步提升极小类别召回率；
- 导出 ONNX / INT8 量化模型并结合动态微批处理降低线上推理延迟；
- 扩展至多级类目层级分类与品牌/属性联合抽取。

## License

[MIT](LICENSE)
