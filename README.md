# 智品：电商商品标题智能分类系统

根据商品标题自动预测所属类目（共 30 类），用于辅助商家发布商品。基于 `bert-base-chinese` 迁移学习，覆盖数据预处理、模型训练（早停 / 混合精度 / 断点续训）、评估、预测与 FastAPI 服务部署。

## 项目结构

```text
智品电商商品标题智能分类系统/
├── 数据集/                       # train.txt / valid.txt / test.txt 原始数据
├── 模型/                         # bert-base-chinese 预训练权重
├── 混合精度/                     # 混合精度学习资料
├── data/processed/               # 预处理后的数据集（运行 process 生成）
├── models/                       # 训练保存的 model.pt / checkpoint.pt
├── logs/                         # TensorBoard 日志
├── src/
│   ├── configuration/config.py   # 路径与超参数配置
│   ├── preprocess/               # process.py 预处理、dataset.py 加载
│   ├── model/classifier.py       # BERT + 线性分类头
│   ├── runner/                   # train.py / evaluate.py / predict.py
│   ├── web/                      # FastAPI 服务（app / routers / schemas / service）
│   └── main.py                   # 统一 CLI 入口
└── requirements.txt
```

## 快速开始

```bash
conda create -n product-classify python=3.12 -y
conda activate product-classify
pip install -r requirements.txt
```

在 `src` 目录下执行：

```bash
python main.py process    # 数据预处理，生成 data/processed
python main.py train      # 训练模型（混合精度 + 早停 + 断点续训）
python main.py evaluate   # 测试集评估（Accuracy / P / R / F1）
python main.py predict    # 命令行交互式预测
python main.py serve      # 启动 FastAPI 服务，文档：http://localhost:8000/docs
```

## 预测接口

`POST /predict`

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "好奇心钻装纸尿裤L40片9-14kg"}'
```

响应：

```json
{"text": "好奇心钻装纸尿裤L40片9-14kg", "pred_id": 0, "pred_label": "母婴"}
```


