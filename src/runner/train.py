# src/runner/train.py

import time

import torch
from torch import nn, GradScaler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from configuration import config
from model.classifier import BertTitleClassifier
from preprocess.dataset import get_dataloader, DataType


# 提前终止训练的工具类（EarlyStopping）
class EarlyStopping:
    def __init__(self, patience=2, path=None):
        """
        初始化早停机制。

        :param patience: 容忍验证集 loss 连续几轮不下降（超过即停止）
        :param path: 模型保存路径
        """
        self.patience = patience  # 允许的“无改进”轮数
        self.counter = 0  # 当前连续“无改进”轮数计数器
        self.best_score = None  # 当前最佳得分（验证 loss 的负数）
        self.early_stop = False  # 是否触发早停
        self.path = path  # 最佳模型保存路径

    def __call__(self, val_loss, model):
        """每轮验证后调用，判断是否早停。"""
        score = -val_loss  # 损失越小越好，取负值用于比较
        if self.best_score is None or score > self.best_score:
            # 当前是最优模型，更新并保存
            self.best_score = score
            self.counter = 0
            self.save_model(model)
        else:
            # 模型未提升，计数器加 1
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

    def save_model(self, model):
        """保存当前模型权重"""
        torch.save(model.state_dict(), self.path)


def run_one_epoch(model, dataloader, device, loss_fn, scaler, optimizer=None, is_train=True):
    """
    执行一次训练轮次（epoch），同时支持训练和验证模式

    :param model: 当前模型
    :param dataloader: 数据加载器（训练或验证数据）
    :param device: 设备（CPU/GPU）
    :param loss_fn: 损失函数
    :param scaler: 梯度缩放器
    :param optimizer: 优化器（训练时需要）
    :param is_train: 是否为训练模式（训练时会进行反向传播和优化）
    :return: 平均损失
    """
    epoch_loss = 0
    model.train() if is_train else model.eval()  # 切换模式（训练或评估）

    # 使用 no_grad 来禁用梯度计算，节省内存和计算
    with torch.set_grad_enabled(is_train):
        for batch in tqdm(dataloader, desc="训练" if is_train else "验证"):
            # 数据移至设备
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)

            # 前向传播
            with torch.autocast(device_type=device.type, dtype=torch.float16):
                outputs = model(input_ids, attention_mask)
                loss = loss_fn(outputs, labels)

            # 如果是训练模式，执行反向传播
            if is_train:
                scaler.scale(loss).backward()  # 反向传播
                scaler.step(optimizer)  # 更新优化器
                scaler.update()  # 更新梯度缩放器
                optimizer.zero_grad()  # 清空梯度
            epoch_loss += loss.item()  # 累积损失

    return epoch_loss / len(dataloader)  # 返回平均损失


def train():
    """
    模型训练主函数：
    - 初始化模型和优化器
    - 执行多轮训练与验证
    - 使用 EarlyStopping 保存最佳模型
    - 支持断点续训
    - 写入 TensorBoard 日志
    """
    # 设置训练设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'设备: {device}')

    # 设置 TensorBoard 日志目录
    log_dir = config.LOGS_DIR / time.strftime("%Y%m%d-%H%M%S")
    writer = SummaryWriter(log_dir=str(log_dir))

    # 初始化模型（不冻结 BERT 参数）
    model = BertTitleClassifier(freeze_bert=False).to(device)

    # 加载训练和验证数据
    train_loader = get_dataloader(DataType.TRAIN)
    valid_loader = get_dataloader(DataType.VALID)

    # 设置损失函数与优化器
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    # 初始化早停机制，指定模型保存位置
    early_stopping = EarlyStopping(
        patience=2,
        path=config.MODELS_DIR / 'model.pt'
    )

    # 初始化梯度缩放器
    scaler = GradScaler()

    start_epoch = 1  # 默认从第 1 轮开始

    checkpoint_path = config.MODELS_DIR / 'checkpoint.pt'
    if checkpoint_path.exists():
        print(f"检测到 {checkpoint_path}，正在恢复断点...")
        checkpoint = torch.load(checkpoint_path, map_location=device)

        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scaler.load_state_dict(checkpoint['scaler_state_dict'])

        early_stopping.best_score = checkpoint.get('early_stopping_best_score', None)
        early_stopping.counter = checkpoint.get('early_stopping_counter', 0)

        start_epoch = checkpoint['epoch'] + 1  # 从下一 epoch 继续
        print(f"从第 {start_epoch} 个 epoch 继续训练")
    else:
        print("未检测到断点，重新开始训练")

    # 训练过程
    for epoch in range(start_epoch, config.EPOCHS + 1):
        print(f'========== Epoch {epoch} ==========')

        # 训练阶段
        train_loss = run_one_epoch(model, train_loader, device, loss_fn, scaler, optimizer, is_train=True)

        # 验证阶段
        valid_loss = run_one_epoch(model, valid_loader, device, loss_fn, scaler, is_train=False)

        # 打印训练与验证信息
        print(f"训练集loss: {train_loss:.4f}")
        print(f"验证集loss: {valid_loss:.4f}")

        # 记录日志
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/valid', valid_loss, epoch)

        # 检查早停条件
        early_stopping(valid_loss, model)
        if early_stopping.early_stop:
            print("早停机制触发，训练终止。")
            break

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scaler_state_dict': scaler.state_dict(),
            'early_stopping_best_score': early_stopping.best_score,
            'early_stopping_counter': early_stopping.counter,
        }
        torch.save(checkpoint, checkpoint_path)

    # 关闭日志记录器
    writer.close()
