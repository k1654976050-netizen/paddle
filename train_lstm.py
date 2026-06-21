#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
BiLSTM + Multi-Scale CNN 文本分类模型
数据集：THUCNews_split_2000（14类中文新闻分类）
使用飞桨官方评估 API (paddle.metric.Accuracy)
"""

import os
import sys
import random
import numpy as np
from collections import Counter

import paddle
import paddle.nn as nn
import paddle.nn.functional as F
from paddle.io import Dataset, DataLoader
from paddle.metric import Accuracy
from paddle.optimizer import Adam

# ============ 参数配置 ============
EMBED_DIM = 300
NUM_FILTERS = 100
KERNEL_SIZES = [3, 4, 5]
DROPOUT = 0.4
MAX_SEQ_LEN = 128
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
EPOCHS = 2
NUM_CLASSES = 14
LSTM_HIDDEN = 128

# 路径
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "THUCNews_split_2000")
TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR = os.path.join(DATA_DIR, "test")
MODEL_SAVE_PATH = os.path.join(BASE_DIR, "lstm_model.pdparams")

# 随机种子
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
paddle.seed(SEED)

# 设备
device = paddle.get_device()
paddle.set_device(device)
print(f"Using device: {device}")


# ============ 数据加载 ============
def load_data(data_dir):
    """从目录加载数据，每类一个子目录，每个文件是文本"""
    texts = []
    labels = []
    class_names = sorted(os.listdir(data_dir))
    class_to_idx = {name: i for i, name in enumerate(class_names)}

    for class_name in class_names:
        class_dir = os.path.join(data_dir, class_name)
        if not os.path.isdir(class_dir):
            continue
        for filename in os.listdir(class_dir):
            filepath = os.path.join(class_dir, filename)
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    text = f.read().strip()
                if text:
                    texts.append(text)
                    labels.append(class_to_idx[class_name])
            except Exception:
                continue

    return texts, labels, class_names


def build_vocab(texts, min_freq=1):
    """构建字符级词汇表"""
    counter = Counter()
    for text in texts:
        counter.update(text)

    # 过滤低频字符
    vocab_chars = [ch for ch, cnt in counter.items() if cnt >= min_freq]
    vocab_chars = sorted(vocab_chars)

    # 特殊标记
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for i, ch in enumerate(vocab_chars, start=2):
        vocab[ch] = i

    return vocab


def text_to_ids(text, vocab, max_len=MAX_SEQ_LEN):
    """文本转ID序列并填充/截断"""
    ids = [vocab.get(ch, vocab["<UNK>"]) for ch in text[:max_len]]
    if len(ids) < max_len:
        ids += [vocab["<PAD>"]] * (max_len - len(ids))
    return ids


class THUCNewsDataset(Dataset):
    """THUCNews 数据集"""

    def __init__(self, texts, labels, vocab):
        super().__init__()
        self.data = []
        for text, label in zip(texts, labels):
            ids = text_to_ids(text, vocab)
            self.data.append((ids, label))

    def __getitem__(self, idx):
        ids, label = self.data[idx]
        return (
            paddle.to_tensor(ids, dtype="int64"),
            paddle.to_tensor(label, dtype="int64"),
        )

    def __len__(self):
        return len(self.data)


# ============ 模型定义 ============
class BiLSTM_CNN(nn.Layer):
    """BiLSTM + Multi-Scale CNN 文本分类模型"""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = EMBED_DIM,
        num_filters: int = NUM_FILTERS,
        kernel_sizes: list = KERNEL_SIZES,
        lstm_hidden: int = LSTM_HIDDEN,
        dropout: float = DROPOUT,
        num_classes: int = NUM_CLASSES,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(
            vocab_size,
            embed_dim,
            padding_idx=pad_idx,
        )
        self.lstm = nn.LSTM(
            embed_dim,
            lstm_hidden,
            direction="bidirectional",
            dropout=0.0,
        )
        # 多尺度卷积
        self.convs = nn.LayerList()
        for k in kernel_sizes:
            self.convs.append(
                nn.Conv1D(
                    in_channels=lstm_hidden * 2,  # bidirectional
                    out_channels=num_filters,
                    kernel_size=k,
                    padding="same",
                )
            )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x):
        # x: (batch, seq_len)
        embed = self.embedding(x)  # (batch, seq_len, embed_dim)

        # BiLSTM
        lstm_out, _ = self.lstm(embed)  # (batch, seq_len, lstm_hidden*2)

        # 转置为 (batch, channels, seq_len) 以适应 Conv1D
        lstm_out = paddle.transpose(lstm_out, [0, 2, 1])  # (batch, 256, seq_len)

        # 多尺度卷积 + GlobalMaxPool
        conv_outputs = []
        for conv in self.convs:
            conv_out = F.relu(conv(lstm_out))  # (batch, num_filters, seq_len)
            pooled = F.max_pool1d(
                conv_out,
                kernel_size=conv_out.shape[-1],
            )  # (batch, num_filters, 1)
            pooled = pooled.squeeze(-1)  # (batch, num_filters)
            conv_outputs.append(pooled)

        # 拼接
        cat = paddle.concat(conv_outputs, axis=1)  # (batch, num_filters * 3)
        cat = self.dropout(cat)
        logits = self.fc(cat)  # (batch, num_classes)

        return logits


# ============ 训练与评估 ============
def train_epoch(model, dataloader, optimizer, criterion, metric):
    """训练一个 epoch"""
    model.train()
    metric.reset()
    total_loss = 0.0
    total_batches = 0

    for batch_idx, (inputs, labels) in enumerate(dataloader):
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        optimizer.clear_grad()

        # 飞桨官方评估
        correct = metric.compute(outputs, labels)
        metric.update(correct)

        total_loss += float(loss.numpy())
        total_batches += 1

        if (batch_idx + 1) % 100 == 0:
            acc = metric.accumulate()
            print(
                f"  Batch {batch_idx + 1}/{len(dataloader)} | "
                f"Loss: {float(loss.numpy()):.4f} | "
                f"Acc: {acc:.4f}"
            )

    avg_loss = total_loss / total_batches
    avg_acc = metric.accumulate()
    return avg_loss, avg_acc


@paddle.no_grad()
def evaluate(model, dataloader, criterion, metric):
    """评估模型（使用飞桨官方 metric）"""
    model.eval()
    metric.reset()
    total_loss = 0.0
    total_batches = 0

    for inputs, labels in dataloader:
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        correct = metric.compute(outputs, labels)
        metric.update(correct)

        total_loss += float(loss.numpy())
        total_batches += 1

    avg_loss = total_loss / total_batches
    avg_acc = metric.accumulate()
    return avg_loss, avg_acc


# ============ 主流程 ============
def main():
    print("=" * 60)
    print("BiLSTM + Multi-Scale CNN 文本分类训练")
    print("=" * 60)
    print(f"数据集: {DATA_DIR}")
    print(f"设备: {device}")
    print(f"参数:")
    print(f"  EMBED_DIM={EMBED_DIM}, NUM_FILTERS={NUM_FILTERS}")
    print(f"  KERNEL_SIZES={KERNEL_SIZES}, DROPOUT={DROPOUT}")
    print(f"  MAX_SEQ_LEN={MAX_SEQ_LEN}, BATCH_SIZE={BATCH_SIZE}")
    print(f"  LEARNING_RATE={LEARNING_RATE}, EPOCHS={EPOCHS}")
    print("=" * 60)

    # 加载数据
    print("\n[1/5] 加载数据...")
    train_texts, train_labels, class_names = load_data(TRAIN_DIR)
    test_texts, test_labels, _ = load_data(TEST_DIR)
    print(f"  训练集: {len(train_texts)} 条, {len(class_names)} 类")
    print(f"  测试集: {len(test_texts)} 条")
    print(f"  类别: {class_names}")

    # 构建词汇表
    print("\n[2/5] 构建词汇表...")
    vocab = build_vocab(train_texts)
    print(f"  词汇表大小: {len(vocab)}")

    # 创建数据集和数据加载器
    print("\n[3/5] 创建 DataLoader...")
    train_dataset = THUCNewsDataset(train_texts, train_labels, vocab)
    test_dataset = THUCNewsDataset(test_texts, test_labels, vocab)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )
    print(f"  训练批次数: {len(train_loader)}")
    print(f"  测试批次数: {len(test_loader)}")

    # 创建模型
    print("\n[4/5] 创建模型...")
    model = BiLSTM_CNN(vocab_size=len(vocab))
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if not p.stop_gradient)
    print(f"  总参数量: {total_params:,}")
    print(f"  可训练参数量: {trainable_params:,}")

    # 损失函数、优化器、评估指标
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(
        parameters=model.parameters(),
        learning_rate=LEARNING_RATE,
    )
    # 飞桨官方评估指标
    train_metric = Accuracy()
    test_metric = Accuracy()

    # 训练
    print("\n[5/5] 开始训练...")
    print("=" * 60)
    best_test_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        print(f"\n--- Epoch {epoch}/{EPOCHS} ---")

        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, criterion, train_metric
        )
        test_loss, test_acc = evaluate(
            model, test_loader, criterion, test_metric
        )

        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"  Test  Loss: {test_loss:.4f} | Test  Acc: {test_acc:.4f}")

        if test_acc > best_test_acc:
            best_test_acc = test_acc
            paddle.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"  >>> 模型已保存到 {MODEL_SAVE_PATH}")

    # 最终评估
    print("\n" + "=" * 60)
    print("训练完成！最终结果：")
    print(f"  最佳测试准确率 (飞桨官方 Accuracy): {best_test_acc:.4f}")
    print(f"  模型保存路径: {MODEL_SAVE_PATH}")

    # 加载最佳模型重新评估
    if os.path.exists(MODEL_SAVE_PATH):
        model.set_state_dict(paddle.load(MODEL_SAVE_PATH))
        final_metric = Accuracy()
        final_loss, final_acc = evaluate(
            model, test_loader, criterion, final_metric
        )
        print(f"  最佳模型测试准确率: {final_acc:.4f}")
        print(f"  最佳模型测试损失: {final_loss:.4f}")

    # 按类别评估
    print("\n按类别准确率评估：")
    class_correct = [0] * NUM_CLASSES
    class_total = [0] * NUM_CLASSES
    model.eval()
    with paddle.no_grad():
        for inputs, labels in test_loader:
            outputs = model(inputs)
            preds = paddle.argmax(outputs, axis=1)
            for i in range(len(labels)):
                label_val = int(labels[i].numpy())
                class_total[label_val] += 1
                if preds[i] == labels[i]:
                    class_correct[label_val] += 1

    for i, name in enumerate(class_names):
        if class_total[i] > 0:
            acc = class_correct[i] / class_total[i]
            print(f"  {name}: {acc:.4f} ({class_correct[i]}/{class_total[i]})")

    print("=" * 60)


if __name__ == "__main__":
    main()
