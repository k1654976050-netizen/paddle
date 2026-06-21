#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
评估已训练的 BiLSTM + Multi-Scale CNN 模型
使用飞桨官方 paddle.metric.Accuracy 评估
"""

import os
import sys
import json
import random
import numpy as np
from collections import Counter
from datetime import datetime

import paddle
import paddle.nn as nn
import paddle.nn.functional as F
from paddle.io import Dataset, DataLoader
from paddle.metric import Accuracy

# ============ 参数配置（与训练一致） ============
EMBED_DIM = 300
NUM_FILTERS = 100
KERNEL_SIZES = [3, 4, 5]
DROPOUT = 0.5
MAX_SEQ_LEN = 128
BATCH_SIZE = 16
NUM_CLASSES = 14
LSTM_HIDDEN = 128

# 路径
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "THUCNews_split_2000")
TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR = os.path.join(DATA_DIR, "test")
MODEL_LOAD_PATH = os.path.join(BASE_DIR, "lstm_model.pdparams")
RESULT_SAVE_PATH = os.path.join(BASE_DIR, "evaluation_results.json")

# 随机种子
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
paddle.seed(SEED)

# 设备
device = paddle.get_device()
paddle.set_device(device)


# ============ 数据加载（与训练一致） ============
def load_data(data_dir):
    texts, labels, class_names = [], [], []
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
    counter = Counter()
    for text in texts:
        counter.update(text)
    vocab_chars = [ch for ch, cnt in counter.items() if cnt >= min_freq]
    vocab_chars = sorted(vocab_chars)
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for i, ch in enumerate(vocab_chars, start=2):
        vocab[ch] = i
    return vocab


def text_to_ids(text, vocab, max_len=MAX_SEQ_LEN):
    ids = [vocab.get(ch, vocab["<UNK>"]) for ch in text[:max_len]]
    if len(ids) < max_len:
        ids += [vocab["<PAD>"]] * (max_len - len(ids))
    return ids


class THUCNewsDataset(Dataset):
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


# ============ 模型定义（与训练一致） ============
class BiLSTM_CNN(nn.Layer):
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
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(embed_dim, lstm_hidden, direction="bidirectional", dropout=0.0)
        self.convs = nn.LayerList()
        for k in kernel_sizes:
            self.convs.append(
                nn.Conv1D(in_channels=lstm_hidden * 2, out_channels=num_filters, kernel_size=k, padding="same")
            )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x):
        embed = self.embedding(x)
        lstm_out, _ = self.lstm(embed)
        lstm_out = paddle.transpose(lstm_out, [0, 2, 1])
        conv_outputs = []
        for conv in self.convs:
            conv_out = F.relu(conv(lstm_out))
            pooled = F.max_pool1d(conv_out, kernel_size=conv_out.shape[-1])
            pooled = pooled.squeeze(-1)
            conv_outputs.append(pooled)
        cat = paddle.concat(conv_outputs, axis=1)
        cat = self.dropout(cat)
        logits = self.fc(cat)
        return logits


# ============ 评估函数 ============
@paddle.no_grad()
def evaluate(model, dataloader, criterion, metric):
    model.eval()
    metric.reset()
    total_loss = 0.0
    total_batches = 0
    all_preds = []
    all_labels = []

    for inputs, labels in dataloader:
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        # 飞桨官方评估指标
        correct = metric.compute(outputs, labels)
        metric.update(correct)

        preds = paddle.argmax(outputs, axis=1)
        all_preds.extend(preds.numpy().tolist())
        all_labels.extend(labels.numpy().tolist())

        total_loss += float(loss.numpy())
        total_batches += 1

    avg_loss = total_loss / total_batches
    avg_acc = metric.accumulate()
    return avg_loss, avg_acc, all_preds, all_labels


@paddle.no_grad()
def per_class_accuracy(model, dataloader, class_names):
    """按类别计算准确率"""
    model.eval()
    class_correct = [0] * len(class_names)
    class_total = [0] * len(class_names)

    for inputs, labels in dataloader:
        outputs = model(inputs)
        preds = paddle.argmax(outputs, axis=1)
        for i in range(len(labels)):
            label_val = int(labels[i].numpy())
            class_total[label_val] += 1
            if preds[i] == labels[i]:
                class_correct[label_val] += 1

    results = {}
    for i, name in enumerate(class_names):
        if class_total[i] > 0:
            acc = class_correct[i] / class_total[i]
            results[name] = {
                "accuracy": round(acc, 4),
                "correct": class_correct[i],
                "total": class_total[i],
            }
    return results


# ============ 主流程 ============
def main():
    print("=" * 60)
    print("BiLSTM + Multi-Scale CNN 模型评估")
    print("=" * 60)

    # 检查模型文件
    if not os.path.exists(MODEL_LOAD_PATH):
        print(f"错误: 模型文件不存在: {MODEL_LOAD_PATH}")
        sys.exit(1)

    # 加载数据
    print("\n[1/4] 加载数据...")
    train_texts, train_labels, class_names = load_data(TRAIN_DIR)
    test_texts, test_labels, _ = load_data(TEST_DIR)
    print(f"  训练集: {len(train_texts)} 条（用于构建词汇表）")
    print(f"  测试集: {len(test_texts)} 条")
    print(f"  类别: {class_names}")

    # 构建词汇表（与训练一致）
    print("\n[2/4] 构建词汇表...")
    vocab = build_vocab(train_texts)
    print(f"  词汇表大小: {len(vocab)}")

    # 创建数据集和数据加载器
    print("\n[3/4] 创建 DataLoader...")
    test_dataset = THUCNewsDataset(test_texts, test_labels, vocab)
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )

    # 加载模型
    print("\n[4/4] 加载模型并评估...")
    model = BiLSTM_CNN(vocab_size=len(vocab))
    state_dict = paddle.load(MODEL_LOAD_PATH)
    model.set_state_dict(state_dict)
    print(f"  模型已从 {MODEL_LOAD_PATH} 加载")

    criterion = nn.CrossEntropyLoss()
    test_metric = Accuracy()

    # 整体评估（飞桨官方 Accuracy）
    test_loss, test_acc, all_preds, all_labels = evaluate(
        model, test_loader, criterion, test_metric
    )

    # 按类别评估
    class_results = per_class_accuracy(model, test_loader, class_names)

    # 打印结果
    print("\n" + "=" * 60)
    print("评估结果")
    print("=" * 60)
    print(f"  测试集准确率 (paddle.metric.Accuracy): {test_acc:.4f}")
    print(f"  测试集损失 (CrossEntropyLoss): {test_loss:.4f}")
    print(f"\n按类别准确率:")
    for name, info in class_results.items():
        print(f"  {name}: {info['accuracy']:.4f} ({info['correct']}/{info['total']})")

    # 保存结果到 JSON
    results = {
        "model_path": MODEL_LOAD_PATH,
        "evaluation_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": "THUCNews_split_2000",
        "test_samples": len(test_texts),
        "num_classes": len(class_names),
        "class_names": class_names,
        "overall": {
            "accuracy": round(test_acc, 4),
            "loss": round(test_loss, 4),
            "metric": "paddle.metric.Accuracy",
        },
        "per_class": class_results,
        "config": {
            "EMBED_DIM": EMBED_DIM,
            "NUM_FILTERS": NUM_FILTERS,
            "KERNEL_SIZES": KERNEL_SIZES,
            "LSTM_HIDDEN": LSTM_HIDDEN,
            "MAX_SEQ_LEN": MAX_SEQ_LEN,
            "BATCH_SIZE": BATCH_SIZE,
            "NUM_CLASSES": NUM_CLASSES,
        },
    }

    with open(RESULT_SAVE_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存到: {RESULT_SAVE_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
