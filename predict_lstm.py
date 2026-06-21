#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
使用训练好的 BiLSTM + Multi-Scale CNN 模型进行文本分类预测

用法:
  python predict_lstm.py "要分类的文本内容"
  python predict_lstm.py                     # 进入交互模式
"""

import os
import sys
import pickle
import numpy as np
from collections import Counter

import paddle
import paddle.nn as nn
import paddle.nn.functional as F

# ============ 参数配置（与训练一致） ============
EMBED_DIM = 300
NUM_FILTERS = 100
KERNEL_SIZES = [3, 4, 5]
DROPOUT = 0.5
MAX_SEQ_LEN = 128
NUM_CLASSES = 14
LSTM_HIDDEN = 128

# 路径
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "THUCNews_split_2000")
TRAIN_DIR = os.path.join(DATA_DIR, "train")
MODEL_LOAD_PATH = os.path.join(BASE_DIR, "lstm_model.pdparams")
VOCAB_SAVE_PATH = os.path.join(BASE_DIR, "vocab.pkl")

# 设备
device = paddle.get_device()
paddle.set_device(device)


# ============ 模型定义（与训练一致） ============
class BiLSTM_CNN(nn.Layer):
    def __init__(self, vocab_size, embed_dim=EMBED_DIM, num_filters=NUM_FILTERS,
                 kernel_sizes=KERNEL_SIZES, lstm_hidden=LSTM_HIDDEN,
                 dropout=DROPOUT, num_classes=NUM_CLASSES, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(embed_dim, lstm_hidden, direction="bidirectional", dropout=0.0)
        self.convs = nn.LayerList()
        for k in kernel_sizes:
            self.convs.append(nn.Conv1D(lstm_hidden * 2, num_filters, k, padding="same"))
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
            conv_outputs.append(pooled.squeeze(-1))
        cat = paddle.concat(conv_outputs, axis=1)
        cat = self.dropout(cat)
        return self.fc(cat)


# ============ 工具函数 ============
def build_vocab(texts, min_freq=1):
    counter = Counter()
    for text in texts:
        counter.update(text)
    vocab_chars = sorted([ch for ch, cnt in counter.items() if cnt >= min_freq])
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for i, ch in enumerate(vocab_chars, start=2):
        vocab[ch] = i
    return vocab


def load_or_build_vocab():
    """加载缓存的词汇表，若不存在则从训练集构建并缓存"""
    if os.path.exists(VOCAB_SAVE_PATH):
        with open(VOCAB_SAVE_PATH, "rb") as f:
            vocab = pickle.load(f)
        return vocab

    # 从训练集构建
    texts = []
    class_names = sorted(os.listdir(TRAIN_DIR))
    for class_name in class_names:
        class_dir = os.path.join(TRAIN_DIR, class_name)
        if not os.path.isdir(class_dir):
            continue
        for filename in os.listdir(class_dir):
            filepath = os.path.join(class_dir, filename)
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    text = f.read().strip()
                if text:
                    texts.append(text)
            except Exception:
                continue

    vocab = build_vocab(texts)
    with open(VOCAB_SAVE_PATH, "wb") as f:
        pickle.dump(vocab, f)
    return vocab


def text_to_ids(text, vocab, max_len=MAX_SEQ_LEN):
    ids = [vocab.get(ch, vocab["<UNK>"]) for ch in text[:max_len]]
    if len(ids) < max_len:
        ids += [vocab["<PAD>"]] * (max_len - len(ids))
    return ids


@paddle.no_grad()
def predict(model, text, vocab, class_names):
    """预测单条文本的类别"""
    model.eval()
    ids = text_to_ids(text, vocab)
    input_tensor = paddle.to_tensor([ids], dtype="int64")
    logits = model(input_tensor)
    probs = F.softmax(logits, axis=1).numpy()[0]
    pred_idx = int(np.argmax(probs))
    return class_names[pred_idx], probs[pred_idx], dict(zip(class_names, probs.tolist()))


# ============ 主流程 ============
def main():
    # 检查模型文件
    if not os.path.exists(MODEL_LOAD_PATH):
        print(f"错误: 模型文件不存在: {MODEL_LOAD_PATH}")
        sys.exit(1)

    # 类别名称（与训练一致，按目录名排序）
    class_names = sorted([
        d for d in os.listdir(TRAIN_DIR)
        if os.path.isdir(os.path.join(TRAIN_DIR, d))
    ])

    # 加载词汇表
    vocab = load_or_build_vocab()

    # 加载模型
    model = BiLSTM_CNN(vocab_size=len(vocab))
    model.set_state_dict(paddle.load(MODEL_LOAD_PATH))
    model.eval()

    # 命令行参数模式
    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
        label, confidence, all_probs = predict(model, text, vocab, class_names)
        print(f"文本: {text[:80]}...")
        print(f"预测类别: {label}")
        print(f"置信度: {confidence:.4f}")
        print("\n各类别概率:")
        for name, prob in sorted(all_probs.items(), key=lambda x: -x[1]):
            print(f"  {name}: {prob:.4f}")
        return

    # 交互模式
    print("=" * 50)
    print("BiLSTM + Multi-Scale CNN 文本分类预测")
    print(f"类别: {class_names}")
    print("输入文本进行预测，输入 q 退出")
    print("=" * 50)

    while True:
        print()
        text = input("请输入文本: ").strip()
        if text.lower() == "q":
            print("已退出")
            break
        if not text:
            continue

        label, confidence, all_probs = predict(model, text, vocab, class_names)
        print(f"\n  预测类别: {label}  (置信度: {confidence:.4f})")
        # 显示 Top-3
        top3 = sorted(all_probs.items(), key=lambda x: -x[1])[:3]
        print(f"  Top-3: {', '.join(f'{n}({p:.2%})' for n, p in top3)}")


if __name__ == "__main__":
    main()
