#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
BiLSTM + Multi-Scale CNN 文本分类模型 — 综合评估脚本
======================================================
功能：
  1. 重新训练模型（10轮），记录每轮 Loss/Accuracy 历史
  2. 计算 Accuracy, Precision, Recall, F1-score（macro/micro/weighted + 各类别）
  3. 生成混淆矩阵，分析易混淆类别对
  4. 使用 Matplotlib 生成可视化：
     - 训练曲线（Loss + Accuracy 随 epoch 变化）
     - 混淆矩阵热力图
     - 各类别指标对比条形图
"""

import os
import sys
import json
import random
import time
import numpy as np
from collections import Counter
from datetime import datetime

import paddle
import paddle.nn as nn
import paddle.nn.functional as F
from paddle.io import Dataset, DataLoader
from paddle.metric import Accuracy
from paddle.optimizer import Adam

import matplotlib
matplotlib.use("Agg")  # 非交互后端，避免无 GUI 报错
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ==================== 中文字体设置 ====================
matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "STSong", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

# ==================== 配置 ====================
EMBED_DIM = 300
NUM_FILTERS = 100
KERNEL_SIZES = [3, 4, 5]
DROPOUT = 0.1
MAX_SEQ_LEN = 128
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
EPOCHS = 2           # 训练轮次
NUM_CLASSES = 14
LSTM_HIDDEN = 128
SEED = 42

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "THUCNews_split_2000")
TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR = os.path.join(DATA_DIR, "test")
OUTPUT_DIR = "E:\深度学习实践课程文档\PaddleNLP\eval4"

random.seed(SEED)
np.random.seed(SEED)
paddle.seed(SEED)

device = paddle.get_device()
paddle.set_device(device)
print(f"Using device: {device}")
print(f"PaddlePaddle version: {paddle.__version__}")


# ==================== 数据加载 ====================
def load_data(data_dir):
    texts, labels = [], []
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
        self.data = [(text_to_ids(t, vocab), l) for t, l in zip(texts, labels)]

    def __getitem__(self, idx):
        ids, label = self.data[idx]
        return paddle.to_tensor(ids, dtype="int64"), paddle.to_tensor(label, dtype="int64")

    def __len__(self):
        return len(self.data)


# ==================== 模型定义 ====================
class BiLSTM_CNN(nn.Layer):
    def __init__(self, vocab_size, embed_dim=EMBED_DIM, num_filters=NUM_FILTERS,
                 kernel_sizes=KERNEL_SIZES, lstm_hidden=LSTM_HIDDEN,
                 dropout=DROPOUT, num_classes=NUM_CLASSES, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(embed_dim, lstm_hidden, direction="bidirectional", dropout=0.0)
        self.convs = nn.LayerList()
        for k in kernel_sizes:
            self.convs.append(
                nn.Conv1D(lstm_hidden * 2, num_filters, k, padding="same"))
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


# ==================== 训练与评估 ====================
def train_epoch(model, dataloader, optimizer, criterion, train_metric):
    model.train()
    train_metric.reset()
    total_loss, n_batches = 0.0, 0
    for inputs, labels in dataloader:
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        optimizer.clear_grad()
        correct = train_metric.compute(outputs, labels)
        train_metric.update(correct)
        total_loss += float(loss.numpy())
        n_batches += 1
    return total_loss / n_batches, train_metric.accumulate()


@paddle.no_grad()
def evaluate_model(model, dataloader, criterion, eval_metric):
    """评估：返回 loss, acc, 所有预测值, 所有真实标签"""
    model.eval()
    eval_metric.reset()
    total_loss, n_batches = 0.0, 0
    all_preds, all_labels = [], []
    for inputs, labels in dataloader:
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        correct = eval_metric.compute(outputs, labels)
        eval_metric.update(correct)
        preds = paddle.argmax(outputs, axis=1)
        all_preds.extend(preds.numpy().tolist())
        all_labels.extend(labels.numpy().tolist())
        total_loss += float(loss.numpy())
        n_batches += 1
    return total_loss / n_batches, eval_metric.accumulate(), all_preds, all_labels


# ==================== 指标计算 ====================
def compute_metrics(all_labels, all_preds, num_classes):
    """手动计算混淆矩阵、各类别 Precision/Recall/F1 + 宏/微/加权平均"""
    # 混淆矩阵
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(all_labels, all_preds):
        cm[t][p] += 1

    # 各类别指标
    per_class = {}
    tp_sum = fp_sum = fn_sum = 0
    for i in range(num_classes):
        tp = int(cm[i][i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        tn = int(cm.sum() - tp - fp - fn)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        support = int(cm[i, :].sum())
        per_class[i] = {
            "accuracy": round((tp + tn) / cm.sum(), 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        }
        tp_sum += tp * support
        fp_sum += fp
        fn_sum += fn

    # 微平均
    micro_precision = tp_sum / (tp_sum + fp_sum) if (tp_sum + fp_sum) > 0 else 0.0
    micro_recall = tp_sum / (tp_sum + fn_sum) if (tp_sum + fn_sum) > 0 else 0.0
    micro_f1 = (2 * micro_precision * micro_recall / (micro_precision + micro_recall)
                if (micro_precision + micro_recall) > 0 else 0.0)

    # 宏平均
    precisions = [per_class[i]["precision"] for i in range(num_classes)]
    recalls = [per_class[i]["recall"] for i in range(num_classes)]
    f1s = [per_class[i]["f1"] for i in range(num_classes)]
    macro_precision = float(np.mean(precisions))
    macro_recall = float(np.mean(recalls))
    macro_f1 = float(np.mean(f1s))

    # 加权平均
    total_support = cm.sum()
    weighted_precision = sum(per_class[i]["precision"] * per_class[i]["support"] for i in range(num_classes)) / total_support
    weighted_recall = sum(per_class[i]["recall"] * per_class[i]["support"] for i in range(num_classes)) / total_support
    weighted_f1 = sum(per_class[i]["f1"] * per_class[i]["support"] for i in range(num_classes)) / total_support

    return {
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "macro": {"precision": round(macro_precision, 4), "recall": round(macro_recall, 4), "f1": round(macro_f1, 4)},
        "micro": {"precision": round(micro_precision, 4), "recall": round(micro_recall, 4), "f1": round(micro_f1, 4)},
        "weighted": {"precision": round(weighted_precision, 4), "recall": round(weighted_recall, 4), "f1": round(weighted_f1, 4)},
    }


def find_confused_pairs(cm, class_names, top_k=15):
    """找出最易混淆的类别对（非对角线、按混淆次数降序）"""
    pairs = []
    n = len(class_names)
    for i in range(n):
        for j in range(n):
            if i != j and cm[i][j] > 0:
                pairs.append((class_names[i], class_names[j], int(cm[i][j])))
    pairs.sort(key=lambda x: -x[2])
    return pairs[:top_k]


# ==================== 可视化 ====================
def plot_training_curves(history, save_path):
    """绘制 Loss 和 Accuracy 随训练轮次变化曲线"""
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    test_loss = [h["test_loss"] for h in history]
    train_acc = [h["train_acc"] for h in history]
    test_acc = [h["test_acc"] for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # --- Loss 曲线 ---
    ax1.plot(epochs, train_loss, "o-", color="#3498db", linewidth=2, markersize=6, label="Train Loss")
    ax1.plot(epochs, test_loss, "s-", color="#e74c3c", linewidth=2, markersize=6, label="Test Loss")
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Loss", fontsize=12)
    ax1.set_title("Loss vs. Epoch", fontsize=14, fontweight="bold")
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(epochs)
    # 标注数值
    for ep, tr_l, te_l in zip(epochs, train_loss, test_loss):
        ax1.annotate(f"{tr_l:.3f}", (ep, tr_l), textcoords="offset points", xytext=(0, -15), ha="center", fontsize=8, color="#3498db")
        ax1.annotate(f"{te_l:.3f}", (ep, te_l), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8, color="#e74c3c")

    # --- Accuracy 曲线 ---
    ax2.plot(epochs, train_acc, "o-", color="#2ecc71", linewidth=2, markersize=6, label="Train Acc")
    ax2.plot(epochs, test_acc, "s-", color="#9b59b6", linewidth=2, markersize=6, label="Test Acc")
    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("Accuracy", fontsize=12)
    ax2.set_title("Accuracy vs. Epoch", fontsize=14, fontweight="bold")
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(epochs)
    ax2.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0))
    for ep, tr_a, te_a in zip(epochs, train_acc, test_acc):
        ax2.annotate(f"{tr_a:.2%}", (ep, tr_a), textcoords="offset points", xytext=(0, -15), ha="center", fontsize=8, color="#2ecc71")
        ax2.annotate(f"{te_a:.2%}", (ep, te_a), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8, color="#9b59b6")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  [OK] 训练曲线图: {save_path}")


def plot_confusion_matrix(cm, class_names, save_path):
    """绘制混淆矩阵热力图"""
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cm, cmap="YlOrRd", aspect="auto")

    # 标注数值
    n = len(class_names)
    for i in range(n):
        for j in range(n):
            val = cm[i][j]
            if val > 0:
                color = "white" if val > cm.max() * 0.55 else "black"
                ax.text(j, i, str(val), ha="center", va="center", fontsize=8, color=color)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=11)
    ax.set_yticklabels(class_names, fontsize=11)
    ax.set_xlabel("Predicted", fontsize=13, fontweight="bold")
    ax.set_ylabel("True", fontsize=13, fontweight="bold")
    ax.set_title("Confusion Matrix", fontsize=15, fontweight="bold")

    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Count", fontsize=11)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  [OK] 混淆矩阵图: {save_path}")


def plot_per_class_metrics(per_class_data, class_names, save_path):
    """绘制各类别 Precision / Recall / F1 对比条形图"""
    labels = class_names
    precision_vals = [per_class_data[i]["precision"] * 100 for i in range(len(labels))]
    recall_vals = [per_class_data[i]["recall"] * 100 for i in range(len(labels))]
    f1_vals = [per_class_data[i]["f1"] * 100 for i in range(len(labels))]
    acc_vals = [per_class_data[i]["accuracy"] * 100 for i in range(len(labels))]

    # 按 F1 排序
    sorted_idx = np.argsort(f1_vals)[::-1]
    labels_sorted = [labels[i] for i in sorted_idx]
    precision_sorted = [precision_vals[i] for i in sorted_idx]
    recall_sorted = [recall_vals[i] for i in sorted_idx]
    f1_sorted = [f1_vals[i] for i in sorted_idx]
    acc_sorted = [acc_vals[i] for i in sorted_idx]

    x = np.arange(len(labels_sorted))
    width = 0.2

    fig, ax = plt.subplots(figsize=(16, 7))
    bars1 = ax.bar(x - 1.5*width, acc_sorted, width, color="#f39c12", edgecolor="white", label="Accuracy")
    bars2 = ax.bar(x - 0.5*width, precision_sorted, width, color="#3498db", edgecolor="white", label="Precision")
    bars3 = ax.bar(x + 0.5*width, recall_sorted, width, color="#2ecc71", edgecolor="white", label="Recall")
    bars4 = ax.bar(x + 1.5*width, f1_sorted, width, color="#e74c3c", edgecolor="white", label="F1-score")

    ax.set_xticks(x)
    ax.set_xticklabels(labels_sorted, fontsize=11)
    ax.set_ylabel("Score (%)", fontsize=12)
    ax.set_title("Per-Class Accuracy / Precision / Recall / F1-Score", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10, ncol=4)
    ax.set_ylim(0, 115)
    ax.grid(axis="y", alpha=0.3)

    # 在柱上标注数值（仅 F1）
    for bar, val in zip(bars4, f1_sorted):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8,
                f"{val:.1f}", ha="center", va="bottom", fontsize=7, fontweight="bold", color="#c0392b")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  [OK] 各类别指标图: {save_path}")


# ==================== 主流程 ====================
def main():
    t_start = time.time()
    print("=" * 65)
    print("  BiLSTM + Multi-Scale CNN — 综合评估")
    print("=" * 65)

    # ---- 1. 加载数据 ----
    print("\n[1/6] 加载数据...")
    train_texts, train_labels, class_names = load_data(TRAIN_DIR)
    test_texts, test_labels, _ = load_data(TEST_DIR)
    print(f"  训练集: {len(train_texts)} 条, {len(class_names)} 类")
    print(f"  测试集: {len(test_texts)} 条")
    print(f"  类别: {class_names}")

    # ---- 2. 构建词汇表 ----
    print("\n[2/6] 构建词汇表...")
    vocab = build_vocab(train_texts)
    print(f"  词汇表大小: {len(vocab)}")

    train_dataset = THUCNewsDataset(train_texts, train_labels, vocab)
    test_dataset = THUCNewsDataset(test_texts, test_labels, vocab)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                              shuffle=True, drop_last=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE,
                             shuffle=False, drop_last=False, num_workers=0)

    # ---- 3. 训练（含历史记录） ----
    print(f"\n[3/6] 训练模型 ({EPOCHS} epochs)...")
    model = BiLSTM_CNN(vocab_size=len(vocab))
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  参数量: {total_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(parameters=model.parameters(), learning_rate=LEARNING_RATE)
    train_metric = Accuracy()
    test_metric = Accuracy()

    history = []
    best_acc = 0.0
    best_epoch = 0

    for epoch in range(1, EPOCHS + 1):
        ep_start = time.time()
        tr_loss, tr_acc = train_epoch(model, train_loader, optimizer, criterion, train_metric)
        te_loss, te_acc, _, _ = evaluate_model(model, test_loader, criterion, test_metric)

        elapsed = time.time() - ep_start

        history.append({
            "epoch": epoch,
            "train_loss": round(tr_loss, 4),
            "train_acc": round(tr_acc, 4),
            "test_loss": round(te_loss, 4),
            "test_acc": round(te_acc, 4),
            "epoch_time_s": round(elapsed, 1),
        })
        marker = " <<< BEST" if te_acc > best_acc else ""
        print(f"  Epoch {epoch:2d}/{EPOCHS} | "
              f"TrLoss={tr_loss:.4f} TrAcc={tr_acc:.4f} | "
              f"TeLoss={te_loss:.4f} TeAcc={te_acc:.4f} | "
              f"Time={elapsed:.1f}s{marker}")

        if te_acc > best_acc:
            best_acc = te_acc
            best_epoch = epoch
            paddle.save(model.state_dict(), os.path.join(OUTPUT_DIR, "lstm_best_model.pdparams"))

    # ---- 4. 加载最佳模型做最终评估 ----
    print(f"\n[4/6] 最终评估 (最佳 Epoch={best_epoch}, Acc={best_acc:.4f})...")
    best_state = paddle.load(os.path.join(OUTPUT_DIR, "lstm_best_model.pdparams"))
    model.set_state_dict(best_state)

    final_metric = Accuracy()
    final_loss, final_acc, all_preds, all_labels = evaluate_model(
        model, test_loader, criterion, final_metric)

    print(f"  最终 Loss: {final_loss:.4f}")
    print(f"  最终 Accuracy: {final_acc:.4f}")

    # ---- 5. 计算所有指标 ----
    print("\n[5/6] 计算 Precision / Recall / F1-score / 混淆矩阵...")
    metrics = compute_metrics(all_labels, all_preds, NUM_CLASSES)
    cm = np.array(metrics["confusion_matrix"])

    # 易混淆类别对
    confused = find_confused_pairs(cm, class_names, top_k=15)

    # ---- 控制台输出详细结果 ----
    print("\n" + "=" * 65)
    print("  最终评估结果")
    print("=" * 65)
    print(f"  Overall Accuracy : {final_acc:.4f} ({final_acc*100:.2f}%)")
    print(f"  Test Loss        : {final_loss:.4f}")
    print()

    print(f"  {'Category':<8s} | {'Accuracy':>10s} | {'Precision':>10s} | {'Recall':>10s} | {'F1-score':>10s} | {'Support':>8s}")
    print(f"  {'-'*8}-+-{'-'*10}-+-{'-'*10}-+-{'-'*10}-+-{'-'*10}-+-{'-'*8}")
    for i in range(NUM_CLASSES):
        p = metrics["per_class"][i]
        print(f"  {class_names[i]:<8s} | {p['accuracy']:>10.4f} | {p['precision']:>10.4f} | {p['recall']:>10.4f} | {p['f1']:>10.4f} | {p['support']:>8d}")

    print(f"\n  {'':8s} {'Macro Avg':>16s}  {'Micro Avg':>16s}  {'Weighted Avg':>16s}")
    print(f"  {'Precision':<8s} {metrics['macro']['precision']:>16.4f}  {metrics['micro']['precision']:>16.4f}  {metrics['weighted']['precision']:>16.4f}")
    print(f"  {'Recall':<8s} {metrics['macro']['recall']:>16.4f}  {metrics['micro']['recall']:>16.4f}  {metrics['weighted']['recall']:>16.4f}")
    print(f"  {'F1':<8s} {metrics['macro']['f1']:>16.4f}  {metrics['micro']['f1']:>16.4f}  {metrics['weighted']['f1']:>16.4f}")

    # 易混淆类别对
    print(f"\n  Top-15 最易混淆类别对 (True → Predicted):")
    for rank, (true_cls, pred_cls, count) in enumerate(confused, 1):
        print(f"  {rank:2d}. {true_cls} → {pred_cls}: {count} 次")

    # ---- 6. 可视化 ----
    print("\n[6/6] 生成可视化图表...")

    plot_training_curves(history, os.path.join(OUTPUT_DIR, "training_curves.png"))
    plot_confusion_matrix(cm, class_names, os.path.join(OUTPUT_DIR, "confusion_matrix.png"))
    plot_per_class_metrics(metrics["per_class"], class_names,
                           os.path.join(OUTPUT_DIR, "per_class_metrics.png"))

    # ---- 保存 JSON 结果 ----
    total_time = time.time() - t_start

    output_json = {
        "evaluation_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": "THUCNews_split_2000",
        "test_samples": len(test_texts),
        "num_classes": NUM_CLASSES,
        "class_names": class_names,
        "training_epochs": EPOCHS,
        "best_epoch": best_epoch,
        "history": history,
        "overall": {
            "accuracy": round(final_acc, 4),
            "loss": round(final_loss, 4),
        },
        "metrics": {
            "macro": metrics["macro"],
            "micro": metrics["micro"],
            "weighted": metrics["weighted"],
        },
        "per_class": {
            class_names[i]: metrics["per_class"][i] for i in range(NUM_CLASSES)
        },
        "confused_pairs": [
            {"true": t, "predicted": p, "count": c} for t, p, c in confused
        ],
        "config": {
            "EMBED_DIM": EMBED_DIM, "NUM_FILTERS": NUM_FILTERS,
            "KERNEL_SIZES": KERNEL_SIZES, "LSTM_HIDDEN": LSTM_HIDDEN,
            "MAX_SEQ_LEN": MAX_SEQ_LEN, "BATCH_SIZE": BATCH_SIZE,
            "LEARNING_RATE": LEARNING_RATE, "EPOCHS": EPOCHS,
        },
        "total_time_s": round(total_time, 1),
    }

    json_path = os.path.join(OUTPUT_DIR, "comprehensive_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(output_json, f, ensure_ascii=False, indent=2)
    print(f"  [OK] 结果 JSON: {json_path}")

    # ---- 总结 ----
    print("\n" + "=" * 65)
    print(f"  评估完成！总耗时: {total_time:.1f}s ({total_time/60:.1f}min)")
    print(f"  输出文件:")
    print(f"    - training_curves.png    (训练曲线)")
    print(f"    - confusion_matrix.png   (混淆矩阵)")
    print(f"    - per_class_metrics.png  (各类别指标)")
    print(f"    - comprehensive_results.json (完整结果)")
    print(f"    - lstm_best_model.pdparams   (最佳模型)")
    print("=" * 65)


if __name__ == "__main__":
    main()
