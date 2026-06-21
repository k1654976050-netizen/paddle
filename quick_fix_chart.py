#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""快速重生成 per_class_metrics 图（含 Accuracy）"""

import os, json, sys, random
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

import paddle
import paddle.nn as nn
import paddle.nn.functional as F
from paddle.io import Dataset, DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "STSong", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

# ===== 参数 =====
EMBED_DIM = 300; NUM_FILTERS = 100; KERNEL_SIZES = [3,4,5]; DROPOUT = 0.5
MAX_SEQ_LEN = 128; BATCH_SIZE = 16; NUM_CLASSES = 14; LSTM_HIDDEN = 128

DATA_DIR = os.path.join(BASE_DIR, "THUCNews_split_2000")
EVAL_DIR = os.path.join(BASE_DIR, "eval")
MODEL_PATH = os.path.join(BASE_DIR, "lstm_best_model.pdparams")
JSON_PATH = os.path.join(EVAL_DIR, "comprehensive_results.json")

device = paddle.get_device()
paddle.set_device(device)

# ===== 数据（与训练一致）=====
from collections import Counter

def load_data(data_dir):
    texts, labels = [], []
    class_names = sorted(os.listdir(data_dir))
    class_to_idx = {n:i for i,n in enumerate(class_names)}
    for cn in class_names:
        cd = os.path.join(data_dir, cn)
        if not os.path.isdir(cd): continue
        for fn in os.listdir(cd):
            try:
                with open(os.path.join(cd, fn), "r", encoding="utf-8") as f:
                    t = f.read().strip()
                if t: texts.append(t); labels.append(class_to_idx[cn])
            except: continue
    return texts, labels, class_names

def build_vocab(texts):
    c = Counter(); [c.update(t) for t in texts]
    chars = sorted([ch for ch, cnt in c.items() if cnt >= 1])
    vocab = {"<PAD>":0, "<UNK>":1}
    for i, ch in enumerate(chars, start=2): vocab[ch] = i
    return vocab

def text_to_ids(text, vocab, max_len=MAX_SEQ_LEN):
    ids = [vocab.get(ch, vocab["<UNK>"]) for ch in text[:max_len]]
    if len(ids) < max_len: ids += [vocab["<PAD>"]] * (max_len - len(ids))
    return ids

class THUCNewsDataset(Dataset):
    def __init__(self, texts, labels, vocab):
        super().__init__()
        self.data = [(text_to_ids(t, vocab), l) for t,l in zip(texts, labels)]
    def __getitem__(self, idx):
        ids, label = self.data[idx]
        return paddle.to_tensor(ids, dtype="int64"), paddle.to_tensor(label, dtype="int64")
    def __len__(self): return len(self.data)

# ===== 模型 =====
class BiLSTM_CNN(nn.Layer):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, EMBED_DIM, padding_idx=0)
        self.lstm = nn.LSTM(EMBED_DIM, LSTM_HIDDEN, direction="bidirectional", dropout=0.0)
        self.convs = nn.LayerList()
        for k in KERNEL_SIZES:
            self.convs.append(nn.Conv1D(LSTM_HIDDEN*2, NUM_FILTERS, k, padding="same"))
        self.dropout = nn.Dropout(DROPOUT)
        self.fc = nn.Linear(NUM_FILTERS * len(KERNEL_SIZES), NUM_CLASSES)
    def forward(self, x):
        embed = self.embedding(x)
        lstm_out, _ = self.lstm(embed)
        lstm_out = paddle.transpose(lstm_out, [0,2,1])
        conv_outputs = []
        for conv in self.convs:
            conv_out = F.relu(conv(lstm_out))
            pooled = F.max_pool1d(conv_out, kernel_size=conv_out.shape[-1])
            conv_outputs.append(pooled.squeeze(-1))
        cat = paddle.concat(conv_outputs, axis=1)
        cat = self.dropout(cat)
        return self.fc(cat)

# ===== 主流程 =====
print("Loading data...")
train_texts, _, class_names = load_data(os.path.join(DATA_DIR, "train"))
test_texts, test_labels, _ = load_data(os.path.join(DATA_DIR, "test"))
vocab = build_vocab(train_texts)
test_dataset = THUCNewsDataset(test_texts, test_labels, vocab)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False, num_workers=0)

print("Loading model...")
model = BiLSTM_CNN(len(vocab))
model.set_state_dict(paddle.load(MODEL_PATH))
model.eval()

# 评估
print("Evaluating...")
all_preds, all_labels = [], []
with paddle.no_grad():
    for inputs, labels in test_loader:
        outputs = model(inputs)
        preds = paddle.argmax(outputs, axis=1)
        all_preds.extend(preds.numpy().tolist())
        all_labels.extend(labels.numpy().tolist())

# 计算指标（含 Accuracy）
cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
for t, p in zip(all_labels, all_preds): cm[t][p] += 1

per_class = {}
for i in range(NUM_CLASSES):
    tp = int(cm[i][i])
    fp = int(cm[:, i].sum() - tp)
    fn = int(cm[i, :].sum() - tp)
    tn = int(cm.sum() - tp - fp - fn)
    precision = tp/(tp+fp) if (tp+fp)>0 else 0.0
    recall = tp/(tp+fn) if (tp+fn)>0 else 0.0
    f1 = 2*precision*recall/(precision+recall) if (precision+recall)>0 else 0.0
    accuracy = (tp+tn)/cm.sum()
    per_class[i] = {"accuracy":round(accuracy,4), "precision":round(precision,4),
                     "recall":round(recall,4), "f1":round(f1,4),
                     "support":int(cm[i,:].sum()), "tp":tp, "fp":fp, "fn":fn, "tn":tn}

# 更新 JSON
with open(JSON_PATH, "r", encoding="utf-8") as f:
    results = json.load(f)
for i, name in enumerate(class_names):
    results["per_class"][name] = per_class[i]
with open(JSON_PATH, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print(f"Updated {JSON_PATH}")

# 打印
print(f"\n{'Category':<8s} | {'Accuracy':>10s} | {'Precision':>10s} | {'Recall':>10s} | {'F1-score':>10s} | {'Support':>8s}")
print(f"{'-'*8}-+-{'-'*10}-+-{'-'*10}-+-{'-'*10}-+-{'-'*10}-+-{'-'*8}")
for i in range(NUM_CLASSES):
    p = per_class[i]
    print(f"{class_names[i]:<8s} | {p['accuracy']:>10.4f} | {p['precision']:>10.4f} | {p['recall']:>10.4f} | {p['f1']:>10.4f} | {p['support']:>8d}")

# Macro
macro_acc = np.mean([per_class[i]["accuracy"] for i in range(NUM_CLASSES)])
print(f"\n  Macro Accuracy: {macro_acc:.4f}")

# 重新生成 per_class_metrics 图
labels = class_names
precision_vals = [per_class[i]["precision"]*100 for i in range(len(labels))]
recall_vals = [per_class[i]["recall"]*100 for i in range(len(labels))]
f1_vals = [per_class[i]["f1"]*100 for i in range(len(labels))]
acc_vals = [per_class[i]["accuracy"]*100 for i in range(len(labels))]

sorted_idx = np.argsort(f1_vals)[::-1]
labels_sorted = [labels[i] for i in sorted_idx]
precision_sorted = [precision_vals[i] for i in sorted_idx]
recall_sorted = [recall_vals[i] for i in sorted_idx]
f1_sorted = [f1_vals[i] for i in sorted_idx]
acc_sorted = [acc_vals[i] for i in sorted_idx]

x = np.arange(len(labels_sorted))
width = 0.2

fig, ax = plt.subplots(figsize=(16, 7))
ax.bar(x - 1.5*width, acc_sorted, width, color="#f39c12", edgecolor="white", label="Accuracy")
ax.bar(x - 0.5*width, precision_sorted, width, color="#3498db", edgecolor="white", label="Precision")
ax.bar(x + 0.5*width, recall_sorted, width, color="#2ecc71", edgecolor="white", label="Recall")
bars4 = ax.bar(x + 1.5*width, f1_sorted, width, color="#e74c3c", edgecolor="white", label="F1-score")

ax.set_xticks(x)
ax.set_xticklabels(labels_sorted, fontsize=11)
ax.set_ylabel("Score (%)", fontsize=12)
ax.set_title("Per-Class Accuracy / Precision / Recall / F1-Score", fontsize=14, fontweight="bold")
ax.legend(fontsize=10, ncol=4)
ax.set_ylim(0, 115)
ax.grid(axis="y", alpha=0.3)

for bar, val in zip(bars4, f1_sorted):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8,
            f"{val:.1f}", ha="center", va="bottom", fontsize=7, fontweight="bold", color="#c0392b")

save_path = os.path.join(EVAL_DIR, "per_class_metrics.png")
plt.tight_layout()
plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
plt.close()
print(f"Chart saved: {save_path}")
print("Done!")
