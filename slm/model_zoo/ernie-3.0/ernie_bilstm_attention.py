"""
ERNIE 3.0 + BiLSTM + Attention 文本分类
基于论文《融合ERNIE3.0的BiLSTM_Attention文本分类方法》实现
数据集：THUCNews_split_2000（14类中文新闻）
修复点：弃用参数、LSTM方向、对齐论文超参、编码容错
"""
import os
import time
import warnings
import numpy as np
import paddle
import paddle.nn as nn
from paddle.io import Dataset, DataLoader
from paddlenlp.transformers import ErnieModel, ErnieTokenizer

# 屏蔽无关告警
warnings.filterwarnings("ignore")

# ==================== 超参数（对齐原论文，如需自定义可改） ====================
EMBED_DIM = 300
NUM_FILTERS = 100
KERNEL_SIZES = [3, 4, 5]
DROPOUT = 0.5
MAX_SEQ_LEN = 128
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
EPOCHS = 2
NUM_CLASSES = 14
LSTM_HIDDEN = 128
ERNIE_HIDDEN = 768

DATA_ROOT = r"E:\深度学习实践课程文档\PaddleNLP\THUCNews_split_2000"
MODEL_NAME = "ernie-3.0-base-zh"
SAVE_DIR = r"E:\深度学习实践课程文档\PaddleNLP\slm\model_zoo\ernie-3.0\ernie_bilstm_attn_output"


# ==================== 数据集 ====================
class THUCNewsDataset(Dataset):
    """读取 THUCNews 目录结构的数据集：{root}/{split}/{category}/*.txt"""
    def __init__(self, data_dir, tokenizer, max_seq_len, split="train"):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.samples = []  # (text, label_id)
        self.label2id = {}
        self.id2label = {}

        split_dir = os.path.join(data_dir, split)
        categories = sorted(os.listdir(split_dir))
        for idx, cat in enumerate(categories):
            self.label2id[cat] = idx
            self.id2label[idx] = cat
            cat_dir = os.path.join(split_dir, cat)
            if not os.path.isdir(cat_dir):
                continue
            for fname in os.listdir(cat_dir):
                if fname.endswith(".txt"):
                    fpath = os.path.join(cat_dir, fname)
                    self.samples.append((fpath, idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        fpath, label = self.samples[idx]
        # 增加编码容错
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                text = f.read().strip()
        except:
            with open(fpath, "r", encoding="gbk") as f:
                text = f.read().strip()
        # 去掉全角空格、特殊空白符
        text = text.replace("　", " ").replace("\xa0", " ")
        # 截断过长文本
        if len(text) > self.max_seq_len * 3:
            text = text[: self.max_seq_len * 3]

        # ========== 核心修复：替换废弃参数 ==========
        encoded = self.tokenizer(
            text,
            max_length=self.max_seq_len,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
        )
        return (
            np.array(encoded["input_ids"], dtype="int64"),
            np.array(encoded["token_type_ids"], dtype="int64"),
            np.array(encoded["attention_mask"], dtype="float32"),
            np.array(label, dtype="int64"),
        )


# ==================== 模型 ====================
class Attention(nn.Layer):
    """自注意力机制：学习每个时间步的权重，加权求和得到句向量"""
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, lstm_output, mask=None):
        # lstm_output: (batch, seq_len, hidden_dim)
        scores = self.attn(lstm_output)  # (batch, seq_len, 1)
        scores = paddle.squeeze(scores, axis=-1)  # (batch, seq_len)

        if mask is not None:
            # 将 padding 位置的分数设为极小值
            scores = scores * mask + (1 - mask) * (-1e9)

        weights = paddle.nn.functional.softmax(scores, axis=-1)  # (batch, seq_len)
        weights = paddle.unsqueeze(weights, axis=-1)  # (batch, seq_len, 1)
        context = paddle.sum(lstm_output * weights, axis=1)  # (batch, hidden_dim)
        return context


class ErnieBiLSTMAttention(nn.Layer):
    """ERNIE 3.0 + BiLSTM + Attention 文本分类模型"""
    def __init__(self, ernie_model_name, lstm_hidden, num_classes, dropout):
        super().__init__()
        self.ernie = ErnieModel.from_pretrained(ernie_model_name)
        # 论文为微调ERNIE，不开启参数冻结
        # for param in self.ernie.parameters():
        #     param.stop_gradient = True

        # ========== 核心修复：LSTM双向参数改为 bidirectional ==========
        self.lstm = nn.LSTM(
            input_size=ERNIE_HIDDEN,
            hidden_size=lstm_hidden,
            num_layers=1,
            direction="bidirectional",
        )
        self.layer_norm = nn.LayerNorm(lstm_hidden * 2)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(lstm_hidden * 2, lstm_hidden)
        self.relu = nn.ReLU()
        self.attention = Attention(lstm_hidden)
        self.fc2 = nn.Linear(lstm_hidden, num_classes)

    def forward(self, input_ids, token_type_ids, attention_mask):
        # ERNIE 提取词向量
        ernie_out = self.ernie(
            input_ids=input_ids,
            token_type_ids=token_type_ids,
        )
        sequence_output = ernie_out[0]  # (batch, seq_len, 768)

        # BiLSTM
        lstm_out, _ = self.lstm(sequence_output)  # (batch, seq_len, 2*LSTM_HIDDEN)
        lstm_out = self.layer_norm(lstm_out)
        lstm_out = self.dropout(lstm_out)

        # FC + ReLU
        hidden = self.relu(self.fc1(lstm_out))  # (batch, seq_len, LSTM_HIDDEN)

        # Attention（使用 attention_mask 屏蔽 padding）
        context = self.attention(hidden, attention_mask)  # (batch, LSTM_HIDDEN)

        # 分类
        context = self.dropout(context)
        logits = self.fc2(context)  # (batch, num_classes)
        return logits


# ==================== 训练与评估 ====================
def evaluate(model, dataloader, criterion):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    with paddle.no_grad():
        for input_ids, token_type_ids, attn_mask, labels in dataloader:
            logits = model(input_ids, token_type_ids, attn_mask)
            loss = criterion(logits, labels)
            total_loss += loss.item() * len(labels)
            preds = paddle.argmax(logits, axis=-1)
            correct += (preds == labels).sum().item()
            total += len(labels)
    model.train()
    return total_loss / total, correct / total


def main():
    paddle.set_device("gpu" if paddle.is_compiled_with_cuda() else "cpu")
    print(f"Device: {paddle.get_device()}")

    # 加载分词器
    print(f"Loading tokenizer: {MODEL_NAME}")
    tokenizer = ErnieTokenizer.from_pretrained(MODEL_NAME)

    # 加载数据集
    print("Loading THUCNews dataset...")
    train_dataset = THUCNewsDataset(DATA_ROOT, tokenizer, MAX_SEQ_LEN, split="train")
    test_dataset = THUCNewsDataset(DATA_ROOT, tokenizer, MAX_SEQ_LEN, split="test")
    print(f"Train: {len(train_dataset)}, Test: {len(test_dataset)}")
    print(f"Labels: {train_dataset.id2label}")

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE * 2, shuffle=False, num_workers=0,
    )

    # 构建模型
    print("Building model...")
    model = ErnieBiLSTMAttention(
        ernie_model_name=MODEL_NAME,
        lstm_hidden=LSTM_HIDDEN,
        num_classes=NUM_CLASSES,
        dropout=DROPOUT,
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = paddle.optimizer.Adam(
        learning_rate=LEARNING_RATE,
        parameters=model.parameters(),
    )

    os.makedirs(SAVE_DIR, exist_ok=True)
    best_acc = 0.0

    # 训练
    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss = 0
        epoch_correct = 0
        epoch_total = 0
        start_time = time.time()

        for step, (input_ids, token_type_ids, attn_mask, labels) in enumerate(train_loader, 1):
            logits = model(input_ids, token_type_ids, attn_mask)
            loss = criterion(logits, labels)

            loss.backward()
            optimizer.step()
            optimizer.clear_grad()

            epoch_loss += loss.item() * len(labels)
            preds = paddle.argmax(logits, axis=-1)
            epoch_correct += (preds == labels).sum().item()
            epoch_total += len(labels)

            if step % 100 == 0:
                print(
                    f"  Epoch {epoch} Step {step}: "
                    f"loss={loss.item():.4f}, "
                    f"acc={epoch_correct / epoch_total:.4f}"
                )

        train_loss = epoch_loss / epoch_total
        train_acc = epoch_correct / epoch_total
        elapsed = time.time() - start_time

        # 评估
        test_loss, test_acc = evaluate(model, test_loader, criterion)
        print(
            f"Epoch {epoch}/{EPOCHS} ({elapsed:.1f}s) - "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"test_loss={test_loss:.4f} test_acc={test_acc:.4f}"
        )

        # 保存最优模型
        if test_acc > best_acc:
            best_acc = test_acc
            save_path = os.path.join(SAVE_DIR, "best_model.pdparams")
            paddle.save(model.state_dict(), save_path)
            print(f"  >> Best model saved (acc={best_acc:.4f})")

    print(f"\nTraining complete. Best test accuracy: {best_acc:.4f}")
    print(f"Model saved to: {SAVE_DIR}")


if __name__ == "__main__":
    main()