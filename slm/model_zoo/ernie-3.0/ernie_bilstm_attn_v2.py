"""
ERNIE 3.0 + BiLSTM + Attention 文本分类 (v2)
数据集：THUCNews_split_2000（本地14类中文新闻）
"""
import os
import paddle
import paddle.nn as nn
from paddle.io import Dataset, DataLoader, BatchSampler
from paddlenlp.transformers import ErnieTokenizer, ErnieModel

# ==================== 预训练模型 ====================
model_name = "ernie-3.0-nano-zh"
tokenizer = ErnieTokenizer.from_pretrained(model_name)
ernie = ErnieModel.from_pretrained(model_name)

DATA_ROOT = r"E:\深度学习实践课程文档\PaddleNLP\THUCNews_split_2000"

# ==================== 数据集 ====================
class THUCNewsDataset(Dataset):
    def __init__(self, data_dir, tokenizer, max_seq_len, split="train"):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.samples = []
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
        with open(fpath, "r", encoding="utf-8") as f:
            text = f.read().strip()
        text = text.replace("　", " ").replace("\xa0", " ")
        if len(text) > self.max_seq_len * 3:
            text = text[:self.max_seq_len * 3]
        encoded = self.tokenizer(
            text, max_seq_len=self.max_seq_len,
            pad_to_max_seq_len=True, truncation=True,
        )
        return (
            paddle.to_tensor(encoded["input_ids"], dtype="int64"),
            paddle.to_tensor(encoded["token_type_ids"], dtype="int64"),
            paddle.to_tensor(label, dtype="int64"),
        )

# ==================== 加载数据集 ====================
train_ds = THUCNewsDataset(DATA_ROOT, tokenizer, max_seq_len=128, split="train")
test_ds = THUCNewsDataset(DATA_ROOT, tokenizer, max_seq_len=128, split="test")

# ==================== 数据加载器 ====================
train_batch_sampler = BatchSampler(train_ds, batch_size=16, shuffle=True)
train_loader = DataLoader(train_ds, batch_sampler=train_batch_sampler, num_workers=4)
test_batch_sampler = BatchSampler(test_ds, batch_size=16, shuffle=False)
test_loader = DataLoader(test_ds, batch_sampler=test_batch_sampler, num_workers=4)

# ==================== 注意力层 ====================
class Attention(nn.Layer):
    def __init__(self, hidden_size):
        super().__init__()
        self.linear = nn.Linear(hidden_size, 1)

    def forward(self, lstm_out):
        attn_weight = self.linear(lstm_out)
        attn_weight = nn.functional.softmax(attn_weight, axis=1)
        out = lstm_out * attn_weight
        out = paddle.sum(out, axis=1)
        return out

# ==================== 整体模型 ====================
class ErnieBiLSTMAttention(nn.Layer):
    def __init__(self, ernie_model, num_classes=14, dropout=0.5):
        super().__init__()
        self.ernie = ernie_model
        self.dropout = nn.Dropout(dropout)
        self.bilstm = nn.LSTM(
            input_size=312, hidden_size=128, num_layers=1,
            direction="bidirectional", dropout=dropout
        )
        self.attention = Attention(hidden_size=256)
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, input_ids, token_type_ids):
        ernie_out, _ = self.ernie(input_ids, token_type_ids)
        ernie_out = self.dropout(ernie_out)
        lstm_out, _ = self.bilstm(ernie_out)
        attn_out = self.attention(lstm_out)
        logits = self.classifier(attn_out)
        return logits

# ==================== 训练 ====================
paddle.set_device("gpu" if paddle.is_compiled_with_cuda() else "cpu")
print(f"Device: {paddle.get_device()}")

model = ErnieBiLSTMAttention(ernie, num_classes=14, dropout=0.5)
criterion = nn.CrossEntropyLoss()
optimizer = paddle.optimizer.AdamW(learning_rate=1e-3, parameters=model.parameters())
scaler = paddle.amp.GradScaler(init_loss_scaling=1024)

epochs = 2
for epoch in range(epochs):
    model.train()
    total_loss = 0
    for batch in train_loader:
        input_ids, token_type_ids, label = batch
        with paddle.amp.auto_cast(custom_black_list={"layer_norm", "softmax"}):
            logits = model(input_ids, token_type_ids)
            loss = criterion(logits, label)
        scaled = scaler.scale(loss)
        scaled.backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.clear_grad()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}, Train Loss: {total_loss/len(train_loader):.4f}")

    model.eval()
    acc_num = 0
    with paddle.no_grad():
        for batch in test_loader:
            input_ids, token_type_ids, label = batch
            with paddle.amp.auto_cast(custom_black_list={"layer_norm", "softmax"}):
                logits = model(input_ids, token_type_ids)
            pred = paddle.argmax(logits, axis=1)
            acc_num += paddle.sum(pred == label).item()
    acc = acc_num / len(test_ds)
    print(f"Epoch {epoch+1}, Test Acc: {acc:.4f}")
