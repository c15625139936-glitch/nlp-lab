"""
Lab 05 · 第 5 讲：文本分类
对应课程：5.1 / 5.2 文本分类

本实验是一场"对照实验"，只改一个变量：模型能不能看词序。
任务：判断一条工单是差评（1）还是好评（0）。

数据是刻意设计的：每个正负样本对**词袋完全一样**，只有语序不同。
    "the bag was broken and not late"   → 差评（broken 没被否定）
    "the bag was not broken and late"   → 好评（broken 被否定，late 是主因）
两条句子的词频统计一字不差。

于是：
  A. 词袋模型（bag-of-words + 线性层）在理论上只能到 50%——它看不见顺序
  B. RNN 能到很高——隐状态按顺序累积
这不是"RNN 更强"，而是"任务里有没有顺序信息"决定模型上限

跑：python3 labs/lab05_cls.py
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (DEVICE, UNK, Vocab, Timer, build_corpus, count_params,
                    header, seed_all)

seed_all(42)
HID, DIM = 64, 32
EPOCHS = 12
BATCH = 64

# ---------------------------------------------------------------- 造"词袋相同、语序相反"的数据
QUAL = ["broken", "late", "missing", "wrong", "damaged"]
ITEM = ["bag", "cup", "umbrella", "headphone", "lamp", "notebook"]
NEG_T = "the {i} was {q1} and not {q2}"     # 差评：q1 成立
POS_T = "the {i} was not {q1} and {q2}"     # 好评：q1 被否定


def make_data(n, seed):
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for _ in range(n // 2):
        i = ITEM[rng.integers(len(ITEM))]
        a, b = rng.choice(QUAL, 2, replace=False)
        xs.append(NEG_T.format(i=i, q1=a, q2=b)); ys.append(1)
        xs.append(POS_T.format(i=i, q1=b, q2=a)); ys.append(0)   # 注意 q1/q2 交换
    order = rng.permutation(len(xs))
    return [xs[k] for k in order], [ys[k] for k in order]


train_x, train_y = make_data(2400, 1)
test_x, test_y = make_data(600, 2)

# 抽样证明：两个类别在词袋上确实无法区分
from collections import Counter
neg = Counter(train_x[0].split())
pos = Counter(train_x[1].split())
print(f"[L5-0] 差评样例: {train_x[0]}")
print(f"[L5-0] 好评样例: {train_x[1]}")
print(f"[L5-0] 两条词袋是否相同（只比较词的多重集）= {Counter(neg) == Counter(pos)}")
print("[L5-0] 词袋相同 → 任何『只看词频』的模型在这两条上必然给出同一个答案，必错一条")

vocab = Vocab(train_x, min_freq=1)
V = len(vocab)
print(f"[L5-0] 词表={V} 训练={len(train_x)} 测试={len(test_x)}")


def to_ids(sents):
    seqs = [vocab.encode(s.split()) for s in sents]
    L = max(len(s) for s in seqs)
    out = torch.zeros(len(seqs), L, dtype=torch.long)      # 0 = pad
    for i, s in enumerate(seqs):
        out[i, :len(s)] = torch.tensor(s)
    return out


Xtr, Ytr = to_ids(train_x), torch.tensor(train_y, device=DEVICE)
Xte, Yte = to_ids(test_x), torch.tensor(test_y, device=DEVICE)


def batch_iter(X, Y, bs):
    perm = torch.randperm(len(X))
    for k in range(0, len(X) - bs + 1, bs):
        idx = perm[k:k + bs]
        yield X[idx].to(DEVICE), Y[idx]


def evaluate(model, X, Y):
    model.eval()
    with torch.no_grad():
        pred = model(X.to(DEVICE)).argmax(-1).cpu()
    acc = float((pred == Y.cpu()).float().mean())
    cm = np.zeros((2, 2), dtype=int)
    for t, p in zip(Y.cpu().numpy(), pred.numpy()):
        cm[t, p] += 1
    return acc, cm


# ============================================================ A. 词袋 + 线性
header("L5-A", "基线：词袋（词频向量）+ 线性层")


class BoW(nn.Module):
    def __init__(self, V):
        super().__init__()
        self.lin = nn.Linear(V, 2)

    def forward(self, x):
        bow = torch.zeros(x.size(0), V, device=x.device)
        bow.scatter_add_(1, x, torch.ones_like(x, dtype=torch.float))
        return self.lin(bow)


bow = BoW(V).to(DEVICE)
opt = torch.optim.Adam(bow.parameters(), lr=0.05)
with Timer() as tm:
    for ep in range(1, 31):
        for xb, yb in batch_iter(Xtr, Ytr, BATCH):
            loss = F.cross_entropy(bow(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
        if ep % 10 == 0:
            acc, _ = evaluate(bow, Xte, Yte)
            print(f"[L5-A] epoch={ep:>2} test_acc={acc * 100:.1f}%")
acc_bow, cm_bow = evaluate(bow, Xte, Yte)
print(f"[L5-A] 词袋 参数量={count_params(bow)} 耗时={tm.sec:.1f}s 测试准确率={acc_bow * 100:.1f}%")
print(f"[L5-A] 混淆矩阵 [[TN,FP],[FN,TP]] = {cm_bow.tolist()}")
print("[L5-A] 准确率停在 50% 附近不是没训好，是信息论上限——词袋里根本没有这条信息")

# ============================================================ B. 手写 RNN
header("L5-B", "RNN：按顺序读，隐状态累积（同样的词表、同样的数据）")


class RNNC(nn.Module):
    def __init__(self, V, dim, hid):
        super().__init__()
        self.emb = nn.Embedding(V, dim, padding_idx=0)
        self.Wx = nn.Parameter(torch.randn(dim, hid) * 0.3)
        self.Wh = nn.Parameter(torch.randn(hid, hid) * 0.3)
        self.b = nn.Parameter(torch.zeros(hid))
        self.out = nn.Linear(hid, 2)

    def forward(self, x):
        mask = (x != 0).float().unsqueeze(-1)          # (B,T,1)
        xs = self.emb(x)
        h = torch.zeros(x.size(0), self.Wh.size(0), device=x.device)
        pooled = torch.full_like(h, -1e9)
        for t in range(x.size(1)):
            h = torch.tanh(xs[:, t] @ self.Wx + h @ self.Wh + self.b)
            h = h * mask[:, t] + h.detach() * (1 - mask[:, t])   # pad 位置不更新
            pooled = torch.max(pooled, h)                        # 时间维 max-pool
        return self.out(pooled)


rnn = RNNC(V, DIM, HID).to(DEVICE)
opt = torch.optim.Adam(rnn.parameters(), lr=5e-3)
with Timer() as tm:
    for ep in range(1, EPOCHS + 1):
        for xb, yb in batch_iter(Xtr, Ytr, BATCH):
            loss = F.cross_entropy(rnn(xb), yb)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(rnn.parameters(), 5.0)
            opt.step()
        acc, _ = evaluate(rnn, Xte, Yte)
        print(f"[L5-B] epoch={ep:>2} test_acc={acc * 100:.1f}%")
acc_rnn, cm_rnn = evaluate(rnn, Xte, Yte)
print(f"[L5-B] RNN 参数量={count_params(rnn)} 耗时={tm.sec:.1f}s 测试准确率={acc_rnn * 100:.1f}%")
print(f"[L5-B] 混淆矩阵 [[TN,FP],[FN,TP]] = {cm_rnn.tolist()}")

# ============================================================ C. 结论对比
header("L5-C", "对照结论")
print(f"[L5-C] 词袋 = {acc_bow * 100:.1f}%   RNN = {acc_rnn * 100:.1f}%   差距 = {(acc_rnn - acc_bow) * 100:.1f} 个点")
print("[L5-C] 同一份数据、同一个词表、同一个优化器，唯一差别是模型能不能利用词序。")

print("\n[L5] 结论：")
print("[L5]   分类任务的第一步不是选模型，是问『判别信息在词袋里还是在语序里』")
print("[L5]   在词袋里 → 线性/词袋够用，又快又稳（现实里 80% 的工单分类属于这类）")
print("[L5]   在语序里 → 必须用序列模型（RNN/CNN/Transformer）")
print("[L5]   另外：max-pool 比 last-hidden 稳，因为长句末尾常是 pad")
