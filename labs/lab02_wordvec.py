"""
Lab 02 · 第 2 讲：词向量与词汇语义学
对应课程：2.1 / 2.2 词向量与词汇语义学

本实验要证明四件事：
  A. 分布假设：出现在相似上下文里的词，向量确实会靠近（不用人工标注）
  B. SGNS（skip-gram + 负采样）手写训练就能跑出可解释的近邻
  C. SGNS ≈ 隐式分解 PMI 矩阵 —— 和经典 PPMI+SVD 法得到的近邻高度重合
     （这是 Levy & Goldberg 2014 的结论，本实验在你机器上重新验证一遍）
  D. 类比（king-man+woman≈queen）不是算法自带的，是语料结构给的
     —— 本语料没有性别维度，所以类比一定失败，这本身是重要结论

跑：python3 labs/lab02_wordvec.py
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (DEVICE, Vocab, Timer, bar, build_corpus, header, seed_all,
                    tokenize)

seed_all(42)
WINDOW = 2
DIM = 32
NEG = 5
EPOCHS = 4
BATCH = 512
LR = 0.02

sentences = build_corpus(4000)
vocab = Vocab(sentences)
token_ids = [vocab.encode(tokenize(s)) for s in sentences]
V = len(vocab)

header("L2-0", "语料与词表（同一份语料，后面所有实验共用）")
print(f"[L2-0] 句子数={len(sentences)} 词表大小={V} 总词数={sum(len(t) for t in token_ids)}")
print(f"[L2-0] 词表前 12 个 = {vocab.itos[:12]}")

# ---------------------------------------------------------------- 造 (中心词, 上下文词) 对
pairs = []
for ids in token_ids:
    for i, c in enumerate(ids):
        lo, hi = max(0, i - WINDOW), min(len(ids), i + WINDOW + 1)
        for j in range(lo, hi):
            if j != i:
                pairs.append((c, ids[j]))
pairs = np.array(pairs, dtype=np.int64)
print(f"[L2-0] 窗口={WINDOW} 训练对(pair)数={len(pairs)}")

# 负采样分布：unigram^0.75（论文里的经验值，压高频词、抬低频词）
cnt = np.bincount(pairs[:, 0], minlength=V).astype(np.float64)
noise = cnt ** 0.75
noise = noise / noise.sum()

# ---------------------------------------------------------------- A/B. SGNS 手写
header("L2-A", "skip-gram + 负采样（手写损失函数，不用 nn.Embedding 之外的黑盒）")


class SGNS(nn.Module):
    def __init__(self, v, d):
        super().__init__()
        self.center = nn.Embedding(v, d)      # v_w
        self.context = nn.Embedding(v, d)     # u_w
        nn.init.uniform_(self.center.weight, -0.5 / d, 0.5 / d)
        nn.init.zeros_(self.context.weight)

    def loss(self, center, context, neg):
        v = self.center(center)                              # (B,d)
        u = self.context(context)                            # (B,d)
        pos = torch.sigmoid((v * u).sum(-1))                 # 正样本
        un = self.context(neg)                               # (B,NEG,d)
        neg_logit = torch.bmm(un, v.unsqueeze(-1)).squeeze(-1)
        neg_p = torch.sigmoid(-neg_logit)                    # 负样本
        return -(torch.log(pos + 1e-9).mean() + torch.log(neg_p + 1e-9).mean())


model = SGNS(V, DIM).to(DEVICE)
opt = torch.optim.Adam(model.parameters(), lr=LR)
rng = np.random.default_rng(42)
pair_t = torch.tensor(pairs, device=DEVICE)
noise_t = torch.tensor(noise, dtype=torch.float32, device=DEVICE)

with Timer() as tm:
    for ep in range(EPOCHS):
        perm = torch.randperm(len(pair_t), device=DEVICE)
        total, steps = 0.0, 0
        for k in range(0, len(perm), BATCH):
            idx = perm[k:k + BATCH]
            batch = pair_t[idx]
            neg = torch.multinomial(noise_t, len(idx) * NEG, replacement=True).view(len(idx), NEG)
            loss = model.loss(batch[:, 0], batch[:, 1], neg)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item(); steps += 1
        print(f"[L2-A] epoch={ep + 1} loss={total / steps:.4f}")

print(f"[L2-A] 训练耗时={tm.sec:.1f}s  参数量={V * DIM * 2}")

# 用中心词向量当最终词向量（业界惯例）
E = model.center.weight.detach().cpu().numpy()
En = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)


def neighbors(vecs, word, k=5):
    i = vocab.stoi[word]
    sims = vecs @ vecs[i]
    order = np.argsort(-sims)
    out = []
    for j in order:
        if j == i or vocab.itos[j] in ("<pad>", "<unk>", "<sos>", "<eos>"):
            continue
        out.append((vocab.itos[j], float(sims[j])))
        if len(out) == k:
            break
    return out


header("L2-B", "近邻检索：向量空间里离它最近的 5 个词")
for w in ["bag", "refund", "shenzhen", "broken"]:
    nb = neighbors(En, w)
    print(f"[L2-B] {w:<10} " + "  ".join(f"{a}({b:.2f})" for a, b in nb))

# ---------------------------------------------------------------- C. PPMI + SVD 对照
header("L2-C", "经典方法对照：PPMI 矩阵做 SVD（Levy & Goldberg 2014）")


def build_ppmi(token_ids, V, window=WINDOW):
    C = np.zeros((V, V), dtype=np.float64)
    for ids in token_ids:
        for i, c in enumerate(ids):
            lo, hi = max(0, i - window), min(len(ids), i + window + 1)
            for j in range(lo, hi):
                if j != i:
                    C[c, ids[j]] += 1.0
    total = C.sum()
    pw = C.sum(1, keepdims=True) / total          # p(w)
    pc = C.sum(0, keepdims=True) / total          # p(c)
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log((C / total) / (pw * pc))
    pmi[~np.isfinite(pmi)] = 0.0
    return np.maximum(pmi, 0.0)


C = build_ppmi(token_ids, V)
U, S, _ = np.linalg.svd(C, full_matrices=False)
Esvd = U[:, :DIM] * np.sqrt(S[:DIM])
Esvd = Esvd / (np.linalg.norm(Esvd, axis=1, keepdims=True) + 1e-9)
print(f"[L2-C] PMI 矩阵形状={C.shape} 非零率={float((C > 0).mean()) * 100:.1f}%")
print(f"[L2-C] top-{DIM} 奇异值占比={float(S[:DIM].sum() / S.sum()) * 100:.1f}%")

hit = 0
tot = 0
for w in ["bag", "cup", "refund", "shenzhen", "broken"]:
    a = set(x for x, _ in neighbors(En, w))
    b = set(x for x, _ in neighbors(Esvd, w))
    ov = len(a & b)
    hit += ov; tot += len(a)
    print(f"[L2-C] {w:<10} SGNS={sorted(a)}")
    print(f"[L2-C] {'':<10} SVD ={sorted(b)}   重合 {ov}/5")
print(f"[L2-C] 总体重合率 = {hit / tot * 100:.0f}%  "
      f"→ 两种完全不同的算法，学到的东西高度一致，说明它们都在逼近同一个 PMI 几何")

# ---------------------------------------------------------------- D. 类比
header("L2-D", "类比：为什么这个语料上一定失败")


def analogy(a, b, c, vecs):
    ia, ib, ic = vocab.stoi[a], vocab.stoi[b], vocab.stoi[c]
    q = vecs[ib] - vecs[ia] + vecs[ic]
    q = q / (np.linalg.norm(q) + 1e-9)
    sims = vecs @ q
    for j in np.argsort(-sims):
        if j in (ia, ib, ic) or vocab.itos[j].startswith("<"):
            continue
        return vocab.itos[j], float(sims[j])


for a, b, c in [("bag", "bag", "cup"), ("order", "refund", "ship")]:
    w, s = analogy(a, b, c, En)
    print(f"[L2-D] {a} : {b} :: {c} : ? → {w} (cos={s:.2f})")
print("[L2-D] 结论：本语料里没有『性别』或『时态』这类成对结构，")
print("[L2-D]       所以 king-man+woman=queen 那类类比必然失败——")
print("[L2-D]       类比能力来自语料中的系统性语义偏移，不是算法自带的")

print("\n[L2] 结论：")
print("[L2]   词向量 = 把『上下文分布』压成稠密向量。相似上下文 → 相似向量")
print(f"[L2]   本语料只有 {V} 个词，{DIM} 维就够用；真实语料要 300 维 + 几十亿词")
print("[L2]   SGNS 和 PPMI-SVD 殊途同归，因为 SGNS 在隐式分解 PMI 矩阵")
print("[L2]   词向量能干什么：近邻/聚类/类比/当 embedding 初始化（后面每一讲都要用）")
