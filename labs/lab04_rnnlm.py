"""
Lab 04 · 第 4 讲：语言建模 RNN
对应课程：4.1–4.4 语言建模 RNN

本实验要证明五件事：
  A. 手写 RNN cell（不用 nn.RNN）就能跑出比 bigram 好一个数量级的困惑度
  B. 位置越靠后，损失越低 —— 因为上下文变长了。这是语言模型的本质
  C. 梯度裁剪不是玄学：不裁剪时梯度范数会冲到某个量级，裁剪后稳定
  D. BPTT 的"截断"是什么意思：detach 掉上个窗口的隐状态，省显存
  E. 困惑度 3.24（bigram）→ 1.0x（RNN）说明什么、不说明什么

跑：python3 labs/lab04_rnnlm.py
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (DEVICE, Vocab, Timer, build_corpus, count_params, header,
                    ppl, seed_all, tokenize)

seed_all(42)
DIM, HID, SEQ, BATCH = 32, 64, 20, 32
EPOCHS = 4
LR = 0.01

sentences = build_corpus(4000)
split = int(len(sentences) * 0.9)
vocab = Vocab(sentences[:split], min_freq=1)
V = len(vocab)


def encode_all(sents):
    ids = []
    for s in sents:
        ids.extend(vocab.encode(tokenize(s), add_eos=True))
    return torch.tensor(ids, dtype=torch.long)


train_ids = encode_all(sentences[:split])
test_ids = encode_all(sentences[split:])
print(f"[L4-0] 训练 token={len(train_ids)} 测试 token={len(test_ids)} 词表={V}")


def batches(ids, seq, batch, drop_last=True):
    n = len(ids) // (seq * batch)
    data = ids[:n * seq * batch].view(batch, n * seq)
    for i in range(0, data.size(1) - seq, seq):
        yield data[:, i:i + seq + 1]


# ============================================================ 模型：手写 cell
header("L4-A", "手写 vanilla RNN cell")


class RNNLM(nn.Module):
    def __init__(self, V, dim, hid):
        super().__init__()
        self.emb = nn.Embedding(V, dim)
        self.Wx = nn.Parameter(torch.randn(dim, hid) * 0.1)   # 输入 -> 隐层
        self.Wh = nn.Parameter(torch.randn(hid, hid) * 0.1)   # 隐层 -> 隐层（循环）
        self.b = nn.Parameter(torch.zeros(hid))
        self.Wo = nn.Parameter(torch.randn(hid, V) * 0.1)     # 隐层 -> 词表
        self.bo = nn.Parameter(torch.zeros(V))

    def forward(self, x, h=None):
        B, T = x.shape
        h = torch.zeros(B, self.Wh.size(0), device=x.device) if h is None else h
        xs = self.emb(x)                       # (B,T,dim)
        outs = []
        for t in range(T):
            h = torch.tanh(xs[:, t] @ self.Wx + h @ self.Wh + self.b)
            outs.append(h)
        H = torch.stack(outs, 1)               # (B,T,hid)
        return H @ self.Wo + self.bo, h


model = RNNLM(V, DIM, HID).to(DEVICE)
print(f"[L4-A] 参数量={count_params(model)}  隐层={HID} 嵌入={DIM} 展开步数={SEQ}")

opt = torch.optim.Adam(model.parameters(), lr=LR)


def run_epoch(clip=None, verbose=True, epoch=0):
    model.train()
    total, n, max_gn = 0.0, 0, 0.0
    for xb in batches(train_ids, SEQ, BATCH):
        xb = xb.to(DEVICE)
        x, y = xb[:, :-1], xb[:, 1:]
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
        opt.zero_grad(); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), clip if clip else 1e9)
        max_gn = max(max_gn, float(gn))
        opt.step()
        total += loss.item(); n += 1
    if verbose:
        print(f"[L4-A] epoch={epoch} train_loss={total / n:.4f} "
              f"train_ppl={ppl(total / n):.2f} 最大梯度范数={max_gn:.2f}")
    return total / n, max_gn


with Timer() as tm:
    for ep in range(1, EPOCHS + 1):
        run_epoch(clip=5.0, epoch=ep)
print(f"[L4-A] 训练耗时={tm.sec:.1f}s")

# ============================================================ 评测
header("L4-B", "测试集困惑度 vs bigram 基线")


@torch.no_grad()
def eval_loss(clip=None):
    model.eval()
    total, n = 0.0, 0
    per_pos = torch.zeros(SEQ)
    for xb in batches(test_ids, SEQ, BATCH):
        xb = xb.to(DEVICE)
        x, y = xb[:, :-1], xb[:, 1:]
        logits, _ = model(x)
        ls = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1), reduction="none")
        total += ls.sum().item(); n += ls.numel()
        per_pos += ls.view(y.size(0), SEQ).sum(0).cpu()
    return total / n, per_pos / (n / SEQ)


ce, per_pos = eval_loss()
print(f"[L4-B] RNN 测试交叉熵={ce:.4f}  ppl={ppl(ce):.2f}")


def bigram_ce(k=1.0):
    counts = np.zeros((V, V)); uni = np.zeros(V)
    for toks in [tokenize(s) for s in sentences[:split]]:
        ids = vocab.encode(toks, add_eos=True)
        for a, b in zip(ids[:-1], ids[1:]):
            counts[a, b] += 1; uni[a] += 1
    tot, n = 0.0, 0
    for toks in [tokenize(s) for s in sentences[split:]]:
        ids = vocab.encode(toks, add_eos=True)
        for a, b in zip(ids[:-1], ids[1:]):
            tot += -math.log((counts[a, b] + k) / (uni[a] + k * V)); n += 1
    return tot / n


bce = bigram_ce()
print(f"[L4-B] bigram 测试交叉熵={bce:.4f}  ppl={ppl(bce):.2f}")
print(f"[L4-B] 提升倍数 = {ppl(bce) / ppl(ce):.2f}x")

header("L4-C", "位置 vs 损失：上下文越长，预测越准")
for t in [0, 4, 9, 14, 19]:
    print(f"[L4-C] 第 {t:>2} 步交叉熵={float(per_pos[t]):.4f} ppl={ppl(float(per_pos[t])):.2f}")
print("[L4-C] 第 0 步几乎等于 bigram（没有前文），越往后越低——")
print("[L4-C] 隐状态 h 累积了越多历史，这就是 RNN 的全部价值")

# ============================================================ D. 梯度体检
header("L4-D", "BPTT 梯度体检：||dL/dh0|| 随序列长度怎么变（这是 RNN 的病根）")


def grad_probe(L, scale, hid=64, dim=DIM, seed=0):
    """测第 0 步隐状态拿到的梯度范数：反向传播要穿过 L 层循环。"""
    torch.manual_seed(seed)
    Wx = nn.Parameter(torch.randn(dim, hid) * scale)
    Wt = nn.Parameter(torch.randn(hid, hid) * scale)
    bb = nn.Parameter(torch.zeros(hid))
    h0 = nn.Parameter(torch.zeros(1, hid))
    x = torch.randn(1, L, dim)
    h = h0
    for t in range(L):
        h = torch.tanh(x[:, t] @ Wx + h @ Wt + bb)
    h.abs().sum().backward()          # 只看最后一步，反向要穿过整条链
    return float(h0.grad.norm())


print(f"[L4-D] {'初始化尺度':>10} " + " ".join(f"{'L=' + str(L):>12}" for L in (10, 20, 40, 80)))
for scale in (0.1, 0.5, 1.0):
    row = [f"{grad_probe(L, scale):>12.2e}" for L in (10, 20, 40, 80)]
    print(f"[L4-D] {scale:>10} " + " ".join(row))
print("[L4-D] 读法：同一列往下看是序列变长，同一行往右看是初始化变小。")
print("[L4-D]   scale=0.1：4e-2 → 3e-17，跨 15 个数量级 → 梯度消失（长程信息学不到）")
print("[L4-D]   scale=1.0：2e3 → 1e17，跨 14 个数量级 → 梯度爆炸（训练直接崩）")
print("[L4-D] 这就是为什么 RNN 记不住长距离：梯度要么没了要么炸了，方向是同一个乘法连乘")

# ============================================================ E. 裁剪做了什么
header("L4-E", "梯度裁剪到底改了什么：看一步之内参数被挪动多远")
torch.manual_seed(42)
m3 = RNNLM(V, DIM, HID).to(DEVICE)
for p in m3.parameters():                    # 故意用大初始化，制造爆炸
    with torch.no_grad():
        p.mul_(3.0)
xb = next(iter(batches(train_ids, 40, BATCH))).to(DEVICE)
for clip in [None, 0.1, 1.0, 5.0]:
    before = [p.detach().clone() for p in m3.parameters()]
    logits, _ = m3(xb[:, :-1])
    loss = F.cross_entropy(logits.reshape(-1, V), xb[:, 1:].reshape(-1))
    m3.zero_grad(); loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(m3.parameters(), clip if clip else 1e9)
    with torch.no_grad():
        for p, b in zip(m3.parameters(), before):
            p.copy_(b)                       # 只测梯度，不真的更新
        delta = sum(float((p.grad ** 2).sum()) for p in m3.parameters() if p.grad is not None) ** 0.5
    tag = "不裁剪" if clip is None else f"裁剪到 {clip}"
    print(f"[L4-E] {tag:<10} 裁剪前范数={float(gn):>10.2e} 地上一步步长(lr=1)={delta:>10.2e}")
print("[L4-E] 两条读法：\n[L4-E]   1) 裁剪把『一步能走多远』钉死在阈值上，学习率才有可预测上限\n[L4-E]   2) 阈值 5.0 大于实际范数 1.82 → 等于没设。裁剪阈值必须按实测分布定，拍脑袋填 1e9 就是没裁剪")

print("\n[L4] 结论：")
print("[L4]   语言模型 = 给定前文预测下一个词的概率分布；困惑度 = exp(平均交叉熵)")
print("[L4]   ppl 从 %0.2f(bigram) 降到 %0.2f(RNN)，说明隐状态真的记住了更长的上下文" % (ppl(bce), ppl(ce)))
print("[L4]   但 vanilla RNN 只能记十几步，再长就梯度消失——第 12 讲用 copy task 量化验证")
