"""
Lab 08 · 第 8 讲：注意力模型
对应课程：8.1 / 8.2 / 8.3 注意力模型

任务还是数字串反转，但这一讲把 Lab07 的模型和"加了注意力的同一个模型"放在**同一个脚本里**，
用完全一样的训练预算各跑一遍。这样才能做 A/B 对照，而不是拿两次不同运行的数硬比。

关键设计：把隐层压到 48 维（Lab07 是 96），让"信息瓶颈"真的卡人。
  · 48 维要记住 8~13 个数字 → 塞不下 → 无注意力模型的准确率应该明显掉
  · 注意力不需要塞进定长向量，每一步回去看 → 应该稳住

跑：python3 labs/lab08_attention.py
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import DEVICE, Timer, count_params, ensure_out, header, seed_all

seed_all(42)
PAD, SOS, EOS = 0, 1, 2
DIGITS = list("0123456789")
stoi = {c: i + 3 for i, c in enumerate(DIGITS)}
stoi["<pad>"], stoi["<sos>"], stoi["<eos>"] = PAD, SOS, EOS
itos = {v: k for k, v in stoi.items()}
V = len(stoi)

DIM, HID = 32, 48
BATCH, EPOCHS, LR = 64, 20, 1e-2
TRAIN_LEN = (3, 8)


def make_batch(lengths, bs, rng):
    srcs, tgts = [], []
    for _ in range(bs):
        L = int(rng.integers(lengths[0], lengths[1] + 1))
        s = [stoi[c] for c in rng.choice(DIGITS, L)]
        srcs.append(s); tgts.append(list(reversed(s)))
    S = max(len(s) for s in srcs)
    T = max(len(t) for t in tgts) + 1
    src = torch.full((bs, S), PAD, dtype=torch.long)
    tin = torch.full((bs, T), PAD, dtype=torch.long)
    tout = torch.full((bs, T), PAD, dtype=torch.long)
    for i, (s, t) in enumerate(zip(srcs, tgts)):
        src[i, :len(s)] = torch.tensor(s)
        tin[i, 0] = SOS
        tin[i, 1:1 + len(t)] = torch.tensor(t)
        tout[i, :len(t)] = torch.tensor(t)
        tout[i, len(t)] = EOS
    return src, tin, tout


def cut(ids):
    out = []
    for x in ids:
        x = int(x)
        if x == EOS:
            break
        if x in (PAD, SOS):
            continue
        out.append(x)
    return out


class Encoder(nn.Module):
    def __init__(self, V, dim, hid):
        super().__init__()
        self.emb = nn.Embedding(V, dim, padding_idx=PAD)
        self.gru = nn.GRU(dim, hid, batch_first=True)

    def forward(self, x):
        lens = (x != PAD).sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            self.emb(x), lens, batch_first=True, enforce_sorted=False)
        po, h = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(
            po, batch_first=True, total_length=x.size(1))
        return out, h[-1]


# ---------------------------------------------------------------- 无注意力
class Plain(nn.Module):
    """编码器把整句压成 h，解码的每一步只看 h 和上一个词。"""

    def __init__(self, V, dim, hid):
        super().__init__()
        self.enc = Encoder(V, dim, hid)
        self.emb = nn.Embedding(V, dim, padding_idx=PAD)
        self.cell = nn.GRUCell(dim, hid)
        self.out = nn.Linear(hid, V)

    def forward(self, src, tin, keep_alpha=False):
        _, h = self.enc(src)
        logits = []
        y = tin[:, 0]
        for t in range(tin.size(1)):
            h = self.cell(self.emb(y), h)
            logits.append(self.out(h))
            if t + 1 < tin.size(1):
                y = tin[:, t + 1]
        return torch.stack(logits, 1)


# ---------------------------------------------------------------- 有注意力
class Attn(nn.Module):
    def __init__(self, V, dim, hid):
        super().__init__()
        self.enc = Encoder(V, dim, hid)
        self.emb = nn.Embedding(V, dim, padding_idx=PAD)
        self.cell = nn.GRUCell(dim, hid)
        self.Wa = nn.Linear(hid, hid, bias=False)
        self.out = nn.Linear(hid * 2, V)

    def _step(self, y, h, enc_out, mask):
        h = self.cell(self.emb(y), h)
        score = torch.bmm(self.Wa(h).unsqueeze(1), enc_out.transpose(1, 2)).squeeze(1)
        score = score / (h.size(-1) ** 0.5)
        score = score.masked_fill(mask == 0, -1e9)
        alpha = F.softmax(score, -1)
        ctx = torch.bmm(alpha.unsqueeze(1), enc_out).squeeze(1)
        return self.out(torch.cat([ctx, h], -1)), h, alpha

    def forward(self, src, tin, keep_alpha=False):
        enc_out, h = self.enc(src)
        mask = (src != PAD).float()
        logits, alphas = [], []
        y = tin[:, 0]
        for t in range(tin.size(1)):
            o, h, a = self._step(y, h, enc_out, mask)
            logits.append(o); alphas.append(a)
            if t + 1 < tin.size(1):
                y = tin[:, t + 1]
        out = torch.stack(logits, 1)
        if keep_alpha:
            return out, torch.stack(alphas, 1)
        return out


# ---------------------------------------------------------------- 两把尺子
def tf_acc(model, L, n=200, seed=77):
    """给定正确前文时的逐位准确率：只看信息有没有被记住，不管会不会停。"""
    model.eval()
    rng = np.random.default_rng(seed)
    hit = tot = 0
    with torch.no_grad():
        for _ in range(n // 20):
            src, tin, tout = make_batch((L, L), 20, rng)
            pred = model(src.to(DEVICE), tin.to(DEVICE)).argmax(-1).cpu()
            m = tout != PAD
            hit += int((pred[m] == tout[m]).sum())
            tot += int(m.sum())
    return hit / max(tot, 1)


def free_acc(model, L, n=200, seed=99):
    """自由运行：整句全对才算对（还要求会停）。"""
    model.eval()
    rng = np.random.default_rng(seed)
    ok = 0
    with torch.no_grad():
        for _ in range(n // 20):
            src, _, tout = make_batch((L, L), 20, rng)
            src = src.to(DEVICE)
            y = torch.full((20,), SOS, dtype=torch.long, device=DEVICE)
            outs = []
            if isinstance(model, Attn):
                enc_out, h = model.enc(src)
                mask = (src != PAD).float()
                for _ in range(L + 2):
                    o, h, _ = model._step(y, h, enc_out, mask)
                    y = o.argmax(-1)
                    outs.append(y)
            else:
                _, h = model.enc(src)
                for _ in range(L + 2):
                    h = model.cell(model.emb(y), h)
                    o = model.out(h)
                    y = o.argmax(-1)
                    outs.append(y)
            pred = torch.stack(outs, 1).cpu()
            for i in range(20):
                ok += int(cut(pred[i]) == cut(tout[i]))
    return ok / (n // 20 * 20)


def train(model, tag, rng_seed=1):
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    rng = np.random.default_rng(rng_seed)
    with Timer() as tm:
        for ep in range(1, EPOCHS + 1):
            model.train()
            tot, n = 0.0, 0
            for _ in range(4000 // BATCH):
                src, tin, tout = make_batch(TRAIN_LEN, BATCH, rng)
                logits = model(src.to(DEVICE), tin.to(DEVICE))
                loss = F.cross_entropy(logits.reshape(-1, V),
                                       tout.to(DEVICE).reshape(-1), ignore_index=PAD)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                tot += loss.item(); n += 1
            if ep % 5 == 0:
                print(f"[{tag}] epoch={ep:>2} train_loss={tot / n:.4f}")
    print(f"[{tag}] 训练耗时={tm.sec:.1f}s")


header("L8-A", "同一份数据、同一个预算，训练两个模型")
plain = Plain(V, DIM, HID).to(DEVICE)
attn = Attn(V, DIM, HID).to(DEVICE)
print(f"[L8-A] 无注意力 参数量={count_params(plain)}")
print(f"[L8-A] 有注意力 参数量={count_params(attn)}  （多出来的只是打分矩阵 Wa 和拼接层）")
print(f"[L8-A] 隐层只有 {HID} 维，训练长度 3–8 —— 这就是人为制造的瓶颈")
train(plain, "L8-plain")
train(attn, "L8-attn")

header("L8-B", "长度泛化对照（训练只见过 3–8）")
print(f"[L8-B] {'长度':>4} {'训练过':>6} | {'无注意力 整句':>12} {'前文位':>8} "
      f"| {'有注意力 整句':>12} {'前文位':>8}")
res = {}
for L in (3, 5, 8, 10, 13):
    p_tf, a_tf = tf_acc(plain, L), tf_acc(attn, L)
    p_fr, a_fr = free_acc(plain, L), free_acc(attn, L)
    res[L] = (p_fr, p_tf, a_fr, a_tf)
    seen = "是" if TRAIN_LEN[0] <= L <= TRAIN_LEN[1] else "否"
    print(f"[L8-B] {L:>4} {seen:>6} | {p_fr * 100:>11.1f}% {p_tf * 100:>7.1f}% | "
          f"{a_fr * 100:>11.1f}% {a_tf * 100:>7.1f}%")
print("[L8-B] 『前文位』= 给定正确前文时的逐位准确率，专门测信息有没有被丢掉")
print(f"[L8-B] 长度 13：无注意力 {res[13][1] * 100:.1f}% → 有注意力 {res[13][3] * 100:.1f}%")

# ============================================================ 注意力矩阵
header("L8-C", "把注意力矩阵画出来：反转任务的权重该落在反对角线")
rng = np.random.default_rng(7)
L = 8
src, tin, tout = make_batch((L, L), 1, rng)
with torch.no_grad():
    _, alpha = attn(src.to(DEVICE), tin.to(DEVICE), keep_alpha=True)
A = alpha[0].detach().cpu().numpy()
print(f"[L8-C] 输入 = {[itos[int(x)] for x in src[0]]}")
print(f"[L8-C] 期望 = {[itos[int(x)] for x in cut(tout[0])]}")
print("[L8-C] 每行=解码一步，每列=一个输入位置；# 表示权重大")
for t in range(min(A.shape[0], L + 1)):
    row = A[t]
    cells = " ".join(f"{v:.2f}" for v in row)
    bars = "".join("#" if v > 0.6 else ("+" if v > 0.25 else ".") for v in row)
    print(f"[L8-C] step{t:>2} | {cells} | {bars}")

d = ensure_out()
np.savetxt(f"{d}/attn_reverse.txt", A, fmt="%.4f")
print(f"[L8-C] 矩阵已存到 out/attn_reverse.txt（行=解码步，列=输入位置）")

print("\n[L8] 结论：")
print(f"[L8]   训练长度内（L=8）：整句 {res[8][0] * 100:.1f}% → {res[8][2] * 100:.1f}%，"
      f"前文位 {res[8][1] * 100:.1f}% → {res[8][3] * 100:.1f}% —— 信息瓶颈被砸开")
print(f"[L8]   超出训练长度（L=13）：{res[13][1] * 100:.1f}% → {res[13][3] * 100:.1f}%，注意力反而更脆")
print("[L8]   原因：它学到的是『解码第 k 步看输入第 S-k 个位置』这种**绝对**对齐，")
print("[L8]         长度一变 S 变了，对齐就整体错位。要外推得用相对位置编码 + 长度覆盖面")
print("[L8]   所以注意力买的是『表达容量』，不买『分布外泛化』——这两件事经常被混为一谈")
print("[L8]   代价：O(T×S) 计算与存储，长序列要稀疏/线性注意力")
