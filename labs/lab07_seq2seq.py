"""
Lab 07 · 第 7 讲：条件语言模型（seq2seq）
对应课程：7.1 / 7.2 条件语言模型

任务：把一个数字串**倒过来**。比如 "3 1 4 1 5" → "5 1 4 1 3"。
为什么用这个任务：它是"条件语言模型"的最小可验证版本——
  · 输入序列 → 输出序列（不是分类，是生成）
  · 有唯一正确答案（准确率能算死，不用 BLEU 那种模糊指标）
  · 训练时只见过长度 3–6，测试时故意加长到 13 → 直接暴露泛化上限

本实验要证明三件事：
  A. 编码器把整句压成一个固定长度向量 h（"信息瓶颈"）
  B. 在训练长度内准确率接近 100%，超出训练长度立刻崩——因为全句信息都挤在 h 里
  C. teacher forcing 是怎么算损失的（和推理时的自由运行不一样，这叫 exposure bias）

跑：python3 labs/lab07_seq2seq.py
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import DEVICE, Timer, count_params, header, seed_all

seed_all(42)
PAD, SOS, EOS = 0, 1, 2
DIGITS = list("0123456789")
stoi = {c: i + 3 for i, c in enumerate(DIGITS)}
stoi["<pad>"], stoi["<sos>"], stoi["<eos>"] = PAD, SOS, EOS
itos = {v: k for k, v in stoi.items()}
V = len(stoi)

DIM, HID = 32, 96
BATCH, EPOCHS, LR = 64, 40, 1e-2
TRAIN_LEN = (3, 6)


def make_batch(lengths, bs, rng):
    """按给定长度分布造一批样本。"""
    srcs, tgts = [], []
    for _ in range(bs):
        L = int(rng.integers(lengths[0], lengths[1] + 1))
        s = [stoi[c] for c in rng.choice(DIGITS, L)]
        srcs.append(s)
        tgts.append(list(reversed(s)))
    S = max(len(s) for s in srcs)
    T = max(len(t) for t in tgts) + 1
    src = torch.full((bs, S), PAD, dtype=torch.long)
    tgt_in = torch.full((bs, T), PAD, dtype=torch.long)
    tgt_out = torch.full((bs, T), PAD, dtype=torch.long)
    for i, (s, t) in enumerate(zip(srcs, tgts)):
        src[i, :len(s)] = torch.tensor(s)
        tgt_in[i, 0] = SOS
        tgt_in[i, 1:1 + len(t)] = torch.tensor(t)
        tgt_out[i, :len(t)] = torch.tensor(t)
        tgt_out[i, len(t)] = EOS
    return src, tgt_in, tgt_out


header("L7-0", "任务与数据")
rng = np.random.default_rng(0)
src, tin, tout = make_batch(TRAIN_LEN, 4, rng)
for i in range(2):
    print(f"[L7-0] src={[itos[int(x)] for x in src[i] if x != PAD]} "
          f"tgt={[itos[int(x)] for x in tout[i] if x != PAD]}")
print(f"[L7-0] 词表={V}（10 个数字 + 3 个特殊符）训练长度={TRAIN_LEN}")


# ============================================================ 模型
header("L7-A", "编码器-解码器（无注意力）：整句压成一个向量")


class Encoder(nn.Module):
    def __init__(self, V, dim, hid):
        super().__init__()
        self.emb = nn.Embedding(V, dim, padding_idx=PAD)
        self.gru = nn.GRU(dim, hid, batch_first=True)

    def forward(self, x):
        # pack_padded_sequence：pad 不进入循环，最后的 h 才是"最后一个真词"的状态
        # 不做这一步，句长分布一变（推理时 batch 内全等长）就崩——这是最常见的坑
        lens = (x != PAD).sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            self.emb(x), lens, batch_first=True, enforce_sorted=False)
        packed_out, h = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=x.size(1))
        return out, h[-1]                     # out 后面第 8 讲要用


class Decoder(nn.Module):
    def __init__(self, V, dim, hid):
        super().__init__()
        self.emb = nn.Embedding(V, dim, padding_idx=PAD)
        self.cell = nn.GRUCell(dim, hid)
        self.out = nn.Linear(hid, V)

    def step(self, y_prev, h):
        h = self.cell(self.emb(y_prev), h)
        return self.out(h), h


class Seq2Seq(nn.Module):
    def __init__(self, V, dim, hid):
        super().__init__()
        self.enc = Encoder(V, dim, hid)
        self.dec = Decoder(V, dim, hid)

    def forward(self, src, tgt_in, teacher=True):
        _, h = self.enc(src)                  # 唯一的"接口"：一个 (B,hid) 向量
        logits = []
        y = tgt_in[:, 0]                      # 第 0 步吃 <sos>
        T = tgt_in.size(1)
        for t in range(T):
            o, h = self.dec.step(y, h)
            logits.append(o)                  # 第 t 步预测第 t 个目标词
            # ★ 易错点：下一步该吃 tgt_in[t+1]（也就是第 t 个目标词），
            #   写成 tgt_in[t] 就错位一格——训练 loss 照样能降到 0，
            #   但推理时第一步就崩（我第一版就是这么错的）
            if t + 1 < T:
                y = tgt_in[:, t + 1] if teacher else o.argmax(-1)
        return torch.stack(logits, 1)


model = Seq2Seq(V, DIM, HID).to(DEVICE)
print(f"[L7-A] 参数量={count_params(model)}  编码器输出维度={HID}（这就是信息瓶颈的宽度）")

opt = torch.optim.Adam(model.parameters(), lr=LR)


def train():
    rng = np.random.default_rng(1)
    for ep in range(1, EPOCHS + 1):
        model.train()
        tot, n = 0.0, 0
        for _ in range(4000 // BATCH):
            src, tin, tout = make_batch(TRAIN_LEN, BATCH, rng)
            logits = model(src.to(DEVICE), tin.to(DEVICE))
            loss = F.cross_entropy(logits.reshape(-1, V), tout.to(DEVICE).reshape(-1),
                                   ignore_index=PAD)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item(); n += 1
        if ep % 4 == 0 or ep == 1:
            print(f"[L7-A] epoch={ep:>2} train_loss={tot / n:.4f}")


def cut(ids):
    """到 EOS 为止，去掉 pad 与特殊符——两侧用同一把尺子。"""
    out = []
    for x in ids:
        x = int(x)
        if x == EOS:
            break
        if x in (PAD, SOS):
            continue
        out.append(x)
    return out


@torch.no_grad()
def evaluate(L, n=200, seed=99):
    """自由运行（不用 teacher forcing）：一步步把自己的输出喂回去。"""
    model.eval()
    rng = np.random.default_rng(seed)
    correct = 0
    pos_hit = pos_all = 0
    for _ in range(n // 20):
        src, _, tout = make_batch((L, L), 20, rng)
        _, h = model.enc(src.to(DEVICE))
        y = torch.full((20,), SOS, dtype=torch.long, device=DEVICE)
        outs = []
        for _ in range(L + 2):
            o, h = model.dec.step(y, h)
            y = o.argmax(-1)
            outs.append(y)
        pred = torch.stack(outs, 1).cpu()
        for i in range(20):
            correct += int(cut(pred[i]) == cut(tout[i]))
            # 位置准确率：不看"停没停"，只比前 L 个位置（衡量信息有没有被压坏）
            p, g = cut(pred[i]), cut(tout[i])
            pos_hit += sum(1 for k in range(min(len(g), len(p))) if p[k] == g[k])
            pos_all += len(g)
    return correct / (n // 20 * 20), pos_hit / max(pos_all, 1)


@torch.no_grad()
def tf_acc(L, n=200, seed=77):
    """给定正确前文（teacher forcing）时逐位准确率：
    它把『记不住』和『停不下来』两件事分开——这是看信息瓶颈的唯一干净指标。"""
    model.eval()
    rng = np.random.default_rng(seed)
    hit = tot = 0
    for _ in range(n // 20):
        src, tin, tout = make_batch((L, L), 20, rng)
        pred = model(src.to(DEVICE), tin.to(DEVICE), teacher=True).argmax(-1).cpu()
        m = tout != PAD
        hit += int((pred[m] == tout[m]).sum())
        tot += int(m.sum())
    return hit / max(tot, 1)


with Timer() as tm:
    train()
print(f"[L7-A] 训练耗时={tm.sec:.1f}s")

header("L7-B", "准确率 vs 序列长度（训练只见过 3–6）")
print(f"[L7-B] {'长度':>4} {'训练过':>6} {'整句':>8} {'自由运行位置':>12} {'给定前文位置':>12}")
accs, pos, tf = {}, {}, {}
for L in (3, 4, 5, 6, 7, 8, 10, 13):
    a, pa = evaluate(L)
    t = tf_acc(L)
    accs[L], pos[L], tf[L] = a, pa, t
    print(f"[L7-B] {L:>4} {'是' if TRAIN_LEN[0] <= L <= TRAIN_LEN[1] else '否':>6} "
          f"{a * 100:>7.1f}% {pa * 100:>11.1f}% {t * 100:>11.1f}%")
print("[L7-B] 三列的区别：整句=全对且停对；自由运行位置=自己喂自己，不看停；"
      "给定前文=每一步都喂正确前文，只看『这个位置编码住没有』")
print("[L7-B] L7-METRICS " + str({k: (round(v[0], 3), round(v[1], 3)) for k, v in
                                    {L: (accs[L], tf[L]) for L in accs}.items()}))
print("[L7-B] 整句 = 全对才算对（含「该停了」）；位置 = 逐位比，不看停不停")

header("L7-C", "把输出拆开看：错在哪")
rng = np.random.default_rng(5)
src, _, tout = make_batch((10, 10), 2, rng)
with torch.no_grad():
    _, h = model.enc(src.to(DEVICE))
    y = torch.full((2,), SOS, dtype=torch.long, device=DEVICE)
    outs = []
    for _ in range(12):
        o, h = model.dec.step(y, h)
        y = o.argmax(-1)
        outs.append(y)
    pred = torch.stack(outs, 1).cpu()
for i in range(2):
    print(f"[L7-C] 输入 {[itos[int(x)] for x in src[i]]}")
    print(f"[L7-C] 期望 {[itos[int(x)] for x in cut(tout[i])]}")
    print(f"[L7-C] 实际 {[itos[int(x)] for x in cut(pred[i])]}")

print("\n[L7] 结论：")
print("[L7]   seq2seq = 编码器读完整句 → 一个向量 → 解码器按这个向量生成")
print(f"[L7]   训练长度内 {accs[6] * 100:.0f}%，长度 13 掉到 {accs[13] * 100:.0f}%——")
print("[L7]   因为 13 个数字的信息必须全塞进同一个 %d 维向量，塞不下就丢" % HID)
print("[L7]   下一讲（注意力）就是来砸这个瓶颈的：不再压成一个向量，而是每步回去看")
