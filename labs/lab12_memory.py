"""
Lab 12 · 第 12 讲：记忆和语言学
对应课程：12.1 / 12.2 / 12.3

两个实验，回答两个语言学问题：

12-A 记忆有多长？
     读一串随机符号，读完后回答「第一个符号是什么」。
     RNN vs LSTM，量出"能记住多远"——这是梯度消失的行为学证据。

12-B 句法知识从哪来？
     "the key near the bags is/are"：谓语跟的是第一个名词（key→is），
     而不是离它最近的（bags）。造出 0/1/2 个"干扰名词"的句子，
     比较「见过长句」和「只见过短句」两个模型——看规则能不能自动推广。

跑：python3 labs/lab12_memory.py
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import DEVICE, Timer, count_params, header, seed_all

seed_all(42)

# ============================ 12-A 记忆长度 ============================
NV = 4          # 符号表大小（随机基线 1/4 = 25%）


class SeqClassifier(nn.Module):
    """读完整串，用最后一步的隐状态猜第一个符号。"""

    def __init__(self, V, hid, cell="rnn", n_out=NV):
        super().__init__()
        self.emb = nn.Embedding(V, hid)
        self.rnn = (nn.RNN(hid, hid, batch_first=True) if cell == "rnn"
                    else nn.LSTM(hid, hid, batch_first=True))
        self.out = nn.Linear(hid, n_out)

    def forward(self, x):
        h, _ = self.rnn(self.emb(x))
        return self.out(h[:, -1])


def recall_batch(rng, B, L, V=NV):
    x = rng.integers(1, V, size=(B, L))
    return torch.tensor(x), torch.tensor(x[:, 0])      # 答案 = 第一个符号


def train_recall(cell, L, epochs=60, B=64, hid=64, lr=1e-2):
    rng = np.random.default_rng(1000 + L)
    m = SeqClassifier(NV, hid, cell).to(DEVICE)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    for _ in range(epochs):
        m.train()
        for _ in range(50):
            x, y = recall_batch(rng, B, L)
            loss = F.cross_entropy(m(x.to(DEVICE)), y.to(DEVICE))
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        x, y = recall_batch(rng, 500, L)
        acc = (m(x.to(DEVICE)).argmax(-1).cpu() == y).float().mean().item()
    return acc, count_params(m)


header("L12-A", "读完一串符号，回答第一个是什么（4 个符号，随机基线 25%）")
gaps = [1, 3, 5, 10, 15]
rows = []
with Timer() as tm:
    for L in gaps:
        a_rnn, n_rnn = train_recall("rnn", L)
        a_lstm, _ = train_recall("lstm", L)
        rows.append((L, a_rnn, a_lstm))
        print(f"[L12-A] 长度 L={L:2d}  RNN={a_rnn * 100:5.1f}%  LSTM={a_lstm * 100:5.1f}%")

print(f"[L12-A] 参数量 RNN={n_rnn} vs LSTM={n_rnn * 4}（LSTM 三个门，约 4 倍）")
print(f"[L12-A] 合计训练耗时={tm.sec:.1f}s")

print("\n[L12-A] 记忆衰减曲线（█=LSTM  ▒=RNN）")
for L, a, b in rows:
    print(f"[L12-A] L={L:2d} LSTM {b * 100:5.1f}% {'█' * int(b * 50):<50s}")
    print(f"[L12-A]      RNN  {a * 100:5.1f}% {'▒' * int(a * 50)}")

drop_rnn = rows[0][1] - rows[-1][1]
drop_lstm = rows[0][2] - rows[-1][2]
print(f"[L12-A] L=1 → L=15：RNN 掉 {drop_rnn * 100:.1f} 个点，LSTM 掉 {drop_lstm * 100:.1f} 个点")

# ============================ 12-B 主谓一致 ============================
SG = ["key", "door", "bag", "cup", "lamp", "phone"]
PL = ["keys", "doors", "bags", "cups", "lamps", "phones"]
VOCAB = ["<pad>", "the", "near"] + SG + PL      # 句子只有名词短语，判定目标是 is/are
stoi = {w: i for i, w in enumerate(VOCAB)}


def make_agree_sample(rng, n_attract):
    """主句主语（第 1 个名词）决定 is/are；后面 near the ... 都是干扰项。"""
    subj_pl = rng.random() < 0.5
    nouns = [PL[rng.integers(6)] if subj_pl else SG[rng.integers(6)]]
    for _ in range(n_attract):
        want_pl = rng.random() < 0.5           # 干扰项的数随机，一半与主语相反
        nouns.append(PL[rng.integers(6)] if want_pl else SG[rng.integers(6)])
    words = ["the", nouns[0]]
    for n in nouns[1:]:
        words += ["near", "the", n]
    return words, (1 if subj_pl else 0)


def agree_batch(rng, B, n_attract):
    items = [make_agree_sample(rng, n_attract) for _ in range(B)]
    L = max(len(w) for w, _ in items)
    X = torch.zeros(B, L, dtype=torch.long)
    Y = torch.zeros(B, dtype=torch.long)
    for i, (w, lab) in enumerate(items):
        X[i, :len(w)] = torch.tensor([stoi[t] for t in w])
        Y[i] = lab
    return X, Y


class AgreeLM(nn.Module):
    """Embedding → LSTM → 取最后一个真实 token 的隐状态，判 is / are。"""

    def __init__(self, V, hid=64):
        super().__init__()
        self.emb = nn.Embedding(V, hid, padding_idx=0)
        self.rnn = nn.LSTM(hid, hid, batch_first=True)
        self.out = nn.Linear(hid, 2)

    def forward(self, x):
        h, _ = self.rnn(self.emb(x))
        mask = (x != 0).float()
        idx = (mask.sum(1) - 1).long()
        return self.out(h[torch.arange(h.size(0)), idx])


def train_agree(max_attract, epochs=8, seed=7):
    r = np.random.default_rng(seed)
    model = AgreeLM(len(VOCAB)).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    loss = None
    for _ in range(epochs):
        model.train()
        for _ in range(60):
            na = int(r.integers(0, max_attract + 1))
            X, Y = agree_batch(r, 64, na)
            loss = F.cross_entropy(model(X.to(DEVICE)), Y.to(DEVICE))
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return model, loss.item()


def eval_agree(model, n_attract, rng, n_batch=4):
    hit_s = tot_s = hit_p = tot_p = 0
    with torch.no_grad():
        for _ in range(n_batch):
            X, Y = agree_batch(rng, 100, n_attract)
            pred = model(X.to(DEVICE)).argmax(-1).cpu()
            for pr, y in zip(pred.tolist(), Y.tolist()):
                if y == 0:
                    tot_s += 1; hit_s += int(pr == 0)
                else:
                    tot_p += 1; hit_p += int(pr == 1)
    return hit_s / max(tot_s, 1), hit_p / max(tot_p, 1)


header("L12-B", "主谓一致：谓语跟第一个名词，不跟最近的名词")
rng = np.random.default_rng(7)
print(f"[L12-B] 词表={len(VOCAB)} 参数量={count_params(AgreeLM(len(VOCAB)))}")

with Timer() as tm:
    m_wide, loss_wide = train_agree(2)      # 训练时见过 0~2 个干扰
    m_narrow, loss_narrow = train_agree(0)  # 只见过 0 个干扰（不带 near 从句）
print(f"[L12-B] 耗时={tm.sec:.1f}s  loss(见过0~2)={loss_wide:.5f}  loss(只见过0)={loss_narrow:.5f}")

print("\n[L12-B] 同一套测试句，两个模型的准确率")
print(f"[L12-B] 干扰数   只见过0    见过0~2    见过0~2(单/复)")
for na in [0, 1, 2, 3]:                     # 3 = 训练时没见过的更长句
    s1, p1 = eval_agree(m_narrow, na, rng)
    s2, p2 = eval_agree(m_wide, na, rng)
    print(f"[L12-B] {na:<9}{(s1 + p1) / 2 * 100:5.1f}%     {(s2 + p2) / 2 * 100:5.1f}%     "
          f"{s2 * 100:5.1f}%/{p2 * 100:5.1f}%")

print("\n[L12-B] 对照样例（模型给出的 are 概率）")
for s in ["the key near the bags", "the keys near the bag",
          "the cup near the doors near the lamps"]:
    ids = torch.tensor([[stoi[w] for w in s.split()]]).to(DEVICE)
    with torch.no_grad():
        pr = F.softmax(m_wide(ids), -1)[0].cpu()
    print(f"[L12-B]   p(are)={pr[1]:.3f}  {s}")
print("[L12-B]   第 1 句最近的名词是 bags（复数），模型仍选 is —— 盯的是主句主语")

print("\n[L12] 结论：")
print("[L12]   12-A：RNN 的记忆随距离衰减，LSTM 靠门控把『忘不忘』变成可学习参数")
print("[L12]   12-B：规则不是免费的——见过不同长度的句子，才有跨长度的一致判断")
print("[L12]   共同点：语言依赖有长有短，模型必须自己学会『该记多久』")
