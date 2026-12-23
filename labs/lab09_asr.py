"""
Lab 09 · 第 9 讲：语音识别
对应课程：9.1 / 9.2 / 9.3 语音识别

本实验做一个"真·端到端"的极简 ASR：
  波形 → 对数 mel 谱 → BiGRU → CTC → 音素串

本实验要证明五件事：
  A. 声学模型的输入不是波形，是**帧序列**（这里是每秒 100 帧的 log-mel），
     这直接决定了"对齐"问题的规模：T 帧 vs L 个音素，T >> L
  B. CTC 的核心是 blank + 折叠重复：不需要人工标注每个音素在哪一帧
  C. 帧级准确率没意义（大量帧是 blank），必须用 CER（编辑距离）
  D. 训练集 CER 和测试集 CER 的差距 = 泛化差距
  E. 为什么现实里 ASR 要几千小时数据：本实验只有 200 句、8 个音素

跑：python3 labs/lab09_asr.py
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import audio as A
from common import DEVICE, Timer, count_params, header, seed_all

seed_all(42)
BLANK = 0
P2I = {p: i + 1 for i, p in enumerate(A.PHONEME_LIST)}
I2P = {v: k for k, v in P2I.items()}
N_CLASS = len(A.PHONEME_LIST) + 1        # +1 = blank
HID = 64
EPOCHS, BATCH, LR = 24, 16, 8e-3


def make_dataset(n, seed):
    """造 n 句：随机音素串 → 合成波形 → log-mel。"""
    rng = np.random.default_rng(seed)
    mels, labels = [], []
    for _ in range(n):
        L = int(rng.integers(1, 6))                       # 1~5 个音素
        ph = [A.PHONEME_LIST[k] for k in rng.integers(0, len(A.PHONEME_LIST), L)]
        wav = A.synth_utterance(ph, rng)
        mels.append(A.logmel(wav))
        labels.append([P2I[p] for p in ph])
    return mels, labels


header("L9-0", "数据：合成语音 → log-mel")
mels, labels = make_dataset(240, 1)
tr_m, tr_y = mels[:200], labels[:200]
te_m, te_y = mels[200:], labels[200:]
frames = [m.shape[0] for m in tr_m]
ph_count = sum(len(y) for y in tr_y)
print(f"[L9-0] 训练 {len(tr_m)} 句 / 测试 {len(te_m)} 句")
print(f"[L9-0] 每句帧数 {min(frames)}~{max(frames)}（平均 {np.mean(frames):.1f} 帧，10ms/帧）")
print(f"[L9-0] 音素总数={ph_count}  → 帧数/音素数 = {sum(frames) / ph_count:.1f} : 1")
print("[L9-0] 就是这 {:.0f}:1 的比例让『对齐』成为难题：CTC 要自己找出哪个音素落在哪几帧".format(
    sum(frames) / ph_count))
print(f"[L9-0] 音素集 = {A.PHONEME_LIST}  → 分类数 = {N_CLASS}（含 blank）")
print(f"[L9-0] 一条样例：label={te_y[0]}  mel 形状={te_m[0].shape}")


def to_batch(ms, ys, idx):
    Ts = [ms[i].shape[0] for i in idx]
    Tm = max(Ts)
    x = np.zeros((len(idx), Tm, A.N_MEL), dtype=np.float32)
    for k, i in enumerate(idx):
        x[k, :ms[i].shape[0]] = ms[i]
    return (torch.tensor(x, device=DEVICE),
            torch.tensor(Ts, dtype=torch.long),
            torch.tensor([v for i in idx for v in ys[i]], dtype=torch.long),
            torch.tensor([len(ys[i]) for i in idx], dtype=torch.long))


# ============================================================ 模型
header("L9-A", "声学模型：BiGRU + CTC")


class ASR(nn.Module):
    def __init__(self, n_in, hid, n_out):
        super().__init__()
        self.inp = nn.Linear(n_in, hid)
        self.rnn = nn.GRU(hid, hid, num_layers=2, batch_first=True,
                          bidirectional=True, dropout=0.1)
        self.out = nn.Linear(hid * 2, n_out)

    def forward(self, x):
        h = torch.relu(self.inp(x))
        h, _ = self.rnn(h)
        return F.log_softmax(self.out(h), dim=-1)     # (B,T,C) 对数概率


model = ASR(A.N_MEL, HID, N_CLASS).to(DEVICE)
ctc = nn.CTCLoss(blank=BLANK, zero_infinity=True)
opt = torch.optim.Adam(model.parameters(), lr=LR)
print(f"[L9-A] 参数量={count_params(model)}  输入=26 维 mel  输出={N_CLASS} 类")


def levenshtein(a, b):
    dp = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, len(b) + 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return dp[len(b)]


def greedy(logits):
    """CTC 贪心解码：每帧取 argmax → 合并连续重复 → 去掉 blank。"""
    ids = logits.argmax(-1)
    out, prev = [], -1
    for i in ids:
        i = int(i)
        if i != prev and i != BLANK:
            out.append(i)
        prev = i
    return out


def evaluate(ms, ys):
    model.eval()
    ed, tot = 0, 0
    with torch.no_grad():
        for k in range(0, len(ms), BATCH):
            idx = list(range(k, min(k + BATCH, len(ms))))
            x, _, _, _ = to_batch(ms, ys, idx)
            logits = model(x)
            for b, i in enumerate(idx):
                hyp = greedy(logits[b])
                ed += levenshtein(hyp, ys[i])
                tot += len(ys[i])
    return ed / tot


header("L9-B", "训练（CTC 不需要对齐标注）")
with Timer() as tm:
    for ep in range(1, EPOCHS + 1):
        model.train()
        order = np.random.default_rng(ep).permutation(len(tr_m))
        tot_loss, n = 0.0, 0
        for k in range(0, len(order) - BATCH + 1, BATCH):
            idx = list(order[k:k + BATCH])
            x, in_len, tgt, tgt_len = to_batch(tr_m, tr_y, idx)
            logits = model(x)
            loss = ctc(logits.transpose(0, 1), tgt, in_len, tgt_len)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot_loss += loss.item(); n += 1
        if ep % 6 == 0:
            print(f"[L9-B] epoch={ep:>2} ctc_loss={tot_loss / n:.4f} "
                  f"train_CER={evaluate(tr_m, tr_y) * 100:.1f}%")
print(f"[L9-B] 训练耗时={tm.sec:.1f}s")

header("L9-C", "结果：CER（字符/音素错误率 = 编辑距离 / 标签长度）")
cer_tr = evaluate(tr_m, tr_y)
cer_te = evaluate(te_m, te_y)
print(f"[L9-C] 训练集 CER={cer_tr * 100:.1f}%   测试集 CER={cer_te * 100:.1f}%")
print(f"[L9-C] 泛化差距={(cer_te - cer_tr) * 100:.1f} 个点")

header("L9-D", "看几条具体识别结果")
model.eval()
with torch.no_grad():
    x, _, _, _ = to_batch(te_m, te_y, [0, 1, 2])
    logits = model(x)
for b in range(3):
    hyp = [I2P.get(i, "?") for i in greedy(logits[b])]
    gold = [I2P[i] for i in te_y[b]]
    print(f"[L9-D] 期望={' '.join(gold):<20} 识别={' '.join(hyp):<20} "
          f"{'✓' if hyp == gold else '✗'}")

print("\n[L9] 结论：")
print("[L9]   语音识别的三个部件：特征（mel）、声学模型（BiGRU）、解码（CTC）")
print("[L9]   CTC 用 blank 把『T 帧 → L 个音素』的对齐问题变成了可微损失，不需要人工对齐")
print("[L9]   指标必须用 CER，因为 80% 以上的帧是 blank，帧准确率能到 90% 而一句都识别不对")
print("[L9]   本实验 8 个音素、200 句就到这个水平；真实中文 ASR 要 1 万小时 + 上亿参数")
