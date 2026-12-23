"""
Lab 03 · 第 3 讲：实践课概述
对应课程：3.1 实践课概述

这一讲没有新模型，讲的是「怎么不让实验结果骗你」。本实验量化四件事：
  A. 词表大小怎么定：min_freq 一改，OOV 率立刻变化——选词表就是在权衡
  B. padding 浪费：同样 batch=32，乱序喂和按长度排序喂，算力浪费差一倍以上
  C. 评测指标自检：均匀分布模型的困惑度必须正好等于词表大小，不是就说明公式写错了
  D. 可复现：同 seed 必得同一份语料；换 seed 结果会变——所以论文必须报 seed

跑：python3 labs/lab03_pipeline.py
"""
import math

import numpy as np

from common import Vocab, build_corpus, header, ppl, seed_all, tokenize

seed_all(42)

sentences = build_corpus(4000)
split = int(len(sentences) * 0.9)
train, test = sentences[:split], sentences[split:]

header("L3-0", "数据划分")
tok_train = [tokenize(s) for s in train]
tok_test = [tokenize(s) for s in test]
print(f"[L3-0] 训练 {len(train)} 句 / {sum(len(t) for t in tok_train)} 词")
print(f"[L3-0] 测试 {len(test)} 句 / {sum(len(t) for t in tok_test)} 词")

# ---------------------------------------------------------------- A. 词表与 OOV
header("L3-A", "min_freq 扫一遍：词表多大、OOV 多少")
print(f"[L3-A] {'min_freq':>8} {'词表大小':>8} {'OOV 词次':>10} {'OOV 率':>8}")
for mf in [1, 20, 50, 100, 200]:
    v = Vocab(train, min_freq=mf)
    oov_tok = oov_all = 0
    for toks in tok_test:
        for w in toks:
            oov_all += 1
            if w not in v.stoi:
                oov_tok += 1
    print(f"[L3-A] {mf:>8} {len(v):>8} {oov_tok:>10} {oov_tok / oov_all * 100:>7.2f}%")
print("[L3-A] 注意本语料只有 40 个实词，min_freq 到 100 才开始砍词——")
print("[L3-A] 真实语料（百万词表）在 min_freq=5 就会砍掉 60% 以上的低频词，OOV 率同步上升")

vocab = Vocab(train, min_freq=1)
print(f"[L3-A] 本实验固定用 min_freq=1，词表={len(vocab)}")

# ---------------------------------------------------------------- B. padding 浪费
header("L3-B", "batch 内 padding 的算力浪费（batch=32）")

lengths = np.array([len(t) for t in tok_train])
BATCH = 32


def waste(order):
    total_slots = 0
    real = 0
    for k in range(0, len(order) - BATCH + 1, BATCH):
        chunk = lengths[order[k:k + BATCH]]
        total_slots += chunk.max() * BATCH
        real += chunk.sum()
    return 1 - real / total_slots, int(real), int(total_slots)


rng = np.random.default_rng(0)
w_rand, r1, s1 = waste(rng.permutation(len(lengths)))
w_sort, r2, s2 = waste(np.argsort(lengths))
print(f"[L3-B] 乱序  真实 token={r1} 占位={s1} 浪费={w_rand * 100:.1f}%")
print(f"[L3-B] 按长度排序 真实 token={r2} 占位={s2} 浪费={w_sort * 100:.1f}%")
print(f"[L3-B] 排序后省下 {(w_rand - w_sort) * 100:.1f} 个百分点的算力")
print("[L3-B] 代价：排序破坏了样本顺序，训练时要在每个 epoch 重新 shuffle 桶内顺序")

# ---------------------------------------------------------------- C. 评测自检
header("L3-C", "困惑度公式自检：均匀分布的困惑度必须 = 词表大小")
uniform_ce = math.log(len(vocab))
print(f"[L3-C] 词表={len(vocab)} 均匀模型交叉熵={uniform_ce:.4f} ppl={ppl(uniform_ce):.4f}")
print(f"[L3-C] 差值={abs(ppl(uniform_ce) - len(vocab)):.6f}  （必须≈0，否则公式或 log 底数错了）")
print(f"[L3-C] 完美模型交叉熵=0 ppl={ppl(1e-12):.4f}  （≈1）")

# 用一个真实可比基线：带加 1 平滑的 bigram
header("L3-C2", "bigram + 加 1 平滑：后面第 4 讲 RNN 要跟它比")


def bigram_ce(train_tok, test_tok, V, k=1.0):
    counts = np.zeros((V, V))
    uni = np.zeros(V)
    for toks in train_tok:
        ids = vocab.encode(toks)
        for a, b in zip(ids[:-1], ids[1:]):
            counts[a, b] += 1
            uni[a] += 1
    ce, n = 0.0, 0
    for toks in test_tok:
        ids = vocab.encode(toks)
        for a, b in zip(ids[:-1], ids[1:]):
            p = (counts[a, b] + k) / (uni[a] + k * V)
            ce += -math.log(p)
            n += 1
    return ce / n


ce = bigram_ce(tok_train, tok_test, len(vocab))
print(f"[L3-C2] bigram 测试交叉熵={ce:.4f}  ppl={ppl(ce):.2f}")
print(f"[L3-C2] 对比均匀基线 ppl={len(vocab)} → 降了 {len(vocab) / ppl(ce):.1f} 倍")

# ---------------------------------------------------------------- D. 可复现
header("L3-D", "可复现性：seed 决定一切")
a = build_corpus(200, seed=7)
b = build_corpus(200, seed=7)
c = build_corpus(200, seed=8)
same = sum(1 for x, y in zip(a, b) if x == y)
diff = sum(1 for x, y in zip(a, c) if x != y)
print(f"[L3-D] 同 seed=7 两次：{same}/200 句完全相同")
print(f"[L3-D] seed 7 vs 8：{diff}/200 句不同")
print("[L3-D] 结论：论文不报 seed、不报数据切分方式，结果就不可复现")

print("\n[L3] 结论：")
print("[L3]   这一讲教的是『实验纪律』：词表 / 切分 / padding / 指标 / 种子，五项写清楚才算做过")
print("[L3]   后面每一讲都沿用这里的管线，所以数字可以横向比较")
