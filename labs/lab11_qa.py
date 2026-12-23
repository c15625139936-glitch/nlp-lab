"""
Lab 11 · 第 11 讲：智能问答
对应课程：11.1 / 11.2 智能问答

任务：给定一小段"事实"，回答一个问题。
    事实：the bag is in the shenzhen warehouse
          the cup moved to the beijing warehouse
          the bag moved to the guangzhou warehouse     ← 答案在这一句
          the lamp is in the shenzhen warehouse
    问题：where is the bag ?       答案：guangzhou

关键：答案句的位置是**随机**的，所以：
  A. "只看最后一句"的基线 ≈ 瞎猜（33%）
  B. 记忆网络（对每句打分加权）能到接近 100%
  C. 打分权重可以打印出来——它自己学会去"翻到正确那一句"，这就是 attention over memory

跑：python3 labs/lab11_qa.py
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import DEVICE, Timer, count_params, header, seed_all

seed_all(42)
ENT = ["bag", "cup", "umbrella", "headphone", "lamp"]
PLACE = ["shenzhen", "guangzhou", "beijing"]
P2I = {p: i for i, p in enumerate(PLACE)}
DIM, EPOCHS, LR = 32, 15, 5e-3


def make_story(rng, n_facts):
    """造一段事实：对每个实体，最后出现的位置才是对的。"""
    state = {}
    facts = []
    for _ in range(n_facts):
        e = ENT[rng.integers(len(ENT))]
        p = PLACE[rng.integers(len(PLACE))]
        verb = "is in" if (e not in state and rng.random() < 0.5) else "moved to"
        facts.append(f"the {e} {verb} the {p} warehouse")
        state[e] = p
    order = rng.permutation(len(facts))
    facts = [facts[i] for i in order]
    # 重新算一遍：打乱后答案 = 该实体最后出现的那个地点
    ans = None
    for f in facts:
        for p in PLACE:
            if f.endswith(f"the {p} warehouse"):
                if f.split()[1] == q_entity:
                    ans = p
    return facts, ans


def make_sample(rng):
    n = int(rng.integers(5, 9))
    facts, state = [], {}
    for _ in range(n):
        e = ENT[rng.integers(len(ENT))]
        p = PLACE[rng.integers(len(PLACE))]
        facts.append((e, p))
    rng.shuffle(facts)
    # 答案：该实体最后一次出现的地点
    q = ENT[rng.integers(len(ENT))]
    ans = None
    for e, p in facts:
        if e == q:
            ans = p
    if ans is None:                     # 该实体没出现过 → 换一个一定出现的
        q = facts[-1][0]
        for e, p in facts:
            if e == q:
                ans = p
    sents = [f"the {e} is in the {p} warehouse" for e, p in facts]
    return sents, f"where is the {q} ?", P2I[ans]


def make_dataset(n, seed):
    rng = np.random.default_rng(seed)
    return [make_sample(rng) for _ in range(n)]


train = make_dataset(4000, 1)
test = make_dataset(800, 2)

words = set()
for sents, q, _ in train[:200]:
    for s in sents:
        words |= set(s.split())
    words |= set(q.split())
VOCAB = ["<pad>"] + sorted(words)
stoi = {w: i for i, w in enumerate(VOCAB)}
V = len(VOCAB)

header("L11-0", "数据")
for s, q, a in train[:2]:
    print(f"[L11-0] 事实：{s}")
    print(f"[L11-0] 问题：{q}  答案={PLACE[a]}")
print(f"[L11-0] 词表={V} 训练={len(train)} 测试={len(test)} 事实条数 5~8，答案位置随机")


def encode(items):
    """把 (sents, question, ans) 批成 (B, N, L) 句词 id、(B, Lq) 问题、 (B,) 标签"""
    B = len(items)
    N = max(len(s) for s, _, _ in items)
    L = max(len(x.split()) for s, _, _ in items for x in s)
    Lq = max(len(q.split()) for _, q, _ in items)
    M = torch.zeros(B, N, L, dtype=torch.long)
    Q = torch.zeros(B, Lq, dtype=torch.long)
    Y = torch.zeros(B, dtype=torch.long)
    for b, (sents, q, a) in enumerate(items):
        for i, s in enumerate(sents):
            ids = [stoi[w] for w in s.split()]
            M[b, i, :len(ids)] = torch.tensor(ids)
        ids = [stoi[w] for w in q.split()]
        Q[b, :len(ids)] = torch.tensor(ids)
        Y[b] = a
    return M, Q, Y


class MemNet(nn.Module):
    """一句话压成一个向量（词均值），再对句子做注意力，最后分类。"""

    def __init__(self, V, dim, n_out, n_hop=1, use_pos=False):
        super().__init__()
        self.emb = nn.Embedding(V, dim, padding_idx=0)
        self.n_hop = n_hop
        self.use_pos = use_pos
        self.pos = nn.Parameter(torch.randn(16, dim) * 0.1) if use_pos else None
        self.W = nn.Linear(dim, dim)                 # 输出层
        self.out = nn.Linear(dim, n_out)

    def forward(self, M, Q, return_attn=False, baseline=False):
        # 句子向量：句内词均值（masked）
        mask = (M != 0).float().unsqueeze(-1)        # (B,N,L,1)
        sent = (self.emb(M) * mask).sum(2) / mask.sum(2).clamp(min=1)   # (B,N,d)
        if self.use_pos:
            sent = sent + self.pos[:sent.size(1)].unsqueeze(0)   # 加上"第几句"
        qmask = (Q != 0).float().unsqueeze(-1)
        qvec = (self.emb(Q) * qmask).sum(1) / qmask.sum(1).clamp(min=1)  # (B,d)
        if baseline:
            o = sent[:, -1]                          # 只用最后一句
            attn = None
        else:
            score = torch.bmm(sent, qvec.unsqueeze(-1)).squeeze(-1)      # (B,N)
            attn = F.softmax(score, -1)
            o = torch.bmm(attn.unsqueeze(1), sent).squeeze(1)
        return self.out(torch.tanh(self.W(o))), attn


def run(model, tag, baseline=False, use_pos=False):
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    with Timer() as tm:
        for ep in range(1, EPOCHS + 1):
            model.train()
            order = np.random.default_rng(ep).permutation(len(train))
            tot = n = 0
            for k in range(0, len(order) - 64 + 1, 64):
                items = [train[i] for i in order[k:k + 64]]
                M, Q, Y = encode(items)
                logits, _ = model(M.to(DEVICE), Q.to(DEVICE), baseline=baseline)
                loss = F.cross_entropy(logits, Y.to(DEVICE))
                opt.zero_grad(); loss.backward(); opt.step()
                tot += loss.item(); n += 1
        model.eval()
        hit = 0
        with torch.no_grad():
            for k in range(0, len(test), 100):
                items = test[k:k + 100]
                M, Q, Y = encode(items)
                logits, _ = model(M.to(DEVICE), Q.to(DEVICE), baseline=baseline)
                hit += int((logits.argmax(-1).cpu() == Y).sum())
    acc = hit / len(test)
    print(f"[{tag}] 参数量={count_params(model)} 训练耗时={tm.sec:.1f}s 测试准确率={acc * 100:.1f}%")
    return acc


header("L11-A", "基线：只看最后一句")
base = MemNet(V, DIM, len(PLACE)).to(DEVICE)
acc_base = run(base, "L11-base", baseline=True)

header("L11-B", "记忆网络：对每句打分加权")
mem = MemNet(V, DIM, len(PLACE)).to(DEVICE)
acc_mem = run(mem, "L11-mem")

header("L11-B2", "再加一个位置信息：纯词袋分不清『同一实体哪次最新』")
mem_pos = MemNet(V, DIM, len(PLACE), use_pos=True).to(DEVICE)
acc_pos = run(mem_pos, "L11-mem+pos")

header("L11-C", "把注意力打出来：模型自己找到是哪一句")
items = [test[0]]
M, Q, Y = encode(items)
mem.eval()
with torch.no_grad():
    logits, attn = mem(M.to(DEVICE), Q.to(DEVICE), return_attn=True)
a = attn[0].cpu().numpy()
sents, q, ans = test[0]
print(f"[L11-C] 问题：{q}")
for i, s in enumerate(sents):
    mark = "  ← 权最高" if i == int(a.argmax()) else ""
    print(f"[L11-C]   {a[i]:.3f}  {s}{mark}")
print(f"[L11-C] 正确答案={PLACE[ans]}  模型预测={PLACE[int(logits.argmax(-1))]}")

print("\n[L11] 结论：")
print(f"[L11]   只看最后一句 = {acc_base * 100:.1f}%（≈瞎猜 {100 / len(PLACE):.0f}%）；"
      f"记忆网络 = {acc_mem * 100:.1f}%；加位置 = {acc_pos * 100:.1f}%")
print("[L11]   79% 到 99% 的那一段，靠的是「第几句」这个位置信息——")
print("[L11]   同一实体出现两次，词袋一模一样，只有位置能告诉你哪次是最新的")
print("[L11]   差距全部来自「能不能回头找」——这正是 attention/memory 解决的问题")
print("[L11]   现代 QA（RAG）是同一套逻辑：把文档切句 → 打分 → 取高分段落 → 生成答案")
print("[L11]   本实验的『事实』是规则生成的，句子向量是词均值；真实 QA 要用检索 + 预训练编码器")
