"""
nlp-lab 公共模块：语料、词表、设备、计时、可复现种子

设计原则（对应课程第 3 讲「实践课概述」）：
  1. 所有实验用同一份语料、同一套词表，数字才能横向比较
  2. 所有随机性都固定种子，任何一次运行结果完全一致
  3. 设备自动选择 cuda > mps(Apple Silicon) > cpu，代码不写死
"""
import math
import os
import random
import time

import numpy as np
import torch

# ---------------------------------------------------------------- 可复现


def seed_all(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device() -> torch.device:
    """cuda > mps > cpu。MPS 是 Apple Silicon 的 Metal 后端。"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


DEVICE = pick_device()


class Timer:
    """with Timer() as t: ...  然后 t.ms"""

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.ms = (time.perf_counter() - self.t0) * 1000

    @property
    def sec(self):
        return self.ms / 1000


# ---------------------------------------------------------------- 语料
#
# 为什么要用"合成语料"而不是下载数据集：
#   1. 0 元、离线、无外部依赖，clone 下来就能跑
#   2. 分布已知 → 每个数字都能手工核对，不会出现"跑出来不知道对不对"
#   3. 词义结构可控 → 词向量的近邻能一眼看出对错
#
# 语料是一个电商客服/履约域的小世界。同槽位的词会共享上下文，
# 这正是 word2vec 能学到"bag ≈ cup"的原因（分布假设）。

ITEM = ["bag", "cup", "umbrella", "headphone", "lamp", "notebook"]
WH = ["shenzhen", "guangzhou", "beijing"]
ACT = ["order", "pay", "refund", "return", "ship", "receive", "cancel"]
QUAL = ["broken", "late", "missing", "wrong", "damaged"]

TEMPLATES = [
    "customer {act} {item} from {wh} warehouse",
    "the {item} was {qual} so customer wants refund",
    "{wh} warehouse has no {item} in stock",
    "customer {act} the {item} and the {item} was {qual}",
    "order of {item} from {wh} warehouse is {qual}",
    "system reserve {item} in {wh} warehouse then deduct stock",
    "{wh} warehouse ship the {item} to customer",
    "customer receive {item} from {wh} warehouse and pay",
    "the {item} in {wh} warehouse is {qual}",
    "customer cancel the order of {item} from {wh} warehouse",
]


def build_corpus(n_sent: int = 4000, seed: int = 7) -> list:
    """确定性合成语料：同 seed 必得同一份。"""
    rng = random.Random(seed)
    out = []
    for _ in range(n_sent):
        t = TEMPLATES[rng.randrange(len(TEMPLATES))]
        s = t.format(
            act=rng.choice(ACT), item=rng.choice(ITEM),
            wh=rng.choice(WH), qual=rng.choice(QUAL),
        )
        out.append(s)
    return out


def tokenize(line: str) -> list:
    """英文按空格切。中文语料要换成 jieba/BPE，见 docs 第 3 讲。"""
    return line.strip().split()


# ---------------------------------------------------------------- 词表

PAD, UNK, BOS, EOS = "<pad>", "<unk>", "<sos>", "<eos>"


class Vocab:
    """id 0..3 固定给特殊符号，保证任何实验的 0 号都是 pad。"""

    def __init__(self, sentences, min_freq: int = 1):
        freq = {}
        for s in sentences:
            for w in tokenize(s):
                freq[w] = freq.get(w, 0) + 1
        words = [w for w, c in freq.items() if c >= min_freq]
        words.sort(key=lambda w: (-freq[w], w))
        self.itos = [PAD, UNK, BOS, EOS] + words
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.freq = freq

    def __len__(self):
        return len(self.itos)

    def encode(self, tokens, add_bos=False, add_eos=False):
        ids = [self.stoi.get(w, 1) for w in tokens]
        if add_bos:
            ids = [2] + ids
        if add_eos:
            ids = ids + [3]
        return ids

    def decode(self, ids):
        return [self.itos[i] for i in ids]


# ---------------------------------------------------------------- 小工具


def ppl(loss: float) -> float:
    """困惑度 = exp(交叉熵)。交叉熵用自然对数。"""
    return math.exp(min(loss, 50))


def count_params(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def human(n: float) -> str:
    for unit in ["", "K", "M", "B"]:
        if abs(n) < 1000:
            return f"{n:.1f}{unit}" if unit else f"{int(n)}"
        n /= 1000
    return f"{n:.1f}T"


def bar(v: float, width: int = 24) -> str:
    k = int(round(v * width))
    return "#" * k + "." * (width - k)


def header(tag: str, title: str) -> None:
    print(f"\n===== [{tag}] {title} =====")


def ensure_out():
    d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out")
    os.makedirs(d, exist_ok=True)
    return d
