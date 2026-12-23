"""
Lab 06 · 第 6 讲：NLP 硬件和软件（英伟达那一讲）
对应课程：6.1 / 6.2 英伟达：NLP 硬件和软件

这一讲不是让你买卡，而是让你会**算账**：同一个模型，换个设备/换个精度，钱和时间差多少。
本实验实测四件事：
  A. 矩阵乘吞吐（GFLOPS）：深度学习 90% 的 FLOPs 都在这一个算子上
  B. 语言模型一步训练的吞吐（token/s）：这才是训练成本的单位
  C. float32 vs bfloat16：精度换吞吐，到底换到多少
  D. 参数量 → 显存/内存估算，和实测值对照（估算错了就买错卡）

跑：python3 labs/lab06_hardware.py
"""
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import DEVICE, Timer, count_params, header, seed_all

seed_all(42)
torch.set_num_threads(min(8, os.cpu_count() or 1))

header("L6-0", "设备与环境")
print(f"[L6-0] torch={torch.__version__} 设备={DEVICE} CPU 核数={os.cpu_count()} "
      f"torch 线程={torch.get_num_threads()}")
print(f"[L6-0] cuda={torch.cuda.is_available()} "
      f"mps={getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available()}")
if DEVICE.type == "mps":
    print("[L6-0] 你在 Apple Silicon 上，MPS = Metal Performance Shaders，")
    print("[L6-0] 它用的是统一内存（CPU/GPU 共享），所以没有『显存不够』只有『内存不够』")
elif DEVICE.type == "cpu":
    print("[L6-0] 当前只有 CPU。这个脚本在 M 系列 Mac 上会自动走 MPS，能直接看到加速比")


def sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    elif DEVICE.type == "mps":
        torch.mps.synchronize()


# ============================================================ A. 矩阵乘吞吐
header("L6-A", "矩阵乘吞吐：深度学习的主要算力消耗")


def bench_matmul(n, dtype, reps=30):
    a = torch.randn(n, n, dtype=dtype, device=DEVICE)
    b = torch.randn(n, n, dtype=dtype, device=DEVICE)
    for _ in range(3):                       # 预热，排除首次分配开销
        a @ b
    sync()
    with Timer() as t:
        for _ in range(reps):
            a @ b
        sync()
    flops = 2 * n ** 3 * reps
    return flops / t.sec / 1e9, t.sec


print(f"[L6-A] {'尺寸':>6} {'dtype':>10} {'GFLOPS':>10} {'耗时(ms)':>10}")
for n in (256, 512, 1024):
    for dt, name in ((torch.float32, "fp32"), (torch.bfloat16, "bf16")):
        try:
            g, s = bench_matmul(n, dt)
            print(f"[L6-A] {n:>6} {name:>10} {g:>10.1f} {s * 1000:>10.1f}")
        except Exception as e:
            print(f"[L6-A] {n:>6} {name:>10} 不支持/失败: {type(e).__name__}")
print("[L6-A] 矩阵越大，算力利用率越高（小矩阵被内存带宽和调度开销拖住）")

# ============================================================ B. 语言模型训练吞吐
header("L6-B", "训练吞吐：一步 forward+backward 能吃掉多少 token")


class TinyLM(nn.Module):
    def __init__(self, V=10000, dim=256, hid=512, layers=2):
        super().__init__()
        self.emb = nn.Embedding(V, dim)
        self.gru = nn.GRU(dim, hid, layers, batch_first=True)
        self.out = nn.Linear(hid, V)

    def forward(self, x):
        h, _ = self.gru(self.emb(x))
        return self.out(h)


def bench_step(B, T, dtype=torch.float32, reps=5):
    m = TinyLM().to(DEVICE)
    if dtype != torch.float32:
        m = m.to(dtype)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    x = torch.randint(0, 10000, (B, T), device=DEVICE)
    y = torch.randint(0, 10000, (B, T), device=DEVICE)
    for _ in range(2):
        loss = F.cross_entropy(m(x).reshape(-1, 10000), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    sync()
    with Timer() as t:
        for _ in range(reps):
            loss = F.cross_entropy(m(x).reshape(-1, 10000), y.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
        sync()
    tok = B * T * reps
    return tok / t.sec, count_params(m), t.sec


tok_s, nparam, sec = bench_step(B=8, T=128)
print(f"[L6-B] 模型：2 层 GRU(512) 词表 1 万，参数量={nparam / 1e6:.1f}M")
print(f"[L6-B] batch=8 seq=128 → {tok_s:.0f} token/s （每步 {sec / 5 * 1000:.0f}ms）")
print(f"[L6-B] 按这个速度，训 10 亿 token 需要 {1e9 / tok_s / 3600:.1f} 小时")

if DEVICE.type == "mps":
    header("L6-B2", "同一模型在 CPU 上再跑一遍，量加速比")
    old = DEVICE
    import common
    common.DEVICE = torch.device("cpu")
    tok_cpu, _, _ = bench_step(B=8, T=128)
    common.DEVICE = old
    print(f"[L6-B2] CPU {tok_cpu:.0f} tok/s vs MPS {tok_s:.0f} tok/s → 加速 {tok_s / tok_cpu:.2f}x")

# ============================================================ C. 混合精度
header("L6-C", "bfloat16：精度换吞吐")


def bench_precision(B=8, T=128):
    out = {}
    for name, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        try:
            v, _, _ = bench_step(B, T, dtype=dt)
            out[name] = v
            print(f"[L6-C] {name:<5} {v:>10.0f} token/s")
        except Exception as e:
            print(f"[L6-C] {name:<5} 失败: {type(e).__name__}: {e}")
    if "fp32" in out and "bf16" in out:
        print(f"[L6-C] bf16 / fp32 吞吐比 = {out['bf16'] / out['fp32']:.2f}x")
    print("[L6-C] bf16 指数位和 fp32 一样宽（不会溢出），尾数只有 8 位（精度低）")
    print("[L6-C] 注意：本机 CPU 上 bf16 反而更快——说明这颗 CPU 支持 bf16 指令。")
    print("[L6-C] 别背结论，要在目标机器上量：同一份代码在别的 CPU 上可能慢一半")


bench_precision()


# ============================================================ D. 内存估算
header("L6-D", "参数量 → 内存估算，和实测对账")
V, dim, hid, layers = 10000, 256, 512, 2
p_emb = V * dim
p_gru = 3 * (dim * hid + hid * hid + hid) * layers          # GRU 每个门 3 组矩阵
p_out = hid * V
total = p_emb + p_gru + p_out
print(f"[L6-D] 手算：emb={p_emb / 1e6:.2f}M  gru={p_gru / 1e6:.2f}M  out={p_out / 1e6:.2f}M "
      f"合计={total / 1e6:.2f}M")
print(f"[L6-D] 实测参数量={nparam / 1e6:.2f}M  误差={abs(total - nparam) / nparam * 100:.1f}%")
print(f"[L6-D] 权重内存 fp32={total * 4 / 1e6:.0f}MB  bf16={total * 2 / 1e6:.0f}MB")
print(f"[L6-D] 训练还要：梯度(1x) + Adam 一阶二阶动量(2x) = 权重 × 4")
print(f"[L6-D] 所以训练这个 8M 小模型的常驻内存 ≈ {total * 4 * 4 / 1e6:.0f}MB，再乘 batch 的激活值")
print("[L6-D] 常见误判：只按参数量买卡，忘了优化器状态是 4 倍——这是最常见的显存爆掉原因")

print("\n[L6] 结论：")
print("[L6]   一讲硬件，本质是三个换算：FLOPs/token、token/s、显存/参数量")
print("[L6]   能自己估出『这个模型在我机器上要跑多久』，才算真懂第 6 讲")
print("[L6]   本项目全程 CPU 也能跑，因为模型小、数据小——小步快跑比堆卡重要")
