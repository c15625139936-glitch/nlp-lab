"""
Lab 01 · 第 1 讲：深度神经网络是我们的朋友
对应课程：1.1 课程内容概述 / 1.2 深度神经网络是我们的朋友

本实验要证明三件事（都能看到数字）：
  A. 手写反向传播和 PyTorch autograd 算出的梯度完全一致 → 你真的懂 BP
  B. XOR 这种问题，没有隐层（线性模型）永远只能 50% → 非线性是必须的
  C. 有隐层之后 4 个点全对 → "深度"带来的表达能力

跑：python3 labs/lab01_bp.py
"""
import numpy as np
import torch

from common import header, seed_all

seed_all(42)

# XOR：4 个样本，2 维输入，1 维输出。线性不可分。
X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
T = np.array([[0.0], [1.0], [1.0], [0.0]])  # 目标


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# ============================================================ A. 手写 BP
header("L1-A", "手写反向传播 vs autograd（同一个网络、同一组参数）")

rng = np.random.default_rng(0)
W1 = rng.normal(0, 1.0, (2, 4))   # 2 -> 4
b1 = np.zeros(4)
W2 = rng.normal(0, 1.0, (4, 1))   # 4 -> 1
b2 = np.zeros(1)


def forward_backward(W1, b1, W2, b2):
    # ---- forward
    z1 = X @ W1 + b1                 # (4,4)
    a1 = np.tanh(z1)                 # 隐层激活
    z2 = a1 @ W2 + b2                # (4,1)
    y = sigmoid(z2)
    # ---- loss：二元交叉熵，对 4 个样本取平均
    loss = -np.mean(T * np.log(y) + (1 - T) * np.log(1 - y))
    # ---- backward（链式法则，一行一行推）
    dz2 = (y - T) / len(X)           # dL/dz2，BCE+sigmoid 的漂亮化简
    dW2 = a1.T @ dz2                 # (4,1)
    db2 = dz2.sum(axis=0)
    da1 = dz2 @ W2.T                 # (4,4)
    dz1 = da1 * (1 - a1 ** 2)        # tanh' = 1 - tanh^2
    dW1 = X.T @ dz1                  # (2,4)
    db1 = dz1.sum(axis=0)
    return loss, (dW1, db1, dW2, db2)


loss, (dW1, db1, dW2, db2) = forward_backward(W1, b1, W2, b2)

# 用 PyTorch 的 autograd 算同一组梯度
tW1 = torch.tensor(W1, requires_grad=True)
tb1 = torch.tensor(b1, requires_grad=True)
tW2 = torch.tensor(W2, requires_grad=True)
tb2 = torch.tensor(b2, requires_grad=True)
tX, tT = torch.tensor(X), torch.tensor(T)
tz1 = tX @ tW1 + tb1
ta1 = torch.tanh(tz1)
ty = torch.sigmoid(ta1 @ tW2 + tb2)
tloss = -(tT * torch.log(ty) + (1 - tT) * torch.log(1 - ty)).mean()
tloss.backward()

for name, mine, auto in [
    ("dW1", dW1, tW1.grad.numpy()), ("db1", db1, tb1.grad.numpy()),
    ("dW2", dW2, tW2.grad.numpy()), ("db2", db2, tb2.grad.numpy()),
]:
    print(f"[L1-A] {name} 手写/auto 最大误差 = {np.abs(mine - auto).max():.3e}")

print(f"[L1-A] loss 手写={loss:.6f} autograd={tloss.item():.6f} "
      f"差={abs(loss - tloss.item()):.3e}")

# ============================================================ B. 线性模型在 XOR 上只能 50%
header("L1-B", "无隐层（逻辑回归）能不能解 XOR")

x3 = np.hstack([X, np.ones((4, 1))])          # 加偏置列
w = np.zeros(3)
lr = 0.5
for _ in range(5000):
    p = sigmoid(x3 @ w)
    w -= lr * x3.T @ (p - T.ravel()) / 4
acc_linear = float(((sigmoid(x3 @ w) > 0.5) == (T.ravel() > 0.5)).mean())
print(f"[L1-B] 逻辑回归（线性）XOR 准确率 = {acc_linear * 100:.0f}%  "
      f"（4 个点里只对 {int(acc_linear * 4)} 个）")
print(f"[L1-B] 结论：线性模型的决策边界是一条直线，XOR 的一对正类在对角，永远分不开")

# ============================================================ C. 加隐层反复训练
header("L1-C", "加一层 4 维隐层 + 手写 BP 训练（lr=0.5, 3000 步, init*0.5）")


def train_xor(init_scale, lr=0.5, steps=3000, h=4, seed=0, verbose=False):
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, init_scale, (2, h)); b1 = np.zeros(h)
    W2 = rng.normal(0, init_scale, (h, 1)); b2 = np.zeros(1)
    for step in range(steps + 1):
        loss, (gW1, gb1, gW2, gb2) = forward_backward(W1, b1, W2, b2)
        W1 -= lr * gW1; b1 -= lr * gb1
        W2 -= lr * gW2; b2 -= lr * gb2
        if verbose and step in (0, 100, 500, 1500, 3000):
            a1 = np.tanh(X @ W1 + b1)
            y = sigmoid(a1 @ W2 + b2)
            acc = float(((y > 0.5) == (T > 0.5)).mean())
            print(f"[L1-C] step={step:>4} loss={loss:.6f} acc={acc * 100:.0f}%")
    a1 = np.tanh(X @ W1 + b1)
    y = sigmoid(a1 @ W2 + b2)
    acc = float(((y > 0.5) == (T > 0.5)).mean())
    return acc, y.ravel(), loss


acc_ok, y_ok, loss_ok = train_xor(0.5, verbose=True)
print(f"[L1-C] 最终 4 个样本预测 = {np.round(y_ok, 3).tolist()}  目标 = {T.ravel().tolist()}")

header("L1-D", "反例：只把初始化放大到 1.0，同样的网络卡在 50%")
acc_bad, y_bad, loss_bad = train_xor(1.0, verbose=False)
print(f"[L1-D] init*1.0  acc={acc_bad * 100:.0f}%  loss={loss_bad:.6f}  预测={np.round(y_bad, 3).tolist()}")
print(f"[L1-D] init*0.5  acc={acc_ok * 100:.0f}%  loss={loss_ok:.6f}")
print("[L1-D] 原因：4 个隐单元在大初始化下 saturate（tanh 进平坦区，梯度≈0），")
print("[L1-D]       对称的两个样本拿到几乎相同的隐表示，梯度把它们推向同一个方向，卡在鞍点")
print("[L1-D] 结论：有隐层不等于能训起来。初始化、学习率、优化器决定成败——这是实践课的核心")

print("\n[L1] 结论：")
print("[L1]   BP 就是链式法则从输出往回乘，autograd 帮你自动做了这件事")
print("[L1]   隐藏层的作用是先把输入映射到新空间，在那里线性可分")
print("[L1]   但「能表达」不等于「能训出来」，初始化不当会卡在鞍点（L1-D 就是证据）")
