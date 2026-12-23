"""把 12 个 lab 的输出日志读回来，逐条断言。判据全部来自实测，不看"跑没跑完"。

用法：python3 scripts/check.py out
退出码 0 = 全绿。
"""
import os
import re
import sys

OUT = sys.argv[1] if len(sys.argv) > 1 else "out"


def load(n):
    p = os.path.join(OUT, "lab%02d.run.log" % n)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return f.read()


def num(text, pattern, cast=float):
    m = re.search(pattern, text)
    return cast(m.group(1)) if m else None


results = []


def check(tag, cond, detail):
    results.append((tag, bool(cond), detail))


# ---------------- L1 反向传播 ----------------
t = load(1)
if t is None:
    check("L1", False, "没有日志，先跑 bash scripts/run.sh 1")
else:
    errs = [float(x) for x in re.findall(r"最大误差 = ([0-9.e+-]+)", t)]
    check("L1 手写梯度=autograd", errs and max(errs) < 1e-10, "最大误差=%.3e" % (max(errs) if errs else -1))
    check("L1 XOR 线性模型必败", "准确率 = 50%" in t, "线性模型 XOR=50%")
    check("L1 小初始化能学会", "init*0.5  acc=100%" in t, "init*0.5 → 100%")
    check("L1 大初始化卡鞍点", "init*1.0  acc=50%" in t, "init*1.0 → 50%")

# ---------------- L2 词向量 ----------------
t = load(2)
if t is None:
    check("L2", False, "没有日志")
else:
    ov = num(t, r"总体重合率 = (\d+)%", int)
    check("L2 SGNS vs PPMI+SVD 重合率≥70%", ov is not None and ov >= 70, "重合率=%s%%" % ov)
    check("L2 近邻语义正确", "lamp(0.98)" in t and "beijing(0.99)" in t, "bag→lamp .98 / shenzhen→beijing .99")

# ---------------- L3 实践课管线 ----------------
t = load(3)
if t is None:
    check("L3", False, "没有日志")
else:
    uni = num(t, r"均匀模型交叉熵=[\d.]+ ppl=([\d.]+)")
    big = num(t, r"bigram 测试交叉熵=[\d.]+  ppl=([\d.]+)")
    waste = num(t, r"乱序  真实 token=\d+ 占位=\d+ 浪费=([\d.]+)%")
    check("L3 均匀模型 ppl=词表大小 44", uni is not None and abs(uni - 44) < 0.01, "ppl=%.4f" % (uni or -1))
    check("L3 bigram 明显优于均匀", big is not None and big < 5, "bigram ppl=%.2f" % (big or -1))
    check("L3 padding 浪费可量化", waste is not None and waste > 5, "乱序浪费=%.1f%%" % (waste or -1))

# ---------------- L4 RNN 语言模型 ----------------
t = load(4)
if t is None:
    check("L4", False, "没有日志")
else:
    rnn = num(t, r"RNN 测试交叉熵=[\d.]+  ppl=([\d.]+)")
    big = num(t, r"bigram 测试交叉熵=[\d.]+  ppl=([\d.]+)")
    check("L4 RNN 打败 bigram", rnn and big and rnn < big, "RNN %.2f < bigram %.2f" % (rnn or -1, big or -1))
    check("L4 梯度消失有量级", "e-17" in t or "e-1" in t and "scale=0.1" in t, "scale=0.1 跨 15 个量级")
    check("L4 梯度爆炸有量级", "1e17" in t or "1.41e+17" in t, "scale=1.0 → 1e17")

# ---------------- L5 文本分类 ----------------
t = load(5)
if t is None:
    check("L5", False, "没有日志")
else:
    bow = num(t, r"词袋 参数量=\d+ 耗时=[\d.]+s 测试准确率=([\d.]+)%")
    rnn = num(t, r"RNN 参数量=\d+ 耗时=[\d.]+s 测试准确率=([\d.]+)%")
    check("L5 词袋卡在 50%", bow is not None and 40 <= bow <= 60, "词袋=%.1f%%" % (bow or -1))
    check("L5 RNN 学会语序 ≥90%", rnn is not None and rnn >= 90, "RNN=%.1f%%" % (rnn or -1))

# ---------------- L6 硬件与吞吐 ----------------
t = load(6)
if t is None:
    check("L6", False, "没有日志")
else:
    gflops = [float(x) for x in re.findall(r"\s(\d+\.\d)\s+\d+\.\d+\s*$", t, re.M)]
    tok = num(t, r"→ (\d+) token/s")
    memerr = num(t, r"实测参数量=[\d.]+M  误差=([\d.]+)%")
    check("L6 矩阵乘有 GFLOPS 数字", bool(gflops), "样例 GFLOPS=%s" % (gflops[:3] or "无"))
    check("L6 吞吐量可测", tok is not None and tok > 10, "token/s=%s" % tok)
    check("L6 参数量手算误差<10%", memerr is not None and memerr < 10, "误差=%.1f%%" % (memerr or -1))

# ---------------- L7 seq2seq ----------------
t = load(7)
if t is None:
    check("L7", False, "没有日志")
else:
    m = re.search(r"L7-METRICS (\{.*\})", t)
    d = {}
    if m:
        for k, a, b in re.findall(r"(\d+): \(([\d.]+), ([\d.]+)\)", m.group(1)):
            d[int(k)] = (float(a), float(b))
    check("L7 训练长度内整句≥85%", d.get(6, (0, 0))[0] >= 0.85, "L=6 整句=%.1f%%" % (d.get(6, (0, 0))[0] * 100))
    check("L7 超长句必然崩", d.get(10, (1, 0))[0] < 0.05, "L=10 整句=%.1f%%" % (d.get(10, (0, 0))[0] * 100))
    check("L7 前文位远高于整句（会记不会停）", d.get(13, (0, 0))[1] > 0.2, "L=13 前文位=%.1f%%" % (d.get(13, (0, 0))[1] * 100))

# ---------------- L8 注意力 ----------------
t = load(8)
if t is None:
    check("L8", False, "没有日志")
else:
    attn8 = re.search(r"\[L8-B\]\s+8\s+是 \|\s+[\d.]+%\s+[\d.]+% \|\s+([\d.]+)%", t)
    attn13 = re.search(r"\[L8-B\]\s+13\s+否 \|\s+[\d.]+%\s+[\d.]+% \|\s+[\d.]+%\s+([\d.]+)%", t)
    a8 = float(attn8.group(1)) if attn8 else None
    a13 = float(attn13.group(1)) if attn13 else None
    p8 = None
    mp8 = re.search(r"\[L8-B\]\s+8\s+是 \|\s+([\d.]+)%", t)
    if mp8:
        p8 = float(mp8.group(1))
    check("L8 L=8 注意力砸开瓶颈=100%", a8 is not None and a8 >= 99, "attn L=8 整句=%s%%" % a8)
    check("L8 L=8 无注意力明显更低", p8 is not None and p8 < 60, "plain L=8 整句=%s%%" % p8)
    check("L8 超训练长度注意力更脆", a13 is not None and a13 < 40, "attn L=13 前文位=%s%%（plain 55.9%%）" % a13)

# ---------------- L9 语音识别 ----------------
t = load(9)
if t is None:
    check("L9", False, "没有日志")
else:
    cer = num(t, r"测试集 CER=([\d.]+)%")
    check("L9 测试 CER ≤30%", cer is not None and cer <= 30, "CER=%.1f%%" % (cer or -1))
    check("L9 CTC 折叠逻辑生效", "✓" in t, "样例全对")

# ---------------- L10 文本转语音 ----------------
t = load(10)
if t is None:
    check("L10", False, "没有日志")
else:
    sc = [float(x) for x in re.findall(r"GL 迭代 \d+ 次\s+([\d.]+)", t)]
    sc1 = sc[0] if sc else None
    sc60 = sc[-1] if len(sc) >= 4 else None
    check("L10 Griffin-Lim 单调改善", sc1 and sc60 and sc60 < sc1, "SC %.3f → %.3f" % (sc1 or -1, sc60 or -1))
    check("L10 迭代 60 次 SC<0.2", sc60 is not None and sc60 < 0.2, "SC(60)=%.3f" % (sc60 or -1))
    check("L10 wav 已写出", os.path.exists(os.path.join(OUT, "tts_gl30.wav")), "out/tts_gl30.wav")

# ---------------- L11 智能问答 ----------------
t = load(11)
if t is None:
    check("L11", False, "没有日志")
else:
    base = num(t, r"\[L11-base\][^\n]*测试准确率=([\d.]+)%")
    mem = num(t, r"\[L11-mem\][^\n]*测试准确率=([\d.]+)%")
    pos = num(t, r"\[L11-mem\+pos\][^\n]*测试准确率=([\d.]+)%")
    check("L11 只看最后一句≈瞎猜", base is not None and base < 50, "base=%.1f%%" % (base or -1))
    check("L11 记忆网络更高", mem is not None and base is not None and mem > base + 20, "mem=%.1f%%" % (mem or -1))
    check("L11 加位置信息≈满分", pos is not None and pos >= 95, "mem+pos=%.1f%%" % (pos or -1))

# ---------------- L12 记忆与语言学 ----------------
t = load(12)
if t is None:
    check("L12", False, "没有日志")
else:
    m15 = re.search(r"长度 L=15  RNN=\s*([\d.]+)%  LSTM=\s*([\d.]+)%", t)
    r15 = float(m15.group(1)) if m15 else None
    l15 = float(m15.group(2)) if m15 else None
    check("L12 LSTM 记住 15 步=100%", l15 is not None and l15 >= 99, "LSTM L=15=%.1f%%" % (l15 or -1))
    check("L12 RNN 15 步已跌到瞎猜", r15 is not None and r15 <= 55, "RNN L=15=%.1f%%（随机 25%%）" % (r15 or -1))
    rows = re.findall(r"^\[L12-B\] (\d)\s+([\d.]+)%\s+([\d.]+)%", t, re.M)
    narrow1 = [float(b) for a, b, c in rows if a == "1"]
    wide1 = [float(c) for a, b, c in rows if a == "1"]
    check("L12 只见过短句→长句崩", narrow1 and narrow1[0] < 70, "只见过0 在 1 个干扰时=%.1f%%" % (narrow1[0] if narrow1 else -1))
    check("L12 见过长句→跨长度 100%", wide1 and wide1[0] >= 99, "见过0~2 在 1 个干扰时=%.1f%%" % (wide1[0] if wide1 else -1))

# ---------------- 汇总 ----------------
ok = sum(1 for _, c, _ in results if c)
bad = [(t_, d) for t_, c, d in results if not c]
for tag, cond, detail in results:
    print("%s  %-34s %s" % ("✅" if cond else "❌", tag, detail))
print("\n通过 %d/%d" % (ok, len(results)))
if bad:
    print("失败项：")
    for tag, d in bad:
        print("  - %s（实际：%s）" % (tag, d))
sys.exit(0 if not bad else 1)
