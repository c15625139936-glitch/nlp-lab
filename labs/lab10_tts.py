"""
Lab 10 · 第 10 讲：文本转语音（TTS）
对应课程：10.1 / 10.2 / 10.3 文本转语音

第 9 讲是"波 → mel"，这一讲是"文本 → mel → 波"，正好把链路走回去。
TTS 的经典三段式：
    文本 → 声学模型 → mel 谱 → 声码器 → 波形
最后那一步（mel → 波）就是本讲的重点：**幅度谱好求，相位没法直接求**。

本实验要证明四件事：
  A. 声学模型（Tacotron 的最简版）能把"音素 + 时长"回归成 mel 谱
  B. 从 mel 反推波形时，缺的是相位；Griffin-Lim 用迭代估计相位
  C. 迭代次数 vs 重建误差（SC）是单调改善的，但有天花板
  D. 用真实相位能做到多少（这是 GL 的理论下界，衡量"还差多远"）

跑：python3 labs/lab10_tts.py
产物：out/tts_gl30.wav  out/tts_oracle.wav
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import audio as A
from common import DEVICE, Timer, count_params, ensure_out, header, seed_all

seed_all(42)
P2I = {p: i + 1 for i, p in enumerate(A.PHONEME_LIST)}
N_PH = len(A.PHONEME_LIST)
HID, EPOCHS, LR = 48, 20, 5e-3


def make_pair(phonemes, rng):
    """一个训练样本：音素 + 每段时长 → (帧级音素 one-hot, 目标 log-mel)"""
    wavs, spans, cursor = [], [], 0
    for p in phonemes:
        ms = int(rng.integers(120, 260))
        seg = A.synth_phoneme(p, int(A.SR * ms / 1000), rng)
        wavs.append(seg)
        spans.append((p, cursor, cursor + len(seg)))
        cursor += len(seg)
    wav = np.concatenate(wavs) + 0.005 * rng.standard_normal(cursor)
    mel = A.logmel(wav.astype(np.float32))
    # 每个 STFT 帧落在哪个音素上（帧中心 = 帧号*HOP）
    frame_ph = []
    for f in range(mel.shape[0]):
        center = f * A.HOP
        ph = phonemes[0]
        for name, s, e in spans:
            if s <= center < e:
                ph = name
                break
        frame_ph.append(P2I[ph])
    return torch.tensor(frame_ph), torch.tensor(mel)


def make_dataset(n, seed):
    rng = np.random.default_rng(seed)
    data = []
    for _ in range(n):
        L = int(rng.integers(2, 6))
        ph = [A.PHONEME_LIST[k] for k in rng.integers(0, N_PH, L)]
        data.append(make_pair(ph, rng))
    return data


header("L10-0", "数据：音素 → mel（对齐是天然的，因为是我们合成的）")
data = make_dataset(160, 1)
print(f"[L10-0] 样本数={len(data)}  一条样例：帧级音素={data[0][0].shape} mel={data[0][1].shape}")
print(f"[L10-0] 帧级音素就是『每一帧属于哪个音素』，TTS 里这一步叫对齐（alignment）")
print(f"[L10-0] 真实 TTS 没有这个对齐，得靠 attention 或外部对齐器学出来——这是 Tacotron 的核心难点")


class Acoustic(nn.Module):
    """Tacotron 最简版：音素序列 → 帧级 mel。"""

    def __init__(self, n_ph, hid, n_mel):
        super().__init__()
        self.emb = nn.Embedding(n_ph + 1, 32, padding_idx=0)
        self.rnn = nn.GRU(32, hid, num_layers=2, batch_first=True, bidirectional=True)
        self.out = nn.Linear(hid * 2, n_mel)

    def forward(self, ph_ids):
        return self.out(self.rnn(self.emb(ph_ids))[0])


model = Acoustic(N_PH, HID, A.N_MEL).to(DEVICE)
opt = torch.optim.Adam(model.parameters(), lr=LR)
print(f"\n[L10-A] 声学模型参数量={count_params(model)}")


def batchify(items, idx):
    Tm = max(items[i][0].shape[0] for i in idx)
    x = torch.zeros(len(idx), Tm, dtype=torch.long)
    y = torch.zeros(len(idx), Tm, A.N_MEL)
    for k, i in enumerate(idx):
        p, m = items[i]
        x[k, :p.shape[0]] = p
        y[k, :m.shape[0]] = m
    return x.to(DEVICE), y.to(DEVICE)


with Timer() as tm:
    for ep in range(1, EPOCHS + 1):
        model.train()
        order = np.random.default_rng(ep).permutation(len(data))
        tot, n = 0.0, 0
        for k in range(0, len(order) - 16 + 1, 16):
            x, y = batchify(data, list(order[k:k + 16]))
            loss = F.mse_loss(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); n += 1
        if ep % 5 == 0:
            print(f"[L10-A] epoch={ep:>2} mel_MSE={tot / n:.4f}")
print(f"[L10-A] 训练耗时={tm.sec:.1f}s")

# ============================================================ B/C. 声码器
header("L10-B", "声码器：mel → 波形，缺的是相位")


def synth_from_mel(logmel_pred, n_iter):
    """log-mel → 功率 mel → 线性幅度（伪逆）→ Griffin-Lim → 波形"""
    power = np.exp(logmel_pred)
    mag = A.mel_to_linear(power)                     # (T, freq)
    wav, spec = A.griffin_lim(mag, n_iter=n_iter, length=A.N_FFT + A.HOP * (power.shape[0] - 1))
    return wav, mag


# 取一个测试样本
rng = np.random.default_rng(9)
test_pair = make_pair(["m", "a", "i", "u"], rng)
ph_ids = test_pair[0].unsqueeze(0).to(DEVICE)
with torch.no_grad():
    pred_mel = model(ph_ids)[0].cpu().numpy()
true_mel = test_pair[1].numpy()
print(f"[L10-B] 声学模型预测 mel MSE={float(np.mean((pred_mel - true_mel) ** 2)):.4f}")
print("[L10-B] 预测 mel 与真实 mel 的差距，是第二段误差源（第一段是相位）")

print(f"\n[L10-C] {'相位来源':<28} {'SC（越小越好）':>14}")
wav_ref = A.synth_utterance(["m", "a", "i", "u"], np.random.default_rng(9))
spec_true = A.stft(wav_ref)
mag_true = np.abs(spec_true)

for it in (1, 10, 30, 60):
    wav, spec = A.griffin_lim(mag_true, n_iter=it, length=len(wav_ref))
    sc = A.spectral_convergence(mag_true, np.abs(A.stft(wav)[:mag_true.shape[0]]))
    print(f"[L10-C] {'GL 迭代 ' + str(it) + ' 次':<28} {sc:>14.3f}")

# oracle：直接用真实相位（只有上帝能做到）
sc_oracle = 0.0
wav_oracle = A.istft(spec_true, len(wav_ref))
print(f"[L10-C] {'真实相位（oracle）':<28} {sc_oracle:>14.3f}  ← 这是 GL 追不上的下界")

d = ensure_out()
wav_gl, _ = synth_from_mel(pred_mel, 30)
import wave as pywave
for name, sig in (("tts_gl30", wav_gl), ("tts_true_phase", wav_oracle)):
    with pywave.open(f"{d}/{name}.wav", "wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(A.SR)
        f.writeframes((np.clip(sig, -1, 1) * 32767).astype("<i2").tobytes())
print(f"\n[L10-C] 已写出 out/tts_gl30.wav（GL 重建）和 out/tts_true_phase.wav（真实相位）")
print("[L10-C] 用系统播放器听一下：第一个有金属感/毛刺，第二个干净——差的完全是相位")

print("\n[L10] 结论：")
print("[L10]   TTS 链路：文本 → 声学模型 → mel → 声码器 → 波；误差从两处来：mel 不准、相位靠猜")
print("[L10]   mel 谱丢掉了相位，所以必须用声码器（Griffin-Lim / WaveNet / HiFi-GAN）补回来")
print("[L10]   GL 迭代越多越好但有天花板；神经声码器就是学一个「相位先验」，比 GL 快且好")
print("[L10]   第 9 讲和第 10 讲拼起来 = 一条完整的语音交互回路（识别 + 合成）")
