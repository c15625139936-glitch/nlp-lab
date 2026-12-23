"""
音频工具（第 9、10 讲共用）：合成语音 → 频谱 → mel → Griffin-Lim 重建

为什么要自己实现而不是调 torchaudio/librosa：
  1. 0 依赖，clone 就能跑
  2. 每一行都能对上教材公式，出错时知道错在哪
  3. 第 9 讲（识别）和第 10 讲（合成）用**同一套** STFT，正向反向才能闭环
"""
import numpy as np

SR = 8000            # 采样率 8kHz：电话音质，够做音素识别，计算量小
N_FFT = 256          # 32ms 窗
HOP = 80             # 10ms 帧移 → 每秒 100 帧
WIN = 256
N_MEL = 26

# 8 个"音素"：用两处共振峰（formant）区分，这是语音学里区分元音的主要依据
PHONEMES = {
    "a": (730, 1090, 0.05),
    "i": (270, 2290, 0.05),
    "u": (300, 870, 0.05),
    "e": (530, 1840, 0.05),
    "o": (570, 840, 0.05),
    "m": (250, 1100, 0.08),    # 鼻音：低频共振，能量集中
    "s": (3200, 3800, 0.90),   # 摩擦音：高频噪声
    "t": (2400, 3000, 0.70),   # 爆破音：中高频噪声
}
PHONEME_LIST = list(PHONEMES.keys())


def synth_phoneme(name, n_samples, rng):
    """合成一个音素：两个共振峰正弦 + 噪声（摩擦音占比高）+ 淡入淡出。"""
    f1, f2, noise_ratio = PHONEMES[name]
    t = np.arange(n_samples) / SR
    jitter = 1.0 + 0.03 * rng.standard_normal()          # 说话人/音高抖动
    sig = (0.6 * np.sin(2 * np.pi * f1 * jitter * t)
           + 0.4 * np.sin(2 * np.pi * f2 * jitter * t))
    noise = rng.standard_normal(n_samples)
    sig = (1 - noise_ratio) * sig + noise_ratio * noise
    env = np.ones(n_samples)
    fade = max(1, int(0.01 * SR))
    env[:fade] = np.linspace(0, 1, fade)
    env[-fade:] = np.linspace(1, 0, fade)
    return sig * env * 0.5


def synth_utterance(phoneme_names, rng):
    """把若干音素拼成一句话，每段时长随机（模拟语速变化）。"""
    parts = []
    for p in phoneme_names:
        ms = int(rng.integers(120, 260))                 # 120~260ms
        parts.append(synth_phoneme(p, int(SR * ms / 1000), rng))
    sig = np.concatenate(parts)
    sig = sig + 0.005 * rng.standard_normal(len(sig))     # 加一点底噪
    return sig.astype(np.float32)


def _hann(n):
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / (n - 1))


def stft(x):
    """短时傅里叶变换 → 复数谱 (frames, N_FFT//2+1)。"""
    win = _hann(WIN)
    pad = np.pad(x, (N_FFT // 2, N_FFT // 2), mode="reflect")
    n_frames = 1 + (len(pad) - N_FFT) // HOP
    frames = np.stack([pad[i * HOP:i * HOP + N_FFT] * win for i in range(n_frames)])
    return np.fft.rfft(frames, n=N_FFT, axis=1)


def istft(spec, length):
    """逆 STFT（重叠相加），返回时域波形。"""
    win = _hann(WIN)
    frames = np.fft.irfft(spec, n=N_FFT, axis=1) * win
    total = N_FFT + HOP * (len(frames) - 1)
    out = np.zeros(total)
    norm = np.zeros(total)
    for i, fr in enumerate(frames):
        out[i * HOP:i * HOP + N_FFT] += fr
        norm[i * HOP:i * HOP + N_FFT] += win ** 2
    out = out / np.maximum(norm, 1e-8)
    out = out[N_FFT // 2: N_FFT // 2 + length]
    return out.astype(np.float32)


def hz_to_mel(f):
    return 2595 * np.log10(1 + f / 700.0)


def mel_to_hz(m):
    return 700 * (10 ** (m / 2595.0) - 1)


def mel_filterbank(n_mel=N_MEL, n_fft=N_FFT, sr=SR):
    """三角滤波器组：(n_mel, n_fft//2+1)"""
    mels = np.linspace(hz_to_mel(0), hz_to_mel(sr / 2), n_mel + 2)
    hz = mel_to_hz(mels)
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    fb = np.zeros((n_mel, len(freqs)))
    for i in range(n_mel):
        lo, ce, hi = hz[i], hz[i + 1], hz[i + 2]
        left = (freqs - lo) / max(ce - lo, 1e-6)
        right = (hi - freqs) / max(hi - ce, 1e-6)
        fb[i] = np.maximum(0, np.minimum(left, right))
    return fb


_FB = mel_filterbank()


def logmel(x):
    """波形 → 对数 mel 谱 (frames, N_MEL)。这是声学模型的标准输入。"""
    mag = np.abs(stft(x))
    mel = mag @ _FB.T
    return np.log(mel + 1e-6).astype(np.float32)


def mel_to_linear(mel_power, n_fft=N_FFT):
    """mel 功率谱 → 线性频谱幅度（用最小二乘伪逆）。"""
    pinv = np.linalg.pinv(_FB)          # (n_freq, n_mel)
    return np.maximum(mel_power @ pinv.T, 1e-10)


def griffin_lim(mag, n_iter=30, init_phase=None, rng=None, length=None):
    """Griffin-Lim：只用幅度谱迭代估计相位，然后逆变换回波形。
    这就是第 10 讲里"声码器"的最小实现——TTS 的最后一公里。"""
    rng = rng or np.random.default_rng(0)
    if init_phase is None:
        phase = np.exp(2j * np.pi * rng.random(mag.shape))
    else:
        phase = init_phase
    spec = mag * phase
    length = length or (N_FFT + HOP * (len(mag) - 1))
    for _ in range(n_iter):
        wav = istft(spec, length)
        cur = stft(wav)[:mag.shape[0]]        # 边缘帧数对齐（reflect padding 会多出几帧）
        phase = np.exp(1j * np.angle(cur))
        spec = mag * phase
    wav = istft(spec, length)
    return wav, mag * phase


def spectral_convergence(mag_true, mag_est):
    return float(np.linalg.norm(mag_true - mag_est) / (np.linalg.norm(mag_true) + 1e-9))
