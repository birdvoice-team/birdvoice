"""Мел-спектрограмма на чистом NumPy — без librosa.

Зачем свой код: на школьном ноутбуке не всегда ставится librosa (тянет numba),
а понять, «что видит» нейросеть, проще, когда фильтрбанк написан явно.
Если librosa всё же есть, результат совпадает с librosa.feature.melspectrogram
с точностью до нормировки.

Использование:
    from mel import load_wav, mel_spectrogram, to_db
    x, sr = load_wav("bird.wav")
    S = to_db(mel_spectrogram(x, sr, n_mels=128))
"""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np


def load_wav(path: str | Path, target_sr: int | None = None) -> tuple[np.ndarray, int]:
    """Читает PCM WAV в float32 [-1, 1]. Ресемплинг — линейной интерполяцией."""
    with wave.open(str(path)) as w:
        sr = w.getframerate()
        n_ch = w.getnchannels()
        width = w.getsampwidth()
        frames = w.readframes(w.getnframes())

    if width == 2:
        data = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 1:
        data = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128) / 128.0
    elif width == 4:
        data = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2**31
    else:
        raise ValueError(f"неизвестная разрядность: {width*8} бит")

    if n_ch > 1:
        data = data.reshape(-1, n_ch).mean(axis=1)

    if target_sr and target_sr != sr:
        n_new = int(round(len(data) * target_sr / sr))
        idx = np.linspace(0, len(data) - 1, n_new)
        data = np.interp(idx, np.arange(len(data)), data).astype(np.float32)
        sr = target_sr

    return data, sr


def _mel_filterbank(sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    """Треугольные фильтры на мель-шкале (формула HTK)."""
    def hz2mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel2hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    fmax = fmax or sr / 2
    mel_pts = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    hz_pts = mel2hz(mel_pts)
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(int)
    bins = np.clip(bins, 0, n_fft // 2)

    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        lo, ce, hi = bins[m - 1], bins[m], bins[m + 1]
        if ce == lo:
            ce = lo + 1
        if hi <= ce:
            hi = ce + 1
        fb[m - 1, lo:ce] = np.linspace(0, 1, ce - lo, endpoint=False)
        fb[m - 1, ce:hi] = np.linspace(1, 0, hi - ce, endpoint=False)
    return fb


def mel_spectrogram(signal: np.ndarray, sr: int, n_fft: int = 1024, hop: int = 256,
                    n_mels: int = 128, fmin: float = 60.0, fmax: float | None = None,
                    center: bool = True) -> np.ndarray:
    """Возвращает (n_mels, n_frames) — мощность по мел-полосам."""
    signal = np.asarray(signal, dtype=np.float32)
    if center:
        signal = np.pad(signal, n_fft // 2, mode="reflect")

    n_frames = 1 + (len(signal) - n_fft) // hop
    if n_frames <= 0:  # слишком короткий фрагмент — дотягиваем нулями
        signal = np.pad(signal, (0, n_fft - len(signal)))
        n_frames = 1

    frames = np.lib.stride_tricks.as_strided(
        signal, shape=(n_frames, n_fft),
        strides=(signal.strides[0] * hop, signal.strides[0]), writeable=False,
    )
    window = np.hanning(n_fft).astype(np.float32)
    spec = np.fft.rfft(frames * window, axis=1)
    power = (np.abs(spec) ** 2).T  # (freq, time)

    fb = _mel_filterbank(sr, n_fft, n_mels, fmin, fmax)
    return fb @ power


def to_db(S: np.ndarray, ref: float = 1.0, amin: float = 1e-10, top_db: float = 80.0) -> np.ndarray:
    """Логарифмическая шкала (дБ), как librosa.power_to_db."""
    S = np.maximum(S, amin)
    db = 10.0 * np.log10(S / max(ref, amin))
    return np.maximum(db, db.max() - top_db)


def log_mel_patch(path: str | Path, sr: int = 32000, seconds: float = 5.0,
                  n_mels: int = 128, hop: int = 256) -> np.ndarray:
    """Готовый вход нейросети: (n_mels, T) в дБ, нормированный в [0, 1]."""
    x, sr = load_wav(path, target_sr=sr)
    need = int(sr * seconds)
    if len(x) < need:
        x = np.pad(x, (0, need - len(x)))
    else:
        start = np.random.randint(0, len(x) - need + 1)
        x = x[start:start + need]
    S = to_db(mel_spectrogram(x, sr, hop=hop, n_mels=n_mels))
    S = (S - S.min()) / (S.max() - S.min() + 1e-6)
    return S.astype(np.float32)


if __name__ == "__main__":
    import sys

    p = sys.argv[1] if len(sys.argv) > 1 else None
    if not p:
        print(__doc__)
        sys.exit(0)
    patch = log_mel_patch(p)
    print("форма:", patch.shape, "min/max:", patch.min(), patch.max())
