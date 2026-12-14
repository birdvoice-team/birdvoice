"""Модель, предсказания по окнам и картинка спектрограммы.

Всё, что нужно демонстрации: загрузить BirdCNN, посчитать вероятности для
скользящих 5-секундных окон и нарисовать спектрограмму записи.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from mel import load_wav, mel_spectrogram, to_db

BASE = Path(__file__).resolve().parents[1]          # папка ПТИЦЫ
MODEL_DIR = BASE / "model"
CLIPS_JSON = BASE / "clips.json"

# ---- параметры, с которыми обучалась модель (берём из чекпойнта) ----------


class BirdCNN(nn.Module):
    """Точно та же архитектура, что в train_cnn.py."""

    def __init__(self, n_classes: int):
        super().__init__()
        ch = [1, 32, 64, 128, 128]
        blocks = []
        for i in range(len(ch) - 1):
            blocks += [
                nn.Conv2d(ch[i], ch[i + 1], 3, padding=1, bias=False),
                nn.BatchNorm2d(ch[i + 1]),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
        self.features = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(ch[-1], n_classes))

    def forward(self, x):
        x = self.features(x)
        x = x.mean(dim=(2, 3))
        return self.head(x)


class BirdModel:
    def __init__(self) -> None:
        ckpt = torch.load(MODEL_DIR / "bird_cnn.pt", map_location="cpu",
                          weights_only=False)
        self.classes: list[str] = ckpt["classes"]
        self.sr = ckpt.get("sr", 32000)
        self.n_mels = ckpt.get("n_mels", 64)
        self.hop = ckpt.get("hop", 512)
        self.seconds = ckpt.get("seconds", 5.0)
        self.n_frames = ckpt.get("n_frames", int(self.sr * self.seconds / self.hop))
        self.val_acc = ckpt.get("val_acc")

        self.model = BirdCNN(len(self.classes))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

    # ------------------------------------------------------------------ окна
    def _probs_from_patch(self, S: np.ndarray) -> np.ndarray:
        """Вероятности по готовому куску мел-спектрограммы (n_mels, n_frames)."""
        nf = self.n_frames
        if S.shape[1] < nf:
            S = np.pad(S, ((0, 0), (0, nf - S.shape[1])))
        else:
            S = S[:, :nf]
        S = np.clip(S, -80.0, 0.0)
        S = (S + 80.0) / 80.0
        t = torch.from_numpy(S.astype(np.float32)).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            p = torch.softmax(self.model(t), dim=1)[0].numpy()
        return p

    def timeline(self, path: Path, step_seconds: float = 1.0) -> dict:
        """Предсказания по времени: окно n_frames каждые step_seconds секунд."""
        x, sr = load_wav(path, target_sr=self.sr)
        duration = len(x) / sr

        S = to_db(mel_spectrogram(x, sr, n_mels=self.n_mels, hop=self.hop))
        S = S - S.max()
        total_frames = S.shape[1]

        step_frames = max(1, int(step_seconds * sr / self.hop))
        last_start = max(total_frames - self.n_frames, 0)
        starts = list(range(0, last_start + step_frames, step_frames))

        windows = []
        for st in starts:
            probs = self._probs_from_patch(S[:, st:st + self.n_frames])
            top = np.argsort(probs)[::-1][:3]
            windows.append({
                "t": round(st * self.hop / sr, 2),
                "probs": [round(float(v), 4) for v in probs],
                "top": [{"species": self.classes[i], "prob": round(float(probs[i]), 3)}
                        for i in top],
            })
        return {"species": self.classes, "duration": round(duration, 2),
                "window": self.seconds, "step": step_seconds, "windows": windows}


# ---------------------------------------------------------------- спектрограмма
_STOPS = [
    (0.00, (10, 8, 40)),
    (0.25, (60, 20, 110)),
    (0.50, (150, 40, 110)),
    (0.75, (230, 90, 60)),
    (1.00, (255, 240, 170)),
]


def _colormap(v: np.ndarray) -> np.ndarray:
    """Простая «магма»: тёмно-фиолетовый -> оранжевый -> светло-жёлтый."""
    v = np.clip(v, 0.0, 1.0)
    out = np.zeros(v.shape + (3,), dtype=np.uint8)
    for i in range(len(_STOPS) - 1):
        p0, c0 = _STOPS[i]
        p1, c1 = _STOPS[i + 1]
        m = (v >= p0) & (v <= p1)
        k = ((v[m] - p0) / (p1 - p0))[:, None]
        for ch in range(3):
            out[m, ch] = (c0[ch] + (c1[ch] - c0[ch]) * k[:, 0]).astype(np.uint8)
    return out


def spectrogram_png(path: Path, width: int = 1200, height: int = 340) -> bytes:
    """Спектрограмма всей записи как PNG (без matplotlib)."""
    from PIL import Image

    x, sr = load_wav(path, target_sr=32000)
    S = to_db(mel_spectrogram(x, sr, n_mels=96, hop=256))
    S = S - S.max()
    S = np.clip(S, -80.0, 0.0)

    lo, hi = np.percentile(S, 2), np.percentile(S, 99.5)
    v = np.clip((S - lo) / (hi - lo + 1e-9), 0, 1) ** 1.3

    rgb = _colormap(v)                       # (mels, frames, 3)
    img = Image.fromarray(rgb).transpose(Image.FLIP_TOP_BOTTOM)
    img = img.resize((width, height), Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------- записи
def _wav_seconds(path: Path) -> float:
    import wave
    try:
        with wave.open(str(path)) as w:
            return w.getnframes() / float(w.getframerate())
    except Exception:
        return 0.0


def load_clips() -> list[dict]:
    """Список записей + всё, что просто положили в папку audio.

    Так можно добавить свою запись без правки кода: скопировали .wav в audio —
    она появилась в списке с пометкой «неизвестный вид».
    """
    known = json.loads(CLIPS_JSON.read_text(encoding="utf-8")) if CLIPS_JSON.exists() else []
    by_file = {c["file"] for c in known}

    audio_dir = BASE / "audio"
    if audio_dir.is_dir():
        for f in sorted(audio_dir.glob("*.wav")):
            rel = f"audio/{f.name}"
            if rel in by_file:
                continue
            known.append({
                "id": f.stem,
                "file": rel,
                "species": "—",
                "seconds": round(_wav_seconds(f), 1),
                "size_mb": round(f.stat().st_size / 1e6, 2),
                "seen_in_training": False,
                "user_added": True,
            })
    return known


def clip_by_id(clip_id: str) -> dict | None:
    for c in load_clips():
        if c["id"] == clip_id:
            return c
    return None
