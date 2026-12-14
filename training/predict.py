"""Проект 9: предсказание вида птицы по записи.

Запуск:
    python predict.py path/to/record.wav
    python predict.py path/to/record.wav --top 3 --tta 5
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mel import load_wav, mel_spectrogram, to_db
from train_cnn import BirdCNN

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def load_model(device: torch.device):
    ckpt = torch.load(RESULTS / "bird_cnn.pt", map_location=device, weights_only=False)
    classes = ckpt["classes"]
    model = BirdCNN(len(classes)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, classes, ckpt


def predict_file(path: str | Path, top: int = 3, tta: int = 5,
                 device: str | None = None) -> list[tuple[str, float]]:
    """Вероятности по видам. tta — сколько случайных окон усреднить."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, classes, ckpt = load_model(device)

    n_mels, hop = ckpt["n_mels"], ckpt["hop"]
    need = int(ckpt["sr"] * ckpt["seconds"])
    n_frames = ckpt["n_frames"]

    x, sr = load_wav(path, target_sr=ckpt["sr"])
    if len(x) < need:
        x = np.pad(x, (0, need - len(x)))

    probs = np.zeros(len(classes), dtype=np.float64)
    starts = [0] if len(x) <= need or tta <= 1 else \
        np.random.randint(0, len(x) - need + 1, size=tta)
    with torch.no_grad():
        for s in starts:
            seg = x[s:s + need]
            S = to_db(mel_spectrogram(seg, sr, n_mels=n_mels, hop=hop))
            S = S - S.max()
            T = S.shape[1]
            if T >= n_frames:
                if len(starts) == 1:
                    S = S[:, (T - n_frames) // 2:(T - n_frames) // 2 + n_frames]
                else:
                    k = np.random.randint(0, T - n_frames + 1)
                    S = S[:, k:k + n_frames]
            else:
                S = np.pad(S, ((0, 0), (0, n_frames - T)))
            S = np.clip(S, -80.0, 0.0)
            S = (S + 80.0) / 80.0
            t = torch.from_numpy(S).unsqueeze(0).unsqueeze(0).float().to(device)
            p = torch.softmax(model(t), dim=1).cpu().numpy()[0]
            probs += p
    probs /= len(starts)

    order = np.argsort(probs)[::-1][:top]
    return [(classes[i], float(probs[i])) for i in order]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--tta", type=int, default=5)
    args = ap.parse_args()

    preds = predict_file(args.audio, top=args.top, tta=args.tta)
    print(f"\nФайл: {args.audio}")
    for name, p in preds:
        bar = "#" * int(p * 40)
        print(f"  {name:14s} {p*100:5.1f}%  {bar}")

    # удобно для Telegram-бота
    print("\nJSON:", json.dumps([{"species": n, "prob": round(p, 4)} for n, p in preds],
                                ensure_ascii=False))


if __name__ == "__main__":
    main()
