"""Демонстрация: как нейросеть «слышит» птицу.

Показывает три вещи, которые понятны учителю без программирования:
  1. спектрограмму записи прямо в консоли (символами);
  2. ту же спектрограмму картинкой в demo_output/;
  3. ответ модели: топ-3 вида с вероятностями.

Запуск:  demo\\2_Птица_по_голосу.bat [путь_к_wav]
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from PIL import Image

from mel import load_wav, mel_spectrogram, to_db
from predict import predict_file

OUT = ROOT / "demo" / "demo_output"
RAMP = " .:-=+*#%@"


def ascii_spectrogram(S: np.ndarray, cols: int = 72, rows: int = 14) -> str:
    """Сжимаем мел-спектрограмму до размера консоли и рисуем символами.

    Яркость растягиваем по 5-95 перцентилям: так на рисунке видна структура
    песни (трели, свисты), а не просто «светлая каша» из громких полос.
    """
    mels, frames = S.shape
    lo, hi = np.percentile(S, 5), np.percentile(S, 99)
    out = []
    for r in range(rows):
        r0, r1 = int(r * mels / rows), int((r + 1) * mels / rows)
        band = S[mels - r1:mels - r0]           # сверху — высокие частоты
        line = []
        for c in range(cols):
            c0, c1 = int(c * frames / cols), int((c + 1) * frames / cols)
            v = float(band[:, c0:max(c1, c0 + 1)].mean())
            v = max(0.0, min(1.0, (v - lo) / (hi - lo + 1e-6))) ** 1.8
            line.append(RAMP[int(v * (len(RAMP) - 1))])
        out.append("".join(line))
    return "\n".join(out)


def save_png(S: np.ndarray, path: Path, title: str = "") -> None:
    """Спектрограмма в PNG: тёмное — тихо, светлое — громко."""
    v = (S - S.min()) / (S.max() - S.min() + 1e-6)
    img = Image.fromarray((v * 255).astype(np.uint8))
    img = img.resize((640, 280), Image.BICUBIC).transpose(Image.FLIP_TOP_BOTTOM)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("L").save(path)


def main() -> None:
    if len(sys.argv) > 1:
        wav = Path(sys.argv[1])
    else:
        files = sorted((ROOT / "data" / "09_birds" / "audio").rglob("*.wav"))
        if not files:
            raise SystemExit("Нет записей: сначала запустите 09_birds/download_data.py")
        wav = random.choice(files)

    x, sr = load_wav(wav)
    print("=" * 64)
    print(f"Запись:  {wav.name}")
    print(f"Вид:     {wav.parent.name}   (это «правильный ответ»)")
    print(f"Длина:   {len(x)/sr:.1f} с,  частота {sr} Гц")
    print("=" * 64)

    S = to_db(mel_spectrogram(x, sr, n_mels=64, hop=512))
    S = S - S.max()

    print("\nТак запись выглядит для нейросети (мел-спектрограмма):")
    print("высокие частоты")
    print(ascii_spectrogram(S))
    print("низкие частоты")
    print(" "*8 + f"время, {len(x)/sr:.0f} с " + " " * 30 + "яркость = громкость")

    png = OUT / f"spectrogram_{wav.parent.name}.png"
    save_png(S, png)
    print(f"\nКартинка сохранена: {png}")

    print("\nОтвет модели (топ-3):")
    preds = predict_file(wav, top=3, tta=8)
    for i, (name, p) in enumerate(preds, 1):
        bar = "#" * int(p * 45)
        mark = "  <- верно" if name == wav.parent.name and i == 1 else ""
        print(f"  {i}. {name:14s} {p*100:5.1f}%  {bar}{mark}")

    top1 = preds[0][0]
    print("\n" + "-" * 64)
    if top1 == wav.parent.name:
        print(f"Модель ответила правильно: {top1}")
    else:
        print(f"Модель ошиблась: сказала {top1}, а на записи {wav.parent.name}")
    print("Низкая уверенность — это нормально: записей в обучении было мало.")
    print("-" * 64)


if __name__ == "__main__":
    main()

