"""Быстрый разбор одного файла в консоли — без браузера.

    python app\\cli.py путь\\к\\записи.wav
"""
from __future__ import annotations

import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]      # ПТИЦЫ
sys.path.insert(0, str(BASE / "app"))

from infer import BirdModel  # noqa: E402


def bar(p: float, width: int = 34) -> str:
    n = int(round(p * width))
    return "#" * n + "." * (width - n)


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        return

    path = Path(sys.argv[1])
    if not path.exists():
        raise SystemExit(f"Нет такого файла: {path}")

    print("=" * 68)
    print(f"Файл: {path.name}")
    print("=" * 68)

    model = BirdModel()
    tl = model.timeline(path)

    print(f"\nДлительность: {tl['duration']:.1f} с   "
          f"окно {tl['window']:.0f} с, шаг {tl['step']:.1f} с")
    print(f"Модель обучена на {len(model.classes)} видах, "
          f"валидационная точность {model.val_acc*100:.0f}%\n")

    # сводка по всей записи: усредняем вероятности по окнам
    import numpy as np
    mean_p = np.mean([w["probs"] for w in tl["windows"]], axis=0)
    order = np.argsort(mean_p)[::-1]

    # имя файла вида «01-Bambusicola-1.wav» — оттуда берём правильный ответ,
    # если файл назван иначе (например, своя запись), просто не подписываем
    parts = path.stem.split("-")
    expected = parts[1] if len(parts) >= 2 else None

    print("Ответ по всей записи:")
    for i in order[:5]:
        mark = "  <- вид записан" if expected == tl["species"][i] else ""
        print(f"  {tl['species'][i]:14s} {mean_p[i]*100:5.1f}%  {bar(mean_p[i])}{mark}")

    print("\nПо времени (что модель «слышит» по ходу записи):")
    for w in tl["windows"]:
        b = w["top"][0]
        print(f"  {w['t']:5.1f} с   {b['species']:14s} {b['prob']*100:5.1f}%")


if __name__ == "__main__":
    main()
