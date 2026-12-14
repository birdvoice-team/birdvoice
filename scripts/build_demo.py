"""Собирает сводку по демо-записям и запасные данные для сайта.

Основной инференс на сайте идёт в браузере (web/audio-ml.js + web/models/bird_cnn.onnx),
а этот скрипт считает те же ответы в Python и обновляет:
  - web/data/clips.json    — список записей, точность и ошибки для блока «Результаты»;
  - web/data/timeline/*.json и web/spectrograms/*.png — запасной вариант, если
    ONNX Runtime Web не запустился.

Запуск из корня репозитория:
    python scripts/build_demo.py

Нужны torch, numpy, Pillow и папка model/bird_cnn.pt.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
for p in (BASE / "app", BASE / "vendor"):
    if p.exists():
        sys.path.insert(0, str(p))

from infer import BirdModel, clip_by_id, load_clips, spectrogram_png  # noqa: E402


def main() -> None:
    clips = load_clips()
    model = BirdModel()
    data_dir = BASE / "web" / "data"
    timeline_dir = data_dir / "timeline"
    spec_dir = BASE / "web" / "spectrograms"
    timeline_dir.mkdir(parents=True, exist_ok=True)
    spec_dir.mkdir(parents=True, exist_ok=True)

    summary_clips = []
    n_windows = 0
    n_windows_ok = 0
    t0 = time.time()
    for i, c in enumerate(clips, 1):
        path = BASE / c["file"]
        tl = model.timeline(path)
        mean_p = np.mean([w["probs"] for w in tl["windows"]], axis=0)
        order = np.argsort(mean_p)[::-1]
        top = tl["species"][order[0]]
        prob = float(mean_p[order[0]])
        ok = top == c["species"]
        for w in tl["windows"]:
            n_windows += 1
            if w["top"][0]["species"] == c["species"]:
                n_windows_ok += 1
        (timeline_dir / f"{c['id']}.json").write_text(
            json.dumps(tl, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        (spec_dir / f"{c['id']}.png").write_bytes(
            spectrogram_png(path, width=1100, height=320)
        )
        summary_clips.append({
            **c,
            "prediction": top,
            "prob": round(prob, 4),
            "correct": bool(ok),
            "n_windows": len(tl["windows"]),
            "timeline": f"data/timeline/{c['id']}.json",
            "spectrogram": f"spectrograms/{c['id']}.png",
        })
        mark = "OK" if ok else "мимо"
        print(f"[{i:02d}/{len(clips)}] {c['id']:20s} -> {top:14s} {prob*100:5.1f}%  {mark}")

    new = [x for x in summary_clips if not x.get("seen_in_training")]
    seen = [x for x in summary_clips if x.get("seen_in_training")]
    summary = {
        "val_acc": model.val_acc,
        "n_classes": len(model.classes),
        "classes": model.classes,
        "n_clips": len(summary_clips),
        "n_new": len(new),
        "new_correct": sum(x["correct"] for x in new),
        "n_seen": len(seen),
        "seen_correct": sum(x["correct"] for x in seen),
        "n_windows": n_windows,
        "windows_correct": n_windows_ok,
        "clips": summary_clips,
    }
    (data_dir / "clips.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nготово за {time.time()-t0:.1f} с: {len(summary_clips)} записей, "
          f"новые {summary['new_correct']}/{summary['n_new']}, "
          f"знакомые {summary['seen_correct']}/{summary['n_seen']}, "
          f"окна {n_windows_ok}/{n_windows}")


if __name__ == "__main__":
    main()
