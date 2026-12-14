"""Проверка демонстрационных записей: что модель отвечает на каждую.

Разделяет записи на «виденные при обучении» и «новые» — вторая колонка и есть
честная проверка обобщения.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "app"))

from infer import BirdModel  # noqa: E402


def main() -> None:
    clips = json.loads((BASE / "clips.json").read_text(encoding="utf-8"))
    model = BirdModel()

    rows = []
    for c in clips:
        tl = model.timeline(BASE / c["file"])
        mean_p = np.mean([w["probs"] for w in tl["windows"]], axis=0)
        order = np.argsort(mean_p)[::-1]
        top = tl["species"][order[0]]
        rows.append({
            "id": c["id"], "truth": c["species"], "top": top,
            "prob": float(mean_p[order[0]]),
            "ok": top == c["species"],
            "seen": c.get("seen_in_training", False),
            "n": len(tl["windows"]),
        })

    for r in rows:
        flag = "видел" if r["seen"] else "новая"
        mark = "верно" if r["ok"] else "ОШИБКА"
        print(f"  {r['id']:20s} {flag:6s} правда={r['truth']:14s} "
              f"ответ={r['top']:14s} {r['prob']*100:5.1f}%  {mark}")

    unseen = [r for r in rows if not r["seen"]]
    seen = [r for r in rows if r["seen"]]
    print()
    if unseen:
        ok = sum(r["ok"] for r in unseen)
        print(f"Новые записи (не были в обучении): {ok}/{len(unseen)} = "
              f"{ok/len(unseen)*100:.0f}%")
    if seen:
        ok = sum(r["ok"] for r in seen)
        print(f"Знакомые записи (были в обучении): {ok}/{len(seen)} = "
              f"{ok/len(seen)*100:.0f}%")
    print(f"\nВсего: {sum(r['ok'] for r in rows)}/{len(rows)}")


if __name__ == "__main__":
    main()
