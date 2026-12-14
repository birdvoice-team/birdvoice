"""Проект 9 «Определение птиц по голосу»: скачивание датасета.

Источник: HuggingFace `sakei/Bird_audio_in_China` — реальные полевые записи,
разложенные по папкам-таксонам.

Запуск:
    python download_data.py --species 12 --per-species 12
Результат:
    projects/data/09_birds/audio/<таксон>/*.wav
    projects/data/09_birds/labels.csv
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import urllib.request
from pathlib import Path

REPO = "sakei/Bird_audio_in_China"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/main"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "09_birds" / "audio"
LABELS = ROOT / "data" / "09_birds" / "labels.csv"


def list_files() -> dict[str, list[tuple[str, int]]]:
    url = f"https://huggingface.co/api/datasets/{REPO}/tree/main?recursive=true"
    with urllib.request.urlopen(url, timeout=120) as r:
        tree = json.load(r)
    by_species: dict[str, list[tuple[str, int]]] = collections.defaultdict(list)
    for item in tree:
        path = item["path"]
        if item["type"] != "file" or not path.lower().endswith(".wav"):
            continue
        species = Path(path).name.split(".")[0]
        by_species[species].append((path, item.get("size", 0)))
    return by_species


def download(path: str, dst: Path) -> bool:
    if dst.exists() and dst.stat().st_size > 1000:
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(f"{BASE}/{path}", timeout=180) as r, open(dst, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        return True
    except Exception as e:
        print("   !", path, e)
        dst.unlink(missing_ok=True)
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--species", type=int, default=12)
    ap.add_argument("--per-species", type=int, default=12)
    args = ap.parse_args()

    by_species = list_files()
    ranked = sorted(by_species.items(), key=lambda kv: -len(kv[1]))[: args.species]
    print(f"таксонов в наборе: {len(by_species)}; берём {len(ranked)}")

    rows = []
    for species, files in ranked:
        # берём самые короткие записи: быстрее качать, больше разных особей
        picked = sorted(files, key=lambda p: p[1])[: args.per_species]
        ok = 0
        for i, (path, _size) in enumerate(picked):
            dst = OUT / species / f"{species}_{i:03d}.wav"
            if download(path, dst):
                rows.append({"path": str(dst.relative_to(OUT.parent)),
                             "label": species, "source": path})
                ok += 1
        print(f"  {species:16s} {ok}/{len(picked)}")

    with open(LABELS, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "label", "source"])
        w.writeheader()
        w.writerows(rows)

    print(f"\nвсего клипов: {len(rows)} -> {OUT}")
    print("разметка:", LABELS)


if __name__ == "__main__":
    main()
