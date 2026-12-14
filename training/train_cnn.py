"""Проект 9 «Определение птиц по голосу»: обучение CNN на мел-спектрограммах.

Пайплайн:
    wav -> мел-спектрограмма (mel.py) -> нарезка на 5-секундные окна -> CNN -> вид

Запуск:
    python train_cnn.py --epochs 30
Результат:
    results/bird_cnn.pt, results/classes.json, results/metrics.json,
    results/confusion.txt
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from mel import load_wav, mel_spectrogram, to_db

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data" / "09_birds"
AUDIO = DATA / "audio"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

SR = 32000
SECONDS = 5.0
N_MELS = 64
HOP = 512
N_FRAMES = int(SR * SECONDS / HOP)  # ~312 кадров


# --------------------------------------------------------------------------- данные
def build_index(min_per_class: int = 8) -> tuple[list[tuple[Path, str]], list[str]]:
    items: list[tuple[Path, str]] = []
    for species_dir in sorted(p for p in AUDIO.iterdir() if p.is_dir()):
        wavs = sorted(species_dir.glob("*.wav"))
        if len(wavs) < min_per_class:
            continue
        items += [(w, species_dir.name) for w in wavs]
    counts = Counter(lbl for _, lbl in items)
    classes = sorted(counts)
    print(f"видов: {len(classes)}, записей: {len(items)}")
    for c in classes:
        print(f"  {c:16s} {counts[c]}")
    return items, classes


def spectrogram_file(path: Path) -> np.ndarray:
    """Мел-спектрограмма всей записи, 0 дБ = её максимум.

    to_db() даёт абсолютные дБ (обычно +40…+120), поэтому сдвигаем на
    собственный максимум, иначе все значения срезаются в ноль при клиппинге.
    """
    x, sr = load_wav(path, target_sr=SR)
    S = to_db(mel_spectrogram(x, sr, n_mels=N_MELS, hop=HOP))
    S = S - S.max()
    return np.clip(S, -80.0, 0.0).astype(np.float32)


class BirdDataset(Dataset):
    """Нарезает записи на 5-секундные окна: одна запись даёт десятки примеров.

    Кэшируем спектрограммы целиком в память, а датасет возвращает окна.
    Важно: train и val делятся по ЗАПИСЯМ, иначе куски одной и той же записи
    попадут в обе выборки и точность окажется завышенной.
    """

    def __init__(self, items, classes, train: bool, cache: dict | None = None):
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        self.train = train
        self.cache = cache if cache is not None else {}
        self.samples: list[tuple[int, int, int]] = []  # (индекс спектрограммы, старт, класс)
        self.specs: list[np.ndarray] = []

        for path, label in items:
            key = str(path)
            if key not in self.cache:
                self.cache[key] = spectrogram_file(path)
            S = self.cache[key]
            idx = len(self.specs)
            self.specs.append(S)

            T = S.shape[1]
            starts = [0] if T <= N_FRAMES else list(range(0, T - N_FRAMES + 1, N_FRAMES // 2))
            for st in starts:
                self.samples.append((idx, st, self.class_to_idx[label]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i):
        spec_idx, start, y = self.samples[i]
        S = self.specs[spec_idx]
        T = S.shape[1]

        if T >= N_FRAMES:
            if self.train:  # случайный сдвиг окна — бесплатная аугментация
                jit = np.random.randint(-N_FRAMES // 4, N_FRAMES // 4 + 1)
                start = int(np.clip(start + jit, 0, T - N_FRAMES))
            S = S[:, start:start + N_FRAMES].copy()
        else:
            S = np.pad(S, ((0, 0), (0, N_FRAMES - T)))

        if self.train:
            # аугментация: случайное усиление + маскирование полос (SpecAugment-lite)
            S = S + np.random.uniform(-4.0, 4.0)
            for _ in range(np.random.randint(0, 3)):
                if np.random.rand() < 0.5:
                    w = np.random.randint(1, 9)
                    f = np.random.randint(0, N_MELS - w)
                    S[f:f + w, :] = -80.0
                else:
                    w = np.random.randint(1, 26)
                    t = np.random.randint(0, N_FRAMES - w)
                    S[:, t:t + w] = -80.0

        S = np.clip(S, -80.0, 0.0)
        S = (S + 80.0) / 80.0  # в [0, 1]
        return torch.from_numpy(S).unsqueeze(0).float(), y


# --------------------------------------------------------------------------- модель
class BirdCNN(nn.Module):
    """4 свёрточных блока + global average pooling, 242 тыс. параметров."""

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
        x = self.features(x)      # (B, 128, 4, ~19)
        x = x.mean(dim=(2, 3))    # global average pooling -> не зависит от длины
        return self.head(x)


# --------------------------------------------------------------------------- обучение
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-share", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    items, classes = build_index()
    if not items:
        raise SystemExit("Нет данных: сначала запустите download_data.py")

    # делим по записям, а не по окнам
    rng = np.random.default_rng(args.seed)
    train_items, val_items = [], []
    for c in classes:
        idx = [i for i, (_, l) in enumerate(items) if l == c]
        rng.shuffle(idx)
        n_val = max(2, int(round(len(idx) * args.val_share)))
        val_items += [items[i] for i in idx[:n_val]]
        train_items += [items[i] for i in idx[n_val:]]
    print(f"записей: train={len(train_items)}  val={len(val_items)}")

    cache: dict = {}
    t0 = time.time()
    ds_tr = BirdDataset(train_items, classes, True, cache)
    ds_val = BirdDataset(val_items, classes, False, cache)
    print(f"спектрограммы посчитаны за {time.time()-t0:.1f} c; "
          f"окон: train={len(ds_tr)}  val={len(ds_val)}")

    dl_tr = DataLoader(ds_tr, batch_size=args.batch, shuffle=True, num_workers=0)
    dl_val = DataLoader(ds_val, batch_size=32, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("устройство:", device)
    model = BirdCNN(len(classes)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_acc, history = 0.0, []
    for ep in range(1, args.epochs + 1):
        model.train()
        tot, correct, loss_sum = 0, 0, 0.0
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = crit(out, y)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            tot += len(y)
        sched.step()
        tr_loss, tr_acc = loss_sum / tot, correct / tot

        model.eval()
        cm = np.zeros((len(classes), len(classes)), dtype=int)
        vcorrect = vtot = 0
        with torch.no_grad():
            for x, y in dl_val:
                pred = model(x.to(device)).argmax(1).cpu()
                vcorrect += (pred == y).sum().item()
                vtot += len(y)
                for t, p in zip(y.tolist(), pred.tolist()):
                    cm[t, p] += 1
        val_acc = vcorrect / vtot
        history.append({"epoch": ep, "train_loss": round(tr_loss, 4),
                        "train_acc": round(tr_acc, 4), "val_acc": round(val_acc, 4)})
        print(f"эпоха {ep:02d}/{args.epochs}  loss={tr_loss:.3f}  "
              f"train={tr_acc:.3f}  val={val_acc:.3f}", flush=True)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({"state_dict": model.state_dict(), "classes": classes,
                        "n_mels": N_MELS, "hop": HOP, "sr": SR, "seconds": SECONDS,
                        "n_frames": N_FRAMES, "val_acc": val_acc},
                       RESULTS / "bird_cnn.pt")

    # финальные метрики по сохранённой (лучшей) модели
    ckpt = torch.load(RESULTS / "bird_cnn.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    with torch.no_grad():
        for x, y in dl_val:
            pred = model(x.to(device)).argmax(1).cpu()
            for t, p in zip(y.tolist(), pred.tolist()):
                cm[t, p] += 1

    per_class = {}
    for i, c in enumerate(classes):
        tp = cm[i, i]
        prec = tp / max(cm[:, i].sum(), 1)
        rec = tp / max(cm[i, :].sum(), 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        per_class[c] = {"precision": round(float(prec), 3),
                        "recall": round(float(rec), 3), "f1": round(float(f1), 3),
                        "support": int(cm[i, :].sum())}

    metrics = {
        "classes": classes,
        "n_train_recordings": len(train_items),
        "n_val_recordings": len(val_items),
        "n_train_windows": len(ds_tr),
        "n_val_windows": len(ds_val),
        "best_val_acc": round(float(best_acc), 4),
        "macro_f1": round(float(np.mean([v["f1"] for v in per_class.values()])), 4),
        "per_class": per_class,
        "history": history,
        "device": str(device),
    }
    (RESULTS / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (RESULTS / "classes.json").write_text(
        json.dumps(classes, ensure_ascii=False, indent=2), encoding="utf-8")

    with open(RESULTS / "confusion.txt", "w", encoding="utf-8") as f:
        f.write("точность по классам (лучшая модель, оценка по окнам)\n")
        for c, v in per_class.items():
            f.write(f"{c:16s} P={v['precision']:.3f} R={v['recall']:.3f} "
                    f"F1={v['f1']:.3f} n={v['support']}\n")
        f.write("\nматрица ошибок (строка = истина, столбец = предсказание):\n")
        f.write(" " * 18 + " ".join(f"{c[:7]:>8s}" for c in classes) + "\n")
        for i, c in enumerate(classes):
            f.write(f"{c:16s}" + " ".join(f"{v:8d}" for v in cm[i]) + "\n")

    print(f"\nлучшая val accuracy: {best_acc:.4f}  macro-F1: {metrics['macro_f1']:.4f}")
    print("модель:", RESULTS / "bird_cnn.pt")


if __name__ == "__main__":
    main()
