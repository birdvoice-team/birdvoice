"""Экспортирует обученную PyTorch-модель BirdCNN в ONNX для сайта.

Запуск из корня репозитория:
    python scripts/export_onnx.py

Требуется пакет onnx (для проверки модели):
    pip install onnx
Результат: web/models/bird_cnn.onnx
"""
from __future__ import annotations

import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
for p in (BASE / "app", BASE / "vendor"):
    if p.exists():
        sys.path.insert(0, str(p))

import torch  # noqa: E402

from infer import BirdCNN  # noqa: E402


def main() -> None:
    ckpt_path = BASE / "model" / "bird_cnn.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    classes = ckpt["classes"]
    n_mels = int(ckpt.get("n_mels", 64))
    n_frames = int(ckpt.get("n_frames", 312))

    model = BirdCNN(len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    out = BASE / "web" / "models" / "bird_cnn.onnx"
    out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 1, n_mels, n_frames)
    torch.onnx.export(
        model,
        dummy,
        str(out),
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )
    print("Сохранено:", out, f"({out.stat().st_size / 1024:.0f} КБ)")

    try:
        import onnx  # type: ignore

        m = onnx.load(str(out))
        onnx.checker.check_model(m)
        print("ONNX checker: ok, opset", m.opset_import[0].version)
    except ImportError:
        print("Пакет onnx не установлен — проверка пропущена.")
    except Exception as exc:  # noqa: BLE001
        print("Проверка ONNX не прошла:", exc)


if __name__ == "__main__":
    main()
