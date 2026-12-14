"""Проект 9: Telegram-бот «кто это поёт?».

Принимает голосовое сообщение или аудиофайл, возвращает топ-3 вида.

Запуск:
    set BOT_TOKEN=123456:ABC...
    python bot.py

Требования: обученная модель (train_cnn.py). Для голосовых Telegram (ogg/opus)
нужен ffmpeg в PATH — он конвертирует в wav 32 кГц.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

from predict import predict_file

TOKEN = os.environ.get("BOT_TOKEN", "")
API = f"https://api.telegram.org/bot{TOKEN}"
HAS_FFMPEG = shutil.which("ffmpeg") is not None


def api(method: str, **params):
    data = urllib.parse.urlencode(params).encode()
    req = urllib.request.Request(f"{API}/{method}", data=data)
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def download(file_id: str, dst: Path) -> Path:
    info = api("getFile", file_id=file_id)["result"]
    url = f"https://api.telegram.org/file/bot{TOKEN}/{info['file_path']}"
    with urllib.request.urlopen(url, timeout=120) as r, open(dst, "wb") as f:
        shutil.copyfileobj(r, f)
    return dst


def to_wav(src: Path) -> Path:
    if not HAS_FFMPEG:
        raise RuntimeError("Нет ffmpeg: отправьте wav-файл вместо голосового")
    dst = src.with_suffix(".wav")
    subprocess.run(["ffmpeg", "-y", "-i", str(src), "-ar", "32000", "-ac", "1", str(dst)],
                   check=True, capture_output=True)
    return dst


def format_answer(preds: list[tuple[str, float]]) -> str:
    lines = ["🐦 Больше всего похоже на:"]
    for i, (name, p) in enumerate(preds, 1):
        lines.append(f"{i}. {name} — {p*100:.1f}%")
    if preds[0][1] < 0.5:
        lines.append("\nУверенность низкая: возможно, птица редкая для обучения "
                     "или на записи шум.")
    return "\n".join(lines)


def main() -> None:
    if not TOKEN:
        raise SystemExit("Задайте переменную окружения BOT_TOKEN")
    print("бот запущен; ffmpeg:", "есть" if HAS_FFMPEG else "нет")
    offset = None
    with tempfile.TemporaryDirectory() as tmp:
        while True:
            try:
                r = api("getUpdates", timeout=30, offset=offset or 0)
                for upd in r.get("result", []):
                    offset = upd["update_id"] + 1
                    msg = upd.get("message") or {}
                    voice = msg.get("voice") or msg.get("audio") or msg.get("document")
                    chat_id = msg.get("chat", {}).get("id")
                    if not (voice and chat_id):
                        continue
                    suffix = Path(voice.get("file_name", "a.oga")).suffix or ".oga"
                    src = download(voice["file_id"],
                                   Path(tmp) / f"{voice['file_id']}{suffix}")
                    wav = to_wav(src) if suffix.lower() != ".wav" else src
                    preds = predict_file(wav, top=3, tta=8)
                    api("sendMessage", chat_id=chat_id, text=format_answer(preds))
            except KeyboardInterrupt:
                break
            except Exception as e:
                print("ошибка:", e)
                time.sleep(3)


if __name__ == "__main__":
    main()
