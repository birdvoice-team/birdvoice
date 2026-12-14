"""Локальное веб-приложение: слушаем запись и смотрим, что «думает» нейросеть.

Запуск:  ПТИЦЫ\\1_СМОТРЕТЬ.bat
Адрес:   http://127.0.0.1:8765
"""
from __future__ import annotations

import json
import os
import socket
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

BASE = Path(__file__).resolve().parents[1]      # папка ПТИЦЫ
APP = BASE / "app"
AUDIO = BASE / "audio"

sys.path.insert(0, str(APP))
from infer import BirdModel, clip_by_id, load_clips, spectrogram_png  # noqa: E402


def free_port(start: int = 8765) -> int:
    for port in range(start, start + 20):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise SystemExit("Не удалось найти свободный порт")


MODEL: BirdModel | None = None
TIMELINE_CACHE: dict[str, dict] = {}
PNG_CACHE: dict[str, bytes] = {}


def model() -> BirdModel:
    global MODEL
    if MODEL is None:
        MODEL = BirdModel()
    return MODEL


class Handler(BaseHTTPRequestHandler):
    server_version = "BirdsDemo/1.0"

    # ------------------------------------------------------------ утилиты
    def _send(self, code: int, body: bytes, ctype: str,
              extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):    # тише в консоли
        pass

    # ------------------------------------------------------------ маршруты
    def do_GET(self):
        path = unquote(urlparse(self.path).path)

        if path in ("/", "/index.html"):
            html = (APP / "index.html").read_bytes()
            return self._send(200, html, "text/html; charset=utf-8")

        if path == "/api/clips":
            clips = load_clips()
            body = json.dumps({"clips": clips,
                               "val_acc": model().val_acc}, ensure_ascii=False)
            return self._send(200, body.encode(), "application/json; charset=utf-8")

        if path.startswith("/api/timeline/"):
            clip_id = path.rsplit("/", 1)[-1]
            clip = clip_by_id(clip_id)
            if not clip:
                return self._send(404, b'{"error":"no clip"}', "application/json")
            if clip_id not in TIMELINE_CACHE:
                TIMELINE_CACHE[clip_id] = model().timeline(BASE / clip["file"])
            body = json.dumps(TIMELINE_CACHE[clip_id], ensure_ascii=False)
            return self._send(200, body.encode(), "application/json; charset=utf-8")

        if path.startswith("/api/spectrogram/"):
            clip_id = path.rsplit("/", 1)[-1].removesuffix(".png")
            clip = clip_by_id(clip_id)
            if not clip:
                return self._send(404, b"no clip", "text/plain")
            if clip_id not in PNG_CACHE:
                PNG_CACHE[clip_id] = spectrogram_png(BASE / clip["file"])
            return self._send(200, PNG_CACHE[clip_id], "image/png")

        if path.startswith("/audio/"):
            name = Path(path).name
            f = AUDIO / name
            if not f.exists():
                return self._send(404, b"no file", "text/plain")
            return self._send_wav(f)

        if path == "/favicon.ico":
            return self._send(204, b"", "image/x-icon")

        return self._send(404, b"not found", "text/plain")

    def _send_wav(self, f: Path):
        """Отдаём wav с поддержкой Range: тогда работает перемотка в плеере."""
        data = f.read_bytes()
        size = len(data)
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            try:
                a, b = rng[6:].split("-")
                start = int(a) if a else 0
                end = int(b) if b else size - 1
                end = min(end, size - 1)
                chunk = data[start:end + 1]
                self.send_response(206)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.send_header("Content-Length", str(len(chunk)))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                self.wfile.write(chunk)
                return
            except Exception:
                pass
        self.send_response(200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(size))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        self.wfile.write(data)


def main() -> None:
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)

    print("=" * 66)
    print("  ПТИЦЫ: слушаем запись и смотрим реакцию нейросети")
    print("=" * 66)
    print(f"  Адрес: {url}")
    print("  Браузер откроется сам. Чтобы остановить — закройте это окно.")
    print("=" * 66, flush=True)

    threading.Timer(1.2, lambda: None if os.environ.get("BIRDS_NO_BROWSER")
                    else webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nОстановлено.")


if __name__ == "__main__":
    main()
