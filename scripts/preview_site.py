"""Локальный предпросмотр статического сайта (как он будет на GitHub Pages).

Запуск из корня репозитория:
    python scripts/preview_site.py
Открывает http://127.0.0.1:8000/
"""
from __future__ import annotations

import functools
import http.server
import os
import shutil
import socketserver
import webbrowser
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
SITE = BASE / "_site"


def assemble() -> None:
    if SITE.exists():
        shutil.rmtree(SITE)
    SITE.mkdir()
    for src in (BASE / "web").iterdir():
        dst = SITE / src.name
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
    shutil.copytree(BASE / "audio", SITE / "audio")
    shutil.copytree(BASE / "docs", SITE / "docs")


class Handler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass


def main() -> None:
    assemble()
    port = 8000
    handler = functools.partial(Handler, directory=str(SITE))
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.ThreadingTCPServer(("127.0.0.1", port), handler) as srv:
        url = f"http://127.0.0.1:{port}/"
        print(f"Предпросмотр: {url}  (Ctrl+C — остановить)")
        if not os.environ.get("BIRDS_NO_BROWSER"):
            try:
                webbrowser.open(url)
            except Exception:
                pass
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            print("\nОстановлено.")


if __name__ == "__main__":
    main()
