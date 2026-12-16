"""Точка входа информационно-аналитической системы «РадиоАналитика» (Вариант 23)."""

import argparse
import os
import sys
import threading
import webbrowser

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from facade import WirelessIASFacade
from web.server import run_server


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ИАС «РадиоАналитика» — Вариант 23 (Производитель оборудования для беспроводной связи)"
    )
    parser.add_argument("--host", default="127.0.0.1", help="Хост веб-сервера")
    parser.add_argument("--port", type=int, default=8080, help="Порт веб-сервера")
    parser.add_argument("--no-browser", action="store_true", help="Не открывать браузер автоматически")
    args = parser.parse_args()

    datasets_dir = os.path.join(BASE_DIR, "datasets")
    facade = WirelessIASFacade(datasets_dir)
    server = run_server(facade, host=args.host, port=args.port)
    url = f"http://{args.host}:{args.port}/"
    print(f"ИАС «РадиоАналитика» запущена: {url}")
    print("Для остановки нажмите Ctrl+C.")

    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nОстановка сервера...")
        server.shutdown()


if __name__ == "__main__":
    main()
