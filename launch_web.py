import http.client
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

base = Path(__file__).resolve().parent
os.chdir(base)
state = Path(os.getenv("ARK_HOME") or base) / "state"
log = state / "startup.log"

def ready():
    try:
        mark = json.loads((state / "web.json").read_text(encoding="utf-8"))
        port = int(mark["port"])
        for path in ("/status", "/"):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
            try:
                conn.request("GET", path)
                response = conn.getresponse()
                data = response.read()
                if response.status != 200 or not data:
                    return
                if path == "/status" and json.loads(data)["instance"] != mark["instance"]:
                    return
            finally:
                conn.close()
        return f"http://127.0.0.1:{port}/"
    except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException):
        return

def launch():
    state.mkdir(parents=True, exist_ok=True)
    url = ready()
    if not url:
        with log.open("ab") as out:
            child = subprocess.Popen(
                [sys.executable, "-s", "-B", "-X", "utf8", "-c", "import app; app.serve(launch=False)"],
                stdin=subprocess.DEVNULL, stdout=out, stderr=out,
                creationflags=subprocess.CREATE_NO_WINDOW)
        deadline = time.monotonic() + 60
        while not (url := ready()):
            if child.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"ArkCCIP 启动失败或超时，请查看 {log}")
            time.sleep(.25)
    print(url, flush=True)
    shortcut = base / "监控网页.url"
    try:
        shortcut.write_text(f"[InternetShortcut]\nURL={url}\n", encoding="ascii")
    except OSError:
        traceback.print_exc()
    try:
        os.startfile(url)
    except OSError as exc:
        raise RuntimeError(f"请在浏览器打开 {url}") from exc

if __name__ == "__main__":
    try:
        launch()
    except Exception:
        traceback.print_exc()
        if state.is_dir():
            with log.open("a", encoding="utf-8") as out:
                traceback.print_exc(file=out)
        sys.exit(1)
