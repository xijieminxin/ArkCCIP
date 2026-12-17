"""Open the browser, using the bundled Windows runtime or a desktop Python install."""
from pathlib import Path
import ctypes
import sys
import os
import traceback
import webbrowser
import html

base = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(base))

def alert(msg):
    if sys.platform == "win32":
        ctypes.windll.user32.MessageBoxW(None, msg, "ArkCCIP", 16)
    else:
        notice = base / "startup-error.html"
        notice.write_text('<meta charset="utf-8"><pre>'+html.escape(msg)+'</pre>', encoding="utf-8")
        webbrowser.open(notice.as_uri())

try:
    if not (base/"runtime"/"pythonw.exe").exists():
        # The source distribution uses a private package directory on desktop.
        import importlib.util
        import subprocess
        packages = base/".packages"/sys.platform/(str(sys.version_info[:2]))
        sys.path.insert(0,str(packages))
        if any(importlib.util.find_spec(k) is None for k in ("onnxruntime","PIL","numpy")):
            opts = dict(creationflags=subprocess.CREATE_NO_WINDOW) if sys.platform=="win32" else {}
            packages.mkdir(parents=True,exist_ok=True)
            with (base/"setup.log").open("w",encoding="utf-8") as log:
                subprocess.run([sys.executable,"-m","pip","install","--disable-pip-version-check",
                                "--target",str(packages),"-r",str(base/"requirements.txt")],
                               stdout=log,stderr=log,check=True,**opts)
    import app
    app.serve()
except Exception:
    (base/"startup-error.log").write_text(traceback.format_exc(),encoding="utf-8")
    alert("无法启动网页。请检查程序目录是否可写、运行库或依赖是否完整。\n详细记录见 "+str(base/"startup-error.log"))
