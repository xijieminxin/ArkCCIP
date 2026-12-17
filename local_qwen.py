"""Private ComfyUI backend for Noct Q Anime V1 reference editing."""
from pathlib import Path
import hashlib
import http.client
import json
import os
import socket
import subprocess
import tempfile
import time

from pipeline import digest, dump, read, safe_path, write
from vision import SIZE, standard_png

FILES = {
    "dit": "diffusion_models/NoctQA_V1_int8_convrot.safetensors",
    "text": "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
    "vae": "vae/qwen_image_2.1_vae_bf16.safetensors",
}
NEGATIVE = ("low quality, low resolution, blurry, jpeg artifacts, washed-out colors, "
            "sloppy lines, messy line art, extra fingers, missing fingers, badly drawn hands, "
            "deformed anatomy, 3d render, photograph, photorealistic")


def core(root, home):
    config = read(root/"model/local.json", {})
    return Path(config.get("comfy_core") or home).resolve()


def locate(root):
    config = read(root/"model/local.json", {})
    home = Path(config.get("comfyui") or root/"ComfyUI").resolve()
    models = Path(config.get("comfy_models") or home/"models").resolve()
    python = home/(".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python")
    files = {k: models/rel for k, rel in FILES.items()}
    missing = [str(p) for p in [core(root, home)/"main.py", python, *files.values()] if not p.is_file()]
    return python, files, missing


def overview(root):
    python, files, missing = locate(root)
    return dict(files={"ComfyUI": str(core(root, python.parents[2])), **{k:p.name for k,p in files.items()}},
                missing=missing, ready=not missing, external=True)


def graph(task, files, steps, images):
    def node(kind, **inputs):
        return {"class_type":kind, "inputs":inputs}
    if not 1 <= len(images) <= 3:
        raise ValueError("需要 1–3 张参考图")
    nodes = {
        "1":node("UNETLoader", unet_name=files["dit"].name, weight_dtype="default"),
        "2":node("CLIPLoader", clip_name=files["text"].name, type="qwen_image", device="default"),
        "3":node("VAELoader", vae_name=files["vae"].name),
        "4":node("TextEncodeQwenImage21", clip=["2",0], vae=["3",0], resolution=SIZE,
                 prompt=task["prompt"], negative_prompt=NEGATIVE),
        "5":node("KSampler", model=["1",0], positive=["4",0], negative=["4",1],
                 latent_image=["4",2], seed=task["seed"], steps=steps, cfg=3.0,
                 sampler_name="euler", scheduler="simple", denoise=1.0),
        "6":node("VAEDecode", samples=["5",0], vae=["3",0]),
        "7":node("SaveImage", images=["6",0], filename_prefix="ArkCCIP"),
    }
    for i, name in enumerate(images,1):
        key = str(10+i)
        nodes[key] = node("LoadImage", image=name)
        nodes["4"]["inputs"][f"images.image_{i}"] = [key,0]
    return nodes


class LocalQwen:
    def __init__(self, project, monitor, steps=25, device="auto"):
        self.project, self.monitor = project, monitor
        self.python, self.files, missing = locate(project.root)
        if missing:
            raise ValueError("缺少 ComfyUI 组件 · "+"、".join(missing))
        self.home = core(project.root, self.python.parents[2])
        self.steps = max(1,min(80,int(steps)))
        self.device = device
        stamps = [(str(p),p.stat().st_size,p.stat().st_mtime_ns) for p in self.files.values()]
        self.signature = hashlib.sha256(dump(["comfy-noct-v1",NEGATIVE,self.steps,stamps]).encode()).hexdigest()
        self.process = self.temp = None

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        if self.process and self.process.poll() is None:
            # Windows venv launchers may delegate main.py to another interpreter.
            if os.name == "nt":
                subprocess.run(["taskkill.exe","/PID",str(self.process.pid),"/T","/F"],
                               stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                               creationflags=subprocess.CREATE_NO_WINDOW)
            if self.process.poll() is None:
                self.process.terminate()
            try:
                self.process.wait(12)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            if os.name == "nt":
                # The GPU worker can briefly retain the log handle after termination.
                log = self.project.state/"engine.log"
                for _ in range(60):
                    try:
                        log.rename(log)
                        break
                    except PermissionError:
                        time.sleep(.1)
        if self.temp:
            self.temp.cleanup()

    def request(self, path, data=None, timeout=15):
        conn = http.client.HTTPConnection("127.0.0.1",self.port,timeout=timeout)
        try:
            body = dump(data).encode() if data is not None else None
            conn.request("POST" if body else "GET",path,body,{"Content-Type":"application/json"})
            res = conn.getresponse()
            raw = res.read()
            if res.status != 200:
                raise RuntimeError(f"ComfyUI {res.status} · "+raw.decode("utf8","replace")[:800])
            return json.loads(raw)
        finally:
            conn.close()

    def alive(self):
        self.monitor.check()
        if self.process.poll() is not None:
            raise RuntimeError("ComfyUI 已退出，请查看 state/engine.log")

    def start(self):
        if self.process:
            self.alive()
            return
        self.monitor.check()
        self.monitor.log("启动 ComfyUI · Noct Q Anime V1")
        self.temp = tempfile.TemporaryDirectory(dir=self.project.state, ignore_cleanup_errors=True)
        self.work = Path(self.temp.name).resolve()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",0))
            self.port = sock.getsockname()[1]
        args = [str(self.python),"-B","-X","utf8",str(self.home/"main.py"),"--listen","127.0.0.1",
                "--port",str(self.port),"--disable-auto-launch","--disable-all-custom-nodes",
                "--models-directory",str(self.files["dit"].parents[1]),"--disable-metadata",
                "--database-url","sqlite:///:memory:"]
        for name in ("user","input","output","temp"):
            (self.work/name).mkdir()
            args.extend(["--"+name+"-directory",str(self.work/name)])
        args.extend({"low":["--lowvram"],"cpu":["--cpu"]}.get(self.device,[]))
        with (self.project.state/"engine.log").open("wb") as log:
            self.process = subprocess.Popen(args,cwd=self.home,stdout=log,stderr=log,
                stdin=subprocess.DEVNULL,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        deadline = time.monotonic()+240
        while time.monotonic()<deadline:
            self.alive()
            try:
                info = self.request("/object_info/TextEncodeQwenImage21",timeout=3)
            except (OSError,http.client.HTTPException):
                time.sleep(.5)
                continue
            if "TextEncodeQwenImage21" not in info:
                raise RuntimeError("请更新 ComfyUI，缺少 TextEncodeQwenImage21")
            return
        raise RuntimeError("ComfyUI 启动超时，请查看 state/engine.log")

    def infer(self, task):
        self.start()
        images = []
        for rel,sha in zip(task["refs"],task["sha256"],strict=True):
            p = safe_path(self.project.references,rel)
            norm,actual,_ = self.project.normalize_ref(rel,p)
            if sha != actual:
                raise ValueError("参考图已更改，请重新开始")
            name = digest(norm)+".png"
            target = self.work/"input"/name
            if not target.exists():
                write(target,norm.read_bytes())
            images.append(name)
        nodes = graph(task,self.files,self.steps,images)
        self.monitor.check()
        pid = self.request("/prompt",{"prompt":nodes},60)["prompt_id"]
        self.monitor.log("ComfyUI 任务 "+pid)
        deadline = time.monotonic()+7200
        while time.monotonic()<deadline:
            self.alive()
            result = self.request("/history/"+pid).get(pid)
            if not result:
                time.sleep(.8)
                continue
            if result["status"]["status_str"] != "success":
                raise RuntimeError("ComfyUI 生图失败，查看引擎日志 · "+pid)
            entry = result["outputs"]["7"]["images"][0]
            out = safe_path(self.work/"output",entry["filename"])
            blob = standard_png(out)
            out.unlink()
            return blob
        raise RuntimeError("ComfyUI 单张生成超时")

    def render(self, task):
        dest=safe_path(self.project.root/"incoming",task["output"])
        record=self.project.state/"generated"/(task["id"]+".json")
        prior=read(record,{})
        if dest.exists():
            if prior.get("sha256")==digest(dest) and prior.get("signature")==self.signature:
                return dest
            raise ValueError("目标有不同内容，为避免覆盖请调整批次编号")
        blob=self.infer(task)
        path=dest.parent
        path.mkdir(parents=True,exist_ok=True)
        write(dest,blob)
        write(record,dump(dict(task=task,backend="ComfyUI",negative_prompt=NEGATIVE,cfg=3,model=self.files["dit"].name,steps=self.steps,
                             signature=self.signature,sha256=digest(dest))))
        return dest
