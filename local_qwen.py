"""Local Qwen-Image 2.1 adapter. Python owns a private, short-lived sd.cpp server."""
from pathlib import Path
import base64
import hashlib
import http.client
import io
import json
import os
import re
import socket
import subprocess
import time

from pipeline import DEFAULT, digest, dump, read, safe_path, write
from vision import SIZE, standard_png

LABELS = {"dit":"Qwen-Image 2.1 主模型", "vae":"Qwen 2.1 VAE",
          "text":"Qwen3-VL 8B 文本编码器", "vision":"mmproj 视觉投影"}


def locate(root):
    folder = root/"model"
    places = [folder]
    local = read(folder/"local.json", {})
    if local.get("folder"):
        places.append(Path(local["folder"]))
    found = {}
    for place in places:
        if not place.is_dir():
            continue
        entries = [p for p in place.rglob("*") if p.is_file() and
                   p.suffix.lower() in (".gguf",".safetensors")]
        for p in sorted(entries,key=lambda p:(p.suffix != ".gguf",len(p.parts),p.name)):
            name = re.sub(r"[^a-z0-9]","",p.stem.lower())
            if any(t in name for t in ["lora","controlnet","patch","adapter"]):
                continue
            if "mmproj" in name:
                found.setdefault("vision",p)
            elif "qwen3vl" in name and "8b" in name:
                found.setdefault("text",p)
            elif "qwenimage21" in name:
                found.setdefault("vae" if "vae" in name else "dit",p)
    missing = [label for k,label in LABELS.items() if k not in found and
               not (k=="vision" and "text" in found and found["text"].suffix == ".safetensors")]
    exe = DEFAULT/"engine"/("sd-server.exe" if os.name=="nt" else "sd-server")
    if not exe.is_file():
        missing.append("engine/"+exe.name)
    return exe,found,missing


def overview(root):
    exe, found, missing = locate(root)
    return dict(files={LABELS[k]:v.name for k,v in found.items()},missing=missing,
                ready=not missing,external=any(not p.is_relative_to(root/"model") for p in found.values()))


def request(port, path, payload=None, timeout=20):
    conn=http.client.HTTPConnection("127.0.0.1",port,timeout=timeout)
    try:
        raw = dump(payload).encode("utf8") if payload is not None else None
        conn.request("POST" if raw is not None else "GET", path, body=raw,
                     headers={"Content-Type":"application/json"})
        res=conn.getresponse()
        body=res.read()
        if res.status >= 400:
            raise RuntimeError(f"本地推理 HTTP {res.status} · "+body.decode("utf8","replace")[:300])
        return json.loads(body)
    finally:
        conn.close()


class LocalQwen:
    def __init__(self,project,monitor,steps=20,device="auto"):
        self.project=project
        self.monitor=monitor
        self.exe,self.files,missing=locate(project.root)
        if missing:
            raise ValueError("缺少本地组件 · "+"、".join(missing))
        self.turbo="turbo" in self.files["dit"].stem.lower()
        self.steps=8 if self.turbo else max(1,min(80,int(steps)))
        self.process=None
        self.device=device
        self.signature=hashlib.sha256(dump([self.steps,[(k,v.name,v.stat().st_size)
                           for k,v in self.files.items()]]).encode()).hexdigest()[:16]
        self.log_path=project.state/"engine.log"

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.close()

    def close(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process=None

    def start(self):
        if self.process:
            return
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",0))
            self.port=sock.getsockname()[1]
        f=self.files
        args=[str(self.exe),"--listen-ip","127.0.0.1","--listen-port",str(self.port),
              "--diffusion-model",str(f["dit"]),"--vae",str(f["vae"]),"--llm",str(f["text"]),
              "--steps",str(self.steps),"--cfg-scale","1" if self.turbo else "6",
              "--sampling-method","euler","--mmap","--vae-tiling",
              "--vae-tile-size","512x512","--flash-attn","on","--threads","6",
              "--batched-cfg","off","--conditioning-cache-size","0"]
        if self.device=="cpu":
            args+=["--backend","cpu","--params-backend","disk"]
        elif self.device=="low":
            args+=["--backend","te=cpu,vae=cpu,diffusion=cuda0","--params-backend","disk",
                   "--max-vram","-0.35","--disable-prefetch","--model-args","qwen_image_2_1_prefix_cache=false"]
        if f["text"].suffix==".gguf":
            args+=["--llm_vision",str(f["vision"])]
        if self.turbo:
            args+=["--sigmas","qwen-image-2.1-turbo"]
        self.monitor.log("加载本地 Qwen-Image 2.1 · "+f["dit"].name)
        with self.log_path.open("wb") as log:
            self.process=subprocess.Popen(args, cwd=self.project.state, stdin=subprocess.DEVNULL,
                       stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        for _ in range(360):
            self.monitor.check()
            if self.process.poll() is not None:
                raise RuntimeError("本地模型加载失败，请核对权重、显存和引擎日志")
            try:
                request(self.port,"/v1/models",timeout=1)
                return
            except (OSError,http.client.HTTPException):
                time.sleep(.5)
        raise RuntimeError("等待本地模型超时，请查看引擎日志")

    def infer(self,task):
        self.start()
        images=[]
        for rel,sha in zip(task["refs"],task["sha256"],strict=True):
            p=safe_path(self.project.references,rel)
            norm,actual,_=self.project.normalize_ref(rel,p)
            if sha!=actual:
                raise ValueError("参考图已更改，请重新开始")
            images.append(base64.b64encode(norm.read_bytes()).decode("ascii"))
        if not images:
            raise ValueError("缺少参考图")
        data=dict(prompt=task["prompt"],width=SIZE,height=SIZE,seed=task["seed"],batch_count=1,
                  output_format="png",ref_images=images,embed_image_metadata=False)
        reply=request(self.port,"/sdcpp/v1/img_gen",data,timeout=90)
        ident=reply["id"]
        if not re.fullmatch(r"[\w.-]+",ident):
            raise ValueError("本地引擎返回无效任务号")
        route="/sdcpp/v1/jobs/"+ident
        previous=None
        start=time.monotonic()
        while True:
            if self.monitor.cancel.is_set():
                try:
                    request(self.port,route+"/cancel",{},timeout=2)
                except Exception:
                    pass
                self.monitor.check()
            if time.monotonic()-start>3600:
                raise RuntimeError("单张生成超时，已停止")
            reply=request(self.port,route)
            if reply["status"]=="completed":
                b64=reply["result"]["images"][0]["b64_json"]
                return standard_png(io.BytesIO(base64.b64decode(b64.split(",")[-1],validate=True)))
            if reply["status"] not in ("queued","generating","running","pending","processing"):
                raise RuntimeError("生图失败 · "+str(reply.get("error") or reply["status"])[:280])
            progress=reply.get("progress") or {}
            marker=(progress.get("stage"),progress.get("completed"),progress.get("total"))
            if marker != previous:
                self.monitor.events.append("本地推理 · "+str(marker[0] or "准备中")+"  "+
                         str(marker[1] or 0)+"/"+str(marker[2] or self.steps))
                previous=marker
            time.sleep(.7)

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
        write(record,dump(dict(task=task,model=self.files["dit"].name,steps=self.steps,
                             signature=self.signature,sha256=digest(dest))))
        return dest
