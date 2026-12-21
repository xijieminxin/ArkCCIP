"""Private ComfyUI backend for Qwen and Krea 2 reference editing."""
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
from vision import SIZE, standard_png, read_rgb

FOLDERS = {"dit":"diffusion_models", "text":"text_encoders", "vae":"vae"}
KREA = {
    "dit": "krea2_turbo_anime_fp8_e4m3.safetensors",
    "text": "qwen3vl_4b_fp8_scaled.safetensors",
    "vae": "qwen_image_vae.safetensors",
}
STYLE = "krea2_style_reference.safetensors"
NEGATIVE = ("low quality, low resolution, blurry, jpeg artifacts, washed-out colors, "
            "sloppy lines, messy line art, extra fingers, missing fingers, badly drawn hands, "
            "deformed anatomy, 3d render, photograph, photorealistic")


SMALL_QWEN = dict(dit="NoctQA_V1_int8_convrot.safetensors",
                  text="qwen3vl_8b_w4a8.safetensors", vae="qwen_image_2.1_vae_bf16.safetensors")
SMALL_KREA = dict(dit="krea2_turbo_anime_int4_w4a4.safetensors",
                  text="qwen3vl_4b_int8_convrot.safetensors", vae=KREA["vae"])
SMALL_FLAGS = ["--disable-dynamic-vram", "--lowvram", "--cpu-vae", "--cache-none",
               "--disable-pinned-memory", "--reserve-vram", "1.0"]


def small_assets(models):
    assets = []
    for stage, files in (("qwen", SMALL_QWEN), ("krea", SMALL_KREA)):
        for key, name in files.items():
            folder = FOLDERS[key]
            repo = "Qwen-Image-2.1" if stage=="qwen" else "Krea-2"
            url = f"https://huggingface.co/Comfy-Org/{repo}/resolve/main/{folder}/{name}"
            if key=="dit":
                url = ("https://huggingface.co/Noctaluna/Noct-Q-Anime-Uncensored-Qwen-Image-2.1/resolve/main/"+name
                       if stage=="qwen" else "https://civitai.com/api/download/models/3435333?format=SafeTensor&fp=int4&type=Model")
            assets.append(dict(stage=stage, folder=folder, name=name, url=url))
    assets.append(dict(stage="krea", folder="loras", name=STYLE,
                       url="https://huggingface.co/Comfy-Org/Krea-2/resolve/main/loras/"+STYLE))
    for item in assets:
        item["ready"] = (models/item["folder"]/item["name"]).is_file()
    return dict(qwen=SMALL_QWEN, krea=SMALL_KREA, assets=assets)


def comfy_paths(root):
    root = root.resolve()
    cfg = read(root/"model/local.json", {})
    def configured(key, default):
        value = cfg.get(key)
        return (root/Path(value).expanduser()).resolve() if value else default

    requested = configured("comfyui",root/"ComfyUI")
    candidates = [requested]
    if not requested.is_dir() or not cfg.get("comfyui"):
        for base in (root, root.parent):
            candidates.extend([base/"ComfyUI", base/"ComfyUI_windows_portable"/"ComfyUI"])
    home = next((d for d in candidates if (d/"main.py").is_file() or (d/".venv").is_dir()), requested)
    core = configured("comfy_core",home)
    if not (core/"main.py").is_file():
        core = next((d for d in (root/"ComfyCore",home) if (d/"main.py").is_file()),core)
    models = configured("comfy_models",home/"models")
    if not models.is_dir() and (home/"models").is_dir():
        models = home/"models"
    venv = home/(".venv/Scripts/python.exe" if os.name=="nt" else ".venv/bin/python")
    python = configured("comfy_python",venv)
    embedded = home.parent/"python_embeded/python.exe"
    if os.name=="nt" and not python.is_file() and embedded.is_file():
        python = embedded
    missing = [str(p) for p in (core/"main.py",python) if not p.is_file()]
    info = home/".venv/pyvenv.cfg"
    if os.name=="nt" and python==venv and info.is_file():
        for line in info.read_text("utf8",errors="replace").splitlines():
            key, _, value = line.partition("=")
            if key.strip()=="home" and not (Path(value.strip())/"python.exe").is_file():
                if embedded.is_file():
                    python = embedded
                else:
                    missing.append("ComfyUI 虚拟环境原 Python 已失效，请在本机重建 .venv 或配置 comfy_python · "+value.strip())
                break
    return core, python, models, missing


def discover(root, selected=None):
    config = read(root/"model/local.json", {})
    _, python, models, missing = comfy_paths(root)
    files, choices = {}, {}
    krea = (selected or {}).get("workflow") == "krea2"
    defaults = KREA if krea else config.get("preferred_files", {})
    for key, folder in FOLDERS.items():
        base = models/folder
        names = sorted((p.relative_to(base).as_posix() for p in base.rglob("*")
                        if p.suffix.lower() == ".safetensors" and p.is_file()), key=str.casefold)
        choices[key] = names
        requested = (selected or {}).get(key)
        name = requested or defaults.get(key)
        if not krea and not requested and name not in names and len(names)==1:
            name = names[0]
        if name in names:
            files[key] = base/name
        elif not names:
            missing.append(str(base)+"/*.safetensors")
        elif requested:
            missing.append("文件已变化，请刷新目录 · "+folder)
    vae_name = (selected or {}).get("vae", "")
    if vae_name:
        basename = Path(vae_name).name.lower()
        if krea and basename == "qwen_image_2.1_vae_bf16.safetensors":
            missing.append("Krea 2 需要配套 VAE，请选择 qwen_image_vae.safetensors")
    if krea:
        style = models/"loras"/STYLE
        if not style.is_file():
            missing.append(str(style))
        files["style"] = style
    return python, files, missing, choices, models


def locate(root):
    return discover(root)[:3]


def overview(root):
    python, files, missing, choices, models = discover(root)
    names = {k:p.relative_to(models/FOLDERS[k]).as_posix() for k,p in files.items()}
    return dict(small=small_assets(models), krea=KREA, style=STYLE, style_ready=(models/"loras"/STYLE).is_file(),
                files={"ComfyUI":str(comfy_paths(root)[0]), **names},
                choices=choices, missing=missing, ready=not missing and len(files)==3, external=True)


def graph(task, files, steps, images, models=None, edit_files=None):
    def model_name(key):
        return str(files[key].relative_to(models/FOLDERS[key])) if models else files[key].name
    def node(kind, **inputs):
        return {"class_type":kind, "inputs":inputs}
    if not 1 <= len(images) <= 3:
        raise ValueError("需要 1–3 张参考图")
    nodes = {
        "1":node("UNETLoader", unet_name=model_name("dit"), weight_dtype="default"),
        "2":node("CLIPLoader", clip_name=model_name("text"), type="qwen_image", device="default"),
        "3":node("VAELoader", vae_name=model_name("vae")),
        "4":node("TextEncodeQwenImage21", clip=["2",0], vae=["3",0], resolution=SIZE,
                 prompt=task["prompt"], negative_prompt=NEGATIVE),
        "5":node("KSampler", model=["1",0], positive=["4",0], negative=["4",1],
                 latent_image=["4",2], seed=task["seed"], steps=steps, cfg=3.0,
                 sampler_name="euler", scheduler="simple", denoise=1.0),
        "6":node("VAEDecode", samples=["5",0], vae=["3",0]),
        "7":node("SaveImage", images=["6",0], filename_prefix="ArkCCIP"),
    }
    if "style" in files:
        nodes["2"]["inputs"]["type"] = "krea2"
        nodes["4"] = node("TextEncodeQwenImageEditPlus", clip=["2",0], vae=["3",0],
                          prompt=task["prompt"])
        nodes["8"] = node("LoraLoaderModelOnly", model=["1",0],
                          lora_name=files["style"].name, strength_model=1.0)
        nodes["9"] = node("ModelSamplingFlux", model=["8",0], max_shift=1.15,
                          base_shift=0.5, width=SIZE, height=SIZE)
        nodes["10"] = node("FluxKontextMultiReferenceLatentMethod", conditioning=["4",0],
                           reference_latents_method="index_timestep_zero")
        nodes["14"] = node("ConditioningZeroOut", conditioning=["10",0])
        source = "11"
        if edit_files:
            # Share LoadImage nodes, but decode and re-encode across the two VAEs.
            edit = graph(task, edit_files, 25, images, models)
            ids = {str(i):str(20+i) for i in range(1,7)}
            for old, new in ids.items():
                nodes[new] = edit[old]
                for link in nodes[new]["inputs"].values():
                    if isinstance(link, list) and link[0] in ids:
                        link[0] = ids[link[0]]
            source = ids["6"]
        nodes["15"] = node("VAEEncode", pixels=[source,0], vae=["3",0])
        nodes["5"]["inputs"]["denoise"] = 0.10 if edit_files else 0.42
        nodes["5"]["inputs"].update(model=["9",0], positive=["10",0], negative=["14",0],
                                    latent_image=["15",0], cfg=1.0)
    for i, name in enumerate(images,1):
        key = str(10+i)
        nodes[key] = node("LoadImage", image=name)
        slot = f"image{i}" if "style" in files else f"images.image_{i}"
        nodes["4"]["inputs"][slot] = [key,0]
    return nodes


class LocalQwen:
    def __init__(self, project, monitor, steps=25, device="auto", selected=None):
        self.project, self.monitor = project, monitor
        if device=="8g":
            selected = dict(selected or {})
            selected.update(SMALL_KREA if selected.get("workflow")=="krea2" else SMALL_QWEN)
        self.python, self.files, missing, _, self.models = discover(project.root, selected)
        if missing:
            raise ValueError("缺少 ComfyUI 组件 · "+"、".join(missing))
        self.krea = "style" in self.files
        if not all(key in self.files for key in FOLDERS):
            raise ValueError("请在网页选择主模型、文本编码器和 VAE")
        self.home = comfy_paths(project.root)[0]
        self.steps = max(1,min(80,int(steps)))
        self.device = device
        self.edit_files = {}
        if self.krea and (selected or {}).get("edit_first", True):
            _, edit, errors, _, _ = discover(project.root, SMALL_QWEN if device=="8g" else None)
            if errors or len(edit)!=3 or edit["dit"] == self.files["dit"]:
                raise ValueError("请在 model/local.json 配置独立的 Qwen 编辑组件，或选择 Krea 2 原图重绘")
            self.edit_files = edit
        stamps = [(str(p),p.stat().st_size,p.stat().st_mtime_ns) for p in (*self.files.values(), *self.edit_files.values())]
        profile = ["krea2-edit-v4-light", NEGATIVE] if self.krea else ["comfy-noct-v1", NEGATIVE]
        if device=="8g":
            profile.append("8g-32g-v1")
        self.signature = hashlib.sha256(dump([*profile, self.steps, stamps]).encode()).hexdigest()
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
        if self.edit_files:
            self.monitor.log("Qwen 编辑 25 步 · "+self.edit_files["dit"].name+" → Krea 2 精修 0.10")
        self.monitor.log("启动 ComfyUI · "+self.files["dit"].name)
        self.temp = tempfile.TemporaryDirectory(dir=self.project.state, ignore_cleanup_errors=True)
        self.work = Path(self.temp.name).resolve()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",0))
            self.port = sock.getsockname()[1]
        args = [str(self.python),"-B","-X","utf8",str(self.home/"main.py"),"--listen","127.0.0.1",
                "--port",str(self.port),"--disable-auto-launch","--disable-all-custom-nodes",
                "--models-directory",str(self.models),"--disable-metadata",
                "--database-url","sqlite:///:memory:"]
        for name in ("user","input","output","temp"):
            (self.work/name).mkdir()
            args.extend(["--"+name+"-directory",str(self.work/name)])
        args.extend({"8g":SMALL_FLAGS,"low":["--lowvram"],"cpu":["--cpu"]}.get(self.device,[]))
        with (self.project.state/"engine.log").open("wb") as log:
            self.process = subprocess.Popen(args,cwd=self.home,stdout=log,stderr=log,
                stdin=subprocess.DEVNULL,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        encoder = "TextEncodeQwenImageEditPlus" if self.krea else "TextEncodeQwenImage21"
        deadline = time.monotonic()+240
        while time.monotonic()<deadline:
            self.alive()
            try:
                info = self.request("/object_info/"+encoder,timeout=3)
            except (OSError,http.client.HTTPException):
                time.sleep(.5)
                continue
            if encoder not in info:
                raise RuntimeError("请更新 ComfyUI，缺少 "+encoder)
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
                if self.krea:
                    read_rgb(norm).save(target)
                else:
                    write(target,norm.read_bytes())
            images.append(name)
        nodes = graph(task,self.files,self.steps,images,self.models,self.edit_files)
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
            blob = standard_png(out, brighten=self.krea)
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
        write(record,dump(dict(task=task,backend="ComfyUI",device=self.device,workflow="krea2" if self.krea else "qwen",
                             edit_model=self.edit_files["dit"].name if self.edit_files else None,
                             edit_negative=NEGATIVE if self.edit_files else None,
                             auto_brightness=self.krea,
                             denoise=(0.10 if self.edit_files else 0.42) if self.krea else 1.0,
                             negative_prompt=None if self.krea else NEGATIVE,cfg=1 if self.krea else 3,
                             style=STYLE if self.krea else None,model=self.files["dit"].name,steps=self.steps,
                             signature=self.signature,sha256=digest(dest))))
        return dest
