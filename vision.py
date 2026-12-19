"""CCIP and YOLO inference. All weight files are verified before loading."""
from pathlib import Path
import hashlib
import io
import os
import time
import urllib.request

import numpy as np
from PIL import Image, ImageOps
import onnxruntime as ort

MODEL_NAMES = {"lite": "ccip-caformer-24-randaug-pruned", "b36": "ccip-caformer_b36-24"}
BASE = {"lite": .178475, "b36": .213231}
PARTS = ["head", "upper", "full"]
WEIGHT = np.array([.60, .25, .15])
FILES = {
    "head": ("anime_head_detection", "head_detect_v2.0_n/model.onnx",
             "69b069d15c9b97e0d7e6db33ac1c3fd480b1be67b078922c29beacfac81ad9ac"),
    "person": ("anime_person_detection", "person_detect_v1.1_n/model.onnx",
               "6fcdfc6af18b3a26aca62aad0e00faffbeea23413abf868808d2d98d399999c9"),
    "lite": ("ccip_onnx", MODEL_NAMES["lite"]+"/model_feat.onnx",
             "4ea118d16496274f4f6e08d3afc768cc592389e8f7f32f8732ce2215c228ac5f"),
    "lite_metric": ("ccip_onnx", MODEL_NAMES["lite"]+"/model_metrics.onnx",
                    "7e4646fdfbe369ad485b227ec47ac4092c98b8deef3af44e19fdbd8ba7bc25c1"),
    "b36": ("ccip_onnx", MODEL_NAMES["b36"]+"/model_feat.onnx",
            "c1e7333a55c2ad9e03cd340c635e96c9c1d86f0836fa7eae65720e7c9c94ee51"),
    "b36_metric": ("ccip_onnx", MODEL_NAMES["b36"]+"/model_metrics.onnx",
                   "816f291e385e854896276ff283dc83eac4966e5f51ab10260fee50de3ca9b8e3"),
}
def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def weights(folder, model, log=print, download=False, mirror=False):
    folder.mkdir(parents=True, exist_ok=True)
    result = {}
    for key in ["head", "person", model, model+"_metric"]:
        repo, name, checksum = FILES[key]
        target = folder / name.replace("/", "-")
        if not target.is_file() or digest(target) != checksum:
            if not download:
                raise ValueError("模型缺失或校验失败，请先准备模型 · "+target.name)
            site = "hf-mirror.com" if mirror else "huggingface.co"
            url = f"https://{site}/deepghs/{repo}/resolve/main/{name}"
            log("下载 "+target.name)
            temp = target.with_suffix(f".{os.getpid()}.part")
            try:
                with urllib.request.urlopen(url, timeout=90) as r, temp.open("wb") as out:
                    last = time.monotonic()
                    while data := r.read(1024*1024):
                        out.write(data)
                        if time.monotonic()-last > 2:
                            log(f"{key} 已下载 {out.tell()//1048576} MiB")
                            last = time.monotonic()
                if digest(temp) != checksum:
                    raise ValueError("模型校验失败 · "+target.name)
                temp.replace(target)
            finally:
                temp.unlink(missing_ok=True)
        result[key] = target
    return result


SIZE = 1024


def standard_image(path):
    """Fit, never stretch. Keep the entire canvas and retain transparency."""
    with Image.open(path) as file:
        if file.width*file.height > 80_000_000:
            raise ValueError("图像超过 8000 万像素")
        file.thumbnail((SIZE,SIZE), Image.Resampling.LANCZOS, reducing_gap=2.0)
        im = ImageOps.exif_transpose(file)
        alpha = "A" in im.getbands() or "transparency" in im.info
        im = im.convert("RGBA" if alpha else "RGB")
        if max(im.size) < SIZE:
            im = ImageOps.contain(im, (SIZE,SIZE), Image.Resampling.LANCZOS)
        canvas = Image.new(im.mode, (SIZE,SIZE), (0,0,0,0) if alpha else "white")
        canvas.paste(im, ((SIZE-im.width)//2, (SIZE-im.height)//2))
        return canvas


def lift_dark_scene(image):
    """Lift underexposed renders while rolling off highlights and keeping alpha."""
    luminance = np.asarray(image.convert("L"))
    mean = luminance.mean()
    if mean >= 112:
        return image
    strength = min(1.0, (112 - mean) / 45)
    black = min(10, np.percentile(luminance, 5) * 0.55) * strength
    x = np.maximum(0, (np.arange(256) - black) / (255 - black))
    gain = 1 + strength * min(4.5, 115 / max(mean - black, 1))
    curve = np.rint(255 * gain * x / (1 + (gain - 1) * x)).astype(int).tolist()
    return image.point(curve * 3 + (list(range(256)) if image.mode == "RGBA" else []))


def standard_png(path, *, brighten=False):
    out = io.BytesIO()
    image = standard_image(path)
    if brighten:
        image = lift_dark_scene(image)
    image.save(out, format="PNG", compress_level=3)
    return out.getvalue()


def read_rgb(path):
    image = standard_image(path)
    if image.mode == "RGB":
        return image
    if image.getbbox() is None:
        raise ValueError("图片完全透明")
    rgb = Image.new("RGB", image.size, "white")
    rgb.paste(image, mask=image.getchannel("A"))
    return rgb


def session(path):
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = min(6, os.cpu_count() or 2)
    opt.inter_op_num_threads = 1
    opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), sess_options=opt, providers=["CPUExecutionProvider"])


def predict(net, arr):
    return net.run(None, {net.get_inputs()[0].name: arr})[0]


def detect(net, im, cutoff, iou):
    # Both pinned single-class models emit xywh, probability (YOLOv8).
    w, h = im.size
    ratio = 640 / max(w, h)
    rw, rh = max(1, round(w*ratio)), max(1, round(h*ratio))
    x0, y0 = (640-rw)//2, (640-rh)//2
    canvas = Image.new("RGB", (640, 640), (114, 114, 114))
    canvas.paste(im.resize((rw, rh), Image.Resampling.BILINEAR), (x0, y0))
    arr = np.asarray(canvas, np.float32).transpose(2, 0, 1)[None] / 255
    y = predict(net, arr)[0]
    if y.shape[0] == 5:
        y = y.T
    if y.shape[-1] != 5:
        raise ValueError("不支持的检测模型输出")
    y = y[y[:, 4] >= cutoff]
    y = y[np.argsort(-y[:, 4])[:500]]
    xy = y[:, :2] - [x0, y0]
    b = np.column_stack((xy-y[:, 2:4]/2, xy+y[:, 2:4]/2))/ratio
    b = b.clip(0, [w, h, w, h])
    b = b[((b[:, 2:]-b[:, :2]) >= 5).all(axis=1)]
    kept = []
    while len(b) and len(kept) < 8:
        a = b[0]
        kept.append(tuple(map(float, a)))
        b = b[1:]
        common = np.prod(np.maximum(0, np.minimum(a[2:], b[:, 2:])-np.maximum(a[:2], b[:, :2])), 1)
        union = np.prod(a[2:]-a[:2]) + np.prod(b[:, 2:]-b[:, :2], 1) - common
        b = b[common/union < iou]
    return kept


def regions(im, heads, people):
    flags = []
    if len(heads) != 1:
        flags.append("未检出头部" if not heads else "检出多个头部")
    if len(people) > 1:
        flags.append("检出多个人物")
    if not people:
        flags.append("未检出完整人物区域")
    w, h = im.size
    def crop(box):
        return im.crop((max(0, int(box[0])), max(0, int(box[1])),
                        min(w, round(box[2])), min(h, round(box[3]))))
    l, t, r, b = people[0] if people else (0, 0, w, h)
    if heads:
        x, y, u, v = heads[0]
        if min(u-x, v-y) < 20:
            flags.append("头部过小")
        if not (l <= (x+u)/2 <= r and t <= (y+v)/2 <= b):
            flags.append("头部与人物框不匹配")
        d = max(u-x, v-y)
        head = (x-.25*d, y-.55*d, u+.25*d, v+.13*d)
        l, t, r, b = min(l, head[0]), min(t, head[1]), max(r, head[2]), max(b, head[3])
        upper = (l, t, r, min(b, max(v+1.25*d, t+.56*(b-t))))
    else:
        upper = (l, t, r, t+.56*(b-t))
        head = upper
    return [crop(head), crop(upper), crop((l, t, r, b))], flags


def tensor(images):
    arr = np.stack([np.asarray(im.resize((384, 384), Image.Resampling.BILINEAR),
                                dtype=np.float32) for im in images])/255
    arr = (arr - [.48145466, .4578275, .40821073]) / [.26862954, .26130258, .27577711]
    return np.ascontiguousarray(arr.transpose(0, 3, 1, 2), dtype=np.float32)


class Engine:
    def __init__(self, paths, model):
        self.head = session(paths["head"])
        self.person = session(paths["person"])
        self.feat = session(paths[model])
        self.metric = session(paths[model+"_metric"])

    def extract(self, path):
        im = read_rgb(path)
        crops, flags = regions(im, detect(self.head, im, .4, .65), detect(self.person, im, .3, .5))
        feats = predict(self.feat, tensor(crops))
        if feats.shape != (3, 768) or not np.isfinite(feats).all():
            raise RuntimeError("CCIP 特征异常")
        return feats, flags

    def pairwise(self, gallery):
        """Compute all reference pairs once, in bounded blocks."""
        n = len(gallery)
        result = np.empty((n,n,3), np.float32)
        for a in range(0,n,512):
            x = gallery[a:a+512]
            for b in range(a,n,512):
                y = gallery[b:b+512]
                for j in range(3):
                    arr = x[:,j] if a == b else np.concatenate([x[:,j], y[:,j]])
                    d = predict(self.metric, np.ascontiguousarray(arr))[:len(x),-len(y):]
                    result[a:a+len(x),b:b+len(y),j] = d
                    if b != a:
                        result[b:b+len(y),a:a+len(x),j] = d.T
        if not np.isfinite(result).all():
            raise RuntimeError("CCIP 距离异常")
        return result

    def differences(self, query, gallery):
        # model_metrics calculates a square pairwise matrix. Bound its size.
        out = []
        for start in range(0, len(gallery), 96):
            block = gallery[start:start+96]
            cols = []
            for j in range(3):
                arr = np.concatenate([query[None, j], block[:, j]])
                cols.append(predict(self.metric, arr)[0, 1:])
            out.append(np.stack(cols, axis=1))
        result = np.vstack(out)
        if not np.isfinite(result).all():
            raise RuntimeError("CCIP 距离异常")
        return result
