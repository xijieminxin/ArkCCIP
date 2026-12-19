"""Create optional mixed NVFP4 Krea weights using the ComfyUI interpreter."""
import json
import os
import subprocess
import sys
from pathlib import Path
import shutil
import tempfile


def convert(source, mode):
    import torch
    import comfy_kitchen as ck
    from safetensors import safe_open
    from safetensors.torch import save_file
    if mode not in ("mlp", "blocks"):
        raise ValueError(mode)
    dest = source.with_name(f"{source.stem}_nvfp4_{mode}.safetensors")
    if dest.exists():
        raise FileExistsError(dest)
    if shutil.disk_usage(source.parent).free < source.stat().st_size:
        raise OSError("Insufficient free disk space")
    with safe_open(str(source), framework="pt") as f:
        data = {k:f.get_tensor(k) for k in f.keys()}
        groups = [k[:-6] for k in data if k.startswith("blocks.") and k.endswith(".weight")
                  and (".mlp." in k or (mode == "blocks" and ".attn." in k))
                  and data[k].dtype == torch.float8_e4m3fn]
        if not groups:
            raise ValueError("No scaled FP8 matrices")
        for i, prefix in enumerate(groups):
            w = data[prefix+"weight"]
            scale = data[prefix+"weight_scale"]
            if scale.numel()!=1 or w.ndim!=2 or any(d%128 for d in w.shape):
                raise ValueError(prefix)
            x = w.cuda().to(torch.bfloat16) * scale.cuda().float()
            s = (x.abs().amax().float()/2688).clamp_min(1e-12)
            if not torch.isfinite(s):
                raise ValueError(prefix)
            packed, blocks = ck.quantize_nvfp4(x, s)
            data[prefix+"weight"] = packed.cpu()
            data[prefix+"weight_scale"] = blocks.cpu()
            data[prefix+"weight_scale_2"] = s.cpu()
            data[prefix+"comfy_quant"] = torch.tensor(list(b'{"format":"nvfp4"}'),dtype=torch.uint8)
            if i%32==0:
                print(mode,i,len(groups),flush=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            path = Path(tmp)/"weights.part"
            save_file(data,str(path),metadata={"source":source.name,"profile":mode})
            with path.open("rb") as stream:
                size = int.from_bytes(stream.read(8),"little")
                header = json.loads(stream.read(size))
                header.pop("__metadata__",None)
                end = max(t["data_offsets"][1] for t in header.values())
                if header.keys()!=data.keys() or path.stat().st_size!=8+size+end:
                    raise ValueError("Incomplete output")
            os.rename(path,dest)
    print(dest,dest.stat().st_size,flush=True)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    cfg = json.loads((root/"model/local.json").read_text("utf8"))
    source = Path(cfg["comfy_models"])/"diffusion_models/krea2_turbo_anime_fp8_e4m3.safetensors"
    if len(sys.argv)>1:
        convert(source,sys.argv[1])
        sys.exit(0)
    # Release CUDA allocations and file mappings between profiles on Windows.
    for mode in ("mlp","blocks"):
        if not source.with_name(f"{source.stem}_nvfp4_{mode}.safetensors").exists():
            subprocess.run([sys.executable,"-B",__file__,mode],check=True)
