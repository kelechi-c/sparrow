"""Vanilla diffusers vs Sparrow on one Modal A10G (24 GB), same container, same local copy of the weights.

Vanilla = stock QwenImage21Pipeline with enable_model_cpu_offload() (the 33 GB bf16 model does not fit
in 24 GB, so this is the standard way to run it unmodified). Sparrow = engine.Engine with default options.

    modal run bench_modal.py                 # 512² and 1024², 20 steps
    modal run bench_modal.py --sizes 512     # 512² only
"""
import json
import os
import time
from pathlib import Path

import modal

REV = "d26bb61231c349cf6b7896fa83353113880e1ba3"
SNAP = f"/vol/hf/hub/models--Qwen--Qwen-Image-2.1/snapshots/{REV}"
LOCAL = "/tmp/model"
HERE = Path(__file__).parent

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.13.0", "torchvision==0.28.0", index_url="https://download.pytorch.org/whl/cu130")
    .pip_install("transformers==5.19.0", "accelerate==1.16.0", "safetensors==0.8.0", "pillow", "numpy",
                 "diffusers @ https://github.com/huggingface/diffusers/archive/85c9fa4caee33d1c5b473395784471d2d7957c1b.zip")
    .add_local_file(HERE / "engine.py", "/root/sparrow/engine.py")
    .add_local_file(HERE / "stream_core.py", "/root/sparrow/stream_core.py")
    # the cached volume snapshot lacks the scheduler config; ship the verified copy from Victoria
    .add_local_file(HERE / "out/modal_a10g/scheduler_config.json", "/root/scheduler_config.json")
)
vol = modal.Volume.from_name("chameleon-krea2-style-lora-v1")
app = modal.App("sparrow-a10g-bench", image=image)

PROMPT = "A red fox sitting in a snowy birch forest at dawn, soft watercolor illustration"


def copy_model():
    import shutil
    from concurrent.futures import ThreadPoolExecutor
    t = time.perf_counter()
    files = [p for p in Path(SNAP).rglob("*") if p.is_file()]
    def cp(p):
        dst = Path(LOCAL) / p.relative_to(SNAP)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p.resolve(), dst)
        return dst.stat().st_size
    with ThreadPoolExecutor(8) as ex:
        n = sum(ex.map(cp, files))
    (Path(LOCAL) / "scheduler").mkdir(exist_ok=True)
    shutil.copyfile("/root/scheduler_config.json", Path(LOCAL) / "scheduler" / "scheduler_config.json")
    return round(time.perf_counter() - t, 1), round(n / 2**30, 1)


def png(img):
    import io
    b = io.BytesIO()
    img.save(b, "PNG")
    return b.getvalue()


@app.function(gpu="A10G", memory=65536, cpu=8, volumes={"/vol": vol}, timeout=3600)
def bench(sizes: list[int], steps: int):
    import gc
    import sys
    import numpy as np
    import torch
    out = {"gpu": torch.cuda.get_device_name(), "steps": steps, "prompt": PROMPT}
    out["copy_s"], out["model_gib"] = copy_model()
    imgs = {}

    # ---- vanilla diffusers ----
    from diffusers import QwenImage21Pipeline
    t = time.perf_counter()
    pipe = QwenImage21Pipeline.from_pretrained(LOCAL, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    out["vanilla_load_s"] = round(time.perf_counter() - t, 1)
    runs = []
    for size in sizes:
        for rep in ("cold", "warm"):
            marks = []
            def cb(p, i, ts, kw):
                torch.cuda.synchronize()
                marks.append(time.perf_counter())
                return kw
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            img = pipe(PROMPT, width=size, height=size, num_inference_steps=steps, true_cfg_scale=1.0,
                       generator=torch.Generator("cuda").manual_seed(0), callback_on_step_end=cb).images[0]
            t1 = time.perf_counter()
            d = np.diff(marks)
            runs.append(dict(engine="vanilla", size=size, rep=rep, total_s=round(t1 - t0, 1),
                             step_s=round(float(np.median(d)), 3), pre_s=round(marks[0] - t0 - float(np.median(d)), 1),
                             decode_s=round(t1 - marks[-1], 1), peak_gib=round(torch.cuda.max_memory_reserved() / 2**30, 1)))
            print(runs[-1], flush=True)
            imgs[f"vanilla_{size}_{rep}"] = img
    del pipe
    gc.collect()
    torch.cuda.empty_cache()

    # ---- sparrow ----
    sys.path.insert(0, "/root/sparrow")
    from engine import Engine
    t = time.perf_counter()
    eng = Engine(LOCAL)
    out["sparrow_load_s"] = round(time.perf_counter() - t, 1)
    for size in sizes:
        for rep in ("cold", "warm"):
            t0 = time.perf_counter()
            img, info = eng.generate(PROMPT, "", size, size, steps, 1.0, 0)
            t1 = time.perf_counter()
            runs.append(dict(engine="sparrow", size=size, rep=rep, total_s=round(t1 - t0, 1), info=info))
            print(runs[-1], flush=True)
            imgs[f"sparrow_{size}_{rep}"] = img
    out["runs"] = runs
    out["pixel_maxdiff"] = {
        s: int(np.abs(np.asarray(imgs[f"vanilla_{s}_warm"], np.int16) - np.asarray(imgs[f"sparrow_{s}_warm"], np.int16)).max())
        for s in sizes}
    return out, {k: png(v) for k, v in imgs.items() if k.endswith("warm")}


@app.local_entrypoint()
def main(sizes: str = "512,1024", steps: int = 20):
    res, pngs = bench.remote([int(s) for s in sizes.split(",")], steps)
    d = HERE / "out" / "modal_a10g"
    d.mkdir(parents=True, exist_ok=True)
    (d / "results.json").write_text(json.dumps(res, indent=1))
    for k, v in pngs.items():
        (d / f"{k}.png").write_bytes(v)
    print(json.dumps(res, indent=1))
