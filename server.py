"""Sparrow HTTP server (engine.py), speaking the same async API as the old Z-Image server on Victoria
(the parts of sd-server's API that zimage-ui uses), so existing clients keep working:

  GET  /sdcpp/v1/capabilities        POST /sdcpp/v1/img_gen
  GET  /sdcpp/v1/jobs/{id}           POST /sdcpp/v1/jobs/{id}/cancel
  GET  /health                       (no key needed)

Every other call needs the API key (Authorization: Bearer <key>). Jobs run one at a time.
A shared GPU lock (default /tmp/victoria-gpu.lock) is held only while a job runs, and a job is
refused with "gpu_busy" if another program is using the GPU. Between jobs the server gives back
all GPU memory and pinned RAM unless --keep-loaded is set (for a GPU nobody else uses).

VRAM tiers: the same --vram / --resident-blocks / --text-encoder / --slots / --ram-cache /
--vae-tiling options as engine.py.
"""
import argparse
import base64
import ctypes
import fcntl
import gc
import hmac
import io
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from PIL import Image, ImageOps

from engine import Engine, add_options, log, options_from
from stream_core import Cancelled

MAX_PENDING = 4
KEEP_SECONDS = 600  # how long finished jobs can be fetched
MODEL_NAME = "qwen_image_2.1"
LORAS = {}  # name -> path, filled from --loras
DEFAULTS = {"steps": 40, "cfg": 1.0, "width": 1024, "height": 1024}


def png(image):
    out = io.BytesIO()
    image.save(out, "PNG")
    return base64.b64encode(out.getvalue()).decode()


def now_ms():
    return int(time.time() * 1000)


class GpuLease:
    """The shared lock, plus a check for GPU programs that don't use it."""

    def __init__(self, path, check_others=True):
        self.path, self.check_others = path, check_others

    def __enter__(self):
        if not self.path:
            return self
        self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW, 0o660)
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if self.check_others:
                r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=5, check=True)
                if any(int(p) != os.getpid() for p in r.stdout.split()):
                    raise BlockingIOError
        except BaseException as e:
            os.close(self.fd)
            if isinstance(e, (OSError, ValueError, subprocess.SubprocessError)):
                raise BlockingIOError("The GPU is reserved or in use. Try again later.") from None
            raise
        return self

    def __exit__(self, *_):
        if self.path:
            os.close(self.fd)


class Jobs:
    def __init__(self, engine, lease, keep_loaded):
        self.lock = threading.Condition()
        self.jobs = {}
        self.engine, self.lease, self.keep_loaded = engine, lease, keep_loaded

    def add(self, params):
        with self.lock:
            cutoff = now_ms() - KEEP_SECONDS * 1000
            self.jobs = {k: j for k, j in self.jobs.items() if not j["completed"] or j["completed"] > cutoff}
            if sum(not j["completed"] for j in self.jobs.values()) >= MAX_PENDING:
                return None
            job = {"id": "job_" + uuid.uuid4().hex[:16], "status": "queued", "params": params, "cancel": False,
                   "created": now_ms(), "started": None, "completed": None, "progress": None,
                   "result": None, "error": None}
            self.jobs[job["id"]] = job
            self.lock.notify()
            return job

    def cancel(self, job):
        with self.lock:
            job["cancel"] = True
            if job["status"] == "queued":
                self.finish(job, "cancelled", error={"code": "cancelled", "message": "Cancelled"})

    def finish(self, job, status, **fields):
        with self.lock:
            job.update(fields, status=status, completed=now_ms())

    def view(self, job):
        with self.lock:
            out = {k: job[k] for k in ("id", "status", "created", "started", "completed", "progress", "result", "error")}
            out.update(kind="img_gen", cancel_requested=job["cancel"])
            return out

    def pending(self):
        with self.lock:
            return any(j["status"] == "queued" for j in self.jobs.values())

    def loop(self):
        while True:
            with self.lock:
                job = next((j for j in self.jobs.values() if j["status"] == "queued"), None)
                if job is None:
                    self.lock.wait()
                    continue
                job.update(status="generating", started=now_ms())
            try:
                with self.lease:
                    fatal = self.attempt(job)
                    if not self.keep_loaded and not self.pending():
                        self.engine.release()
                    # An error keeps tensors alive until handled, so clean up after attempt() and
                    # before another program can take the lock.
                    gc.collect()
                    torch.cuda.empty_cache()
                    if not self.keep_loaded:
                        torch.accelerator.empty_host_cache()  # the pinned buffers
                        ctypes.CDLL("libc.so.6").malloc_trim(0)
            except BlockingIOError as e:
                self.finish(job, "failed", error={"code": "gpu_busy", "message": str(e)})
                continue
            except Exception as e:
                traceback.print_exc()
                fatal = True
                if not job["completed"]:
                    self.finish(job, "failed", error={"code": "generation_failed", "message": str(e)[:500]})
            if fatal:
                # CUDA can't recover inside this process (e.g. after a suspend). Let the client read
                # the error, then exit so systemd starts a new process.
                time.sleep(5)
                os._exit(1)

    def attempt(self, job):
        """Run a job and record how it ended. Returns True if CUDA is broken."""
        try:
            self.run(job)
        except Cancelled:
            self.finish(job, "cancelled", error={"code": "cancelled", "message": "Cancelled"})
        except Exception as e:
            traceback.print_exc()
            message = str(e) if isinstance(e, ValueError) else f"{type(e).__name__}: {e}"
            self.finish(job, "failed", error={"code": "generation_failed", "message": message[:500]})
            return isinstance(e, torch.AcceleratorError)
        return False

    def run(self, job):
        def on_progress(stage, done, total):
            with self.lock:
                job["progress"] = {"stage": stage, "completed": done, "total": total,
                                   "unit": "step" if total else None}

        p = dict(job["params"])
        lora = p.pop("lora")
        e = self.engine
        if lora is None:
            e.unload_lora()
        elif e.lora_name != lora["name"]:
            e.load_lora(LORAS[lora["name"]], lora["scale"])
        else:
            e.lora_scale = lora["scale"]
        image, stats = e.generate(**p, on_progress=on_progress, stop=lambda: job["cancel"])
        p.pop("images")
        log(json.dumps({"job": job["id"], "size": [p["width"], p["height"]], "steps": p["steps"], **stats}))

        def finalize():
            try:
                self.finish(job, "completed", result={"output_format": "png", "images": [
                    {"index": 0, "b64_json": png(image), "generation_info": {"seed": p["seed"], **stats}}]})
            except Exception as exc:
                traceback.print_exc()
                self.finish(job, "failed", error={"code": "generation_failed", "message": f"{type(exc).__name__}: {exc}"[:500]})

        # Overlap CPU PNG encoding with engine release / next queued job
        threading.Thread(target=finalize, daemon=True).start()


def parse(body):
    """Check an img_gen request and return the engine arguments."""
    name = body.get("model") or MODEL_NAME
    if name != MODEL_NAME:
        raise ValueError(f"model must be {MODEL_NAME}")
    sample = body.get("sample_params") or {}
    guidance = (sample.get("guidance") or {}) if isinstance(sample, dict) else None
    if not isinstance(guidance, dict):
        raise ValueError("sample_params and guidance must be objects")

    def number(value, default, lo, hi, kind, label):
        value = default if value is None else value
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not lo <= value <= hi or kind(value) != value:
            raise ValueError(f"{label} must be from {lo} to {hi}")
        return kind(value)

    p = {"width": number(body.get("width"), DEFAULTS["width"], 256, 2752, int, "width"),
         "height": number(body.get("height"), DEFAULTS["height"], 256, 2752, int, "height"),
         "steps": number(sample.get("sample_steps"), DEFAULTS["steps"], 1, 100, int, "sample_steps"),
         "cfg": number(guidance.get("txt_cfg"), DEFAULTS["cfg"], 1, 20, float, "txt_cfg"),
         "seed": number(body.get("seed"), -1, -1, 2**63 - 1, int, "seed"),
         "prompt": body.get("prompt"), "negative": body.get("negative_prompt") or ""}
    if not isinstance(p["prompt"], str) or not p["prompt"].strip() or not isinstance(p["negative"], str):
        raise ValueError("prompt and negative_prompt must be text, and prompt can't be empty")
    if p["width"] % 32 or p["height"] % 32 or p["width"] * p["height"] > 2752 * 1536:
        raise ValueError("width and height must be multiples of 32, at most about 4.2 megapixels")
    if (sample.get("sample_method") or "euler") != "euler":
        raise ValueError("sample_method must be euler")
    if body.get("batch_count") not in (None, 1):
        raise ValueError("batch_count must be 1")
    if body.get("mask_image"):
        raise ValueError("mask_image is not supported")
    # Condition images, in slot order: init_image (the image to edit/restyle, aspect kept, ~output
    # size) first, then ref_images (style refs, center-fit to ref_size x ref_size, Chameleon uses 512).
    ref_size = number(body.get("ref_size"), 512, 0, 2048, int, "ref_size")
    images = []
    if body.get("init_image"):
        im = decode_image(body["init_image"])
        s = max(p["width"], p["height"]) / max(im.size)
        images.append(im.resize((max(32, round(im.width * s / 32) * 32), max(32, round(im.height * s / 32) * 32)),
                                Image.Resampling.LANCZOS))
    refs = body.get("ref_images") or []
    if not isinstance(refs, list) or len(refs) > 4:
        raise ValueError("ref_images must be a list of at most 4 base64 images")
    for r in refs:
        im = decode_image(r)
        images.append(ImageOps.fit(im, (ref_size,) * 2, Image.Resampling.LANCZOS) if ref_size else im)
    p["images"] = images
    lora = body.get("lora")
    if isinstance(lora, str):
        lora = {"name": lora}
    if lora is not None:
        if not isinstance(lora, dict) or not isinstance(lora.get("name"), str) or lora["name"] not in LORAS:
            raise ValueError(f"lora must be one of {', '.join(LORAS) or '(none installed)'}")
        lora = {"name": lora["name"], "scale": number(lora.get("scale"), 1.0, -4, 4, float, "lora.scale")}
    p["lora"] = lora
    if p["seed"] < 0:
        p["seed"] = random.randrange(2**31)
    return p


def decode_image(b64):
    if not isinstance(b64, str):
        raise ValueError("images must be base64 strings")
    try:
        im = Image.open(io.BytesIO(base64.b64decode(b64.split(",", 1)[-1])))
        im.load()
    except Exception:
        raise ValueError("could not decode an image") from None
    if im.width * im.height > 4096 * 4096:
        raise ValueError("image too large")
    return im.convert("RGBA" if im.mode in ("RGBA", "LA", "P") else "RGB")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 60
    jobs: Jobs
    keys: list

    def log_message(self, *args):
        pass

    def reply(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        if code >= 400:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        self.wfile.write(data)

    def allowed(self):
        scheme, _, key = self.headers.get("Authorization", "").partition(" ")
        if scheme == "Bearer" and any(hmac.compare_digest(key.strip().encode(), k.encode()) for k in self.keys):
            return True
        self.reply(401, {"error": "unauthorized"})
        return False

    def find(self, suffix=""):
        m = re.fullmatch(r"/sdcpp/v1/jobs/(\w+)" + suffix, self.path)
        return self.jobs.jobs.get(m[1]) if m else None

    def do_GET(self):
        if self.path == "/health":
            return self.reply(200, {"ok": True, "model": MODEL_NAME,
                                    "gpu_allocated_mib": torch.cuda.memory_allocated() >> 20,
                                    "gpu_reserved_mib": torch.cuda.memory_reserved() >> 20})
        if not self.allowed():
            return
        if self.path == "/sdcpp/v1/capabilities":
            e = self.jobs.engine
            return self.reply(200, {"current_mode": "img_gen", "model": {"stem": MODEL_NAME},
                                    "models": {MODEL_NAME: DEFAULTS}, "samplers": ["euler"],
                                    "loras": sorted(LORAS), "lora_loaded": e.lora_name,
                                    "options": vars(e.opt), "last_plan": e.plan.describe() if e.plan else None})
        job = self.find()
        self.reply(200, self.jobs.view(job)) if job else self.reply(404, {"error": "not found"})

    def do_POST(self):
        if not self.allowed():
            return
        job = self.find("/cancel")
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 <= length <= 1 << 20:
                return self.reply(413, {"error": "request too large"})
            raw = self.rfile.read(length)
            if job:
                self.jobs.cancel(job)
                return self.reply(200, self.jobs.view(job))
            if self.path != "/sdcpp/v1/img_gen":
                return self.reply(404, {"error": "not found"})
            body = json.loads(raw)
            if not isinstance(body, dict):
                raise ValueError("expected a JSON object")
            params = parse(body)
        except ValueError as e:
            return self.reply(400, {"error": "invalid request", "message": str(e)})
        job = self.jobs.add(params)
        if job is None:
            return self.reply(429, {"error": "job queue is full"})
        self.reply(202, {"id": job["id"], "kind": "img_gen", "status": "queued", "created": job["created"],
                         "poll_url": f"/sdcpp/v1/jobs/{job['id']}"})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=os.environ.get("SPARROW_MODEL", "/data/projects/sparrow/Qwen-Image-2.1"))
    p.add_argument("--host", default=os.environ.get("SPARROW_HOST", "0.0.0.0"))
    p.add_argument("--port", type=int, default=int(os.environ.get("SPARROW_PORT", "7860")))
    p.add_argument("--keys", default=os.environ.get("SPARROW_KEYS", "/data/projects/sparrow/api-keys.txt"),
                   help="file with one API key per line")
    p.add_argument("--gpu-lock", default=os.environ.get("SPARROW_GPU_LOCK", "/tmp/victoria-gpu.lock"),
                   help="flock file held while a job runs; '' to disable")
    p.add_argument("--no-gpu-check", action="store_true", help="don't refuse jobs when other CUDA programs run")
    p.add_argument("--keep-loaded", action="store_true",
                   help="keep resident weights and RAM cache between jobs (for a GPU nobody else uses)")
    p.add_argument("--loras", default=os.environ.get("SPARROW_LORAS", "/data/projects/sparrow/loras"),
                   help="folder of LoRA .safetensors files, selectable per request by file stem")
    add_options(p)
    a = p.parse_args()
    if Path(a.loras).is_dir():
        LORAS.update({f.stem: f for f in sorted(Path(a.loras).glob("*.safetensors"))})
    if not torch.cuda.is_available():
        sys.exit("CUDA isn't available yet")  # at boot this can start before the driver is ready
    keys = [k for k in Path(a.keys).read_text().split() if k]
    if not keys:
        sys.exit(f"{a.keys} is empty")
    engine = Engine(a.model, options_from(a))
    if not a.keep_loaded:
        engine.release()  # hold nothing on the GPU until the first job
    Handler.keys = keys
    Handler.jobs = Jobs(engine, GpuLease(a.gpu_lock, not a.no_gpu_check), a.keep_loaded)
    ThreadingHTTPServer.daemon_threads = True
    httpd = ThreadingHTTPServer((a.host, a.port), Handler)
    threading.Thread(target=Handler.jobs.loop, daemon=True).start()
    log(f"sparrow: {MODEL_NAME} ready on {a.host}:{a.port} (options: {json.dumps(vars(engine.opt))})")
    httpd.serve_forever()


if __name__ == "__main__":
    main()
