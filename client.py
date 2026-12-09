"""Minimal Sparrow client: python client.py "prompt" out.png [--width 1024 --height 1024 --steps 40 --seed 1 --cfg 1]
    [--ref style.png --ref-size 512] [--init source.png] [--lora NAME --lora-scale 1.0]
Server URL from SPARROW_URL (default http://100.110.136.1:7860), key from SPARROW_KEY or --key-file."""
import argparse, base64, json, os, sys, time, urllib.request

p = argparse.ArgumentParser()
p.add_argument("prompt"); p.add_argument("out")
p.add_argument("--url", default=os.environ.get("SPARROW_URL", "http://100.110.136.1:7860"))
p.add_argument("--key-file"); p.add_argument("--negative", default="")
for n, d in (("width", 1024), ("height", 1024), ("steps", 40), ("seed", -1)):
    p.add_argument("--" + n, type=int, default=d)
p.add_argument("--cfg", type=float, default=1.0)
p.add_argument("--ref", action="append", default=[], help="style/condition reference image (repeatable)")
p.add_argument("--ref-size", type=int, default=512)
p.add_argument("--init", help="image to edit/restyle (goes first, as image 1)")
p.add_argument("--lora"); p.add_argument("--lora-scale", type=float, default=1.0)
a = p.parse_args()
b64 = lambda f: base64.b64encode(open(f, "rb").read()).decode()
key = os.environ.get("SPARROW_KEY") or open(a.key_file).read().split()[0]
H = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

def call(path, body=None):
    req = urllib.request.Request(a.url + path, data=None if body is None else json.dumps(body).encode(), headers=H)
    return json.load(urllib.request.urlopen(req, timeout=60))

job = call("/sdcpp/v1/img_gen", {"prompt": a.prompt, "negative_prompt": a.negative, "width": a.width,
                                 "height": a.height, "seed": a.seed,
                                 "sample_params": {"sample_steps": a.steps, "guidance": {"txt_cfg": a.cfg}},
                                 "ref_images": [b64(f) for f in a.ref], "ref_size": a.ref_size,
                                 "init_image": b64(a.init) if a.init else None,
                                 "lora": {"name": a.lora, "scale": a.lora_scale} if a.lora else None})
t, last = time.time(), None
while True:
    j = call(job["poll_url"])
    pr = j.get("progress") or {}
    cur = (j["status"], pr.get("stage"), pr.get("completed"))
    if cur != last and (pr.get("completed") or 0) % 10 == 0:
        print(f"{time.time() - t:6.1f}s {j['status']} {pr.get('stage')} {pr.get('completed')}/{pr.get('total')}", flush=True)
        last = cur
    if j["status"] in ("completed", "failed", "cancelled"):
        break
    time.sleep(2)
if j["status"] != "completed":
    sys.exit(json.dumps(j.get("error")))
img = j["result"]["images"][0]
open(a.out, "wb").write(base64.b64decode(img["b64_json"]))
print(json.dumps(img["generation_info"]))
