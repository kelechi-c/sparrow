"""Check the streaming engine against the stock diffusers QwenImage21Pipeline on a tiny random
model (real tokenizer/processor/scheduler/VAE config, 2 DiT blocks, 3 text-encoder layers).

Compares prompt embeddings and final latents for: all blocks streamed, some resident, all
resident, text encoder streamed vs resident, KV cache on/off, CFG on. Run on a CUDA machine:
    python test_equivalence.py /data/projects/sparrow/Qwen-Image-2.1
"""
import shutil
import sys
import tempfile
from pathlib import Path

import torch
from diffusers import AutoencoderKLQwenImage21, FlowMatchEulerDiscreteScheduler, QwenImage21Pipeline, \
    QwenImage21Transformer2DModel
from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration

import engine as qe

real = Path(sys.argv[1])
tmp = Path(tempfile.mkdtemp(prefix="qi21-tiny-"))
torch.manual_seed(0)

for sub in ("processor", "scheduler"):
    shutil.copytree(real / sub, tmp / sub)
shutil.copy(real / "model_index.json", tmp)

H = 256  # text hidden size = DiT context dim
cfg = AutoConfig.from_pretrained(real / "text_encoder")
tc = cfg.text_config
tc.hidden_size, tc.intermediate_size, tc.num_hidden_layers = H, 512, 3
tc.num_attention_heads, tc.num_key_value_heads, tc.head_dim = 4, 2, 64
tc.rope_scaling = dict(tc.rope_scaling or {}, mrope_section=[12, 10, 10])
if hasattr(tc, "rope_parameters") and tc.rope_parameters:
    tc.rope_parameters = dict(tc.rope_parameters, mrope_section=[12, 10, 10])
vc = cfg.vision_config
vc.depth, vc.hidden_size, vc.intermediate_size, vc.num_heads, vc.out_hidden_size = 2, 64, 128, 2, H
vc.deepstack_visual_indexes = [0]
te = Qwen3VLForConditionalGeneration(cfg)
for p in te.parameters():  # random init gives tiny weights; widen them so errors would show
    p.data.normal_(0, 0.05) if p.ndim > 1 else p.data.normal_(1, 0.05)
te = te.to(torch.bfloat16)
te.save_pretrained(tmp / "text_encoder", safe_serialization=True)

dit = QwenImage21Transformer2DModel(num_layers=2, num_attention_heads=4, attention_head_dim=64, context_in_dim=H,
                                    axes_dims_rope=(16, 24, 24))
for p in dit.parameters():
    p.data.normal_(0, 0.05)
dit = dit.to(torch.bfloat16)
dit.save_pretrained(tmp / "transformer")
shutil.copytree(real / "vae", tmp / "vae")  # real VAE: only its config is used (output_type="latent")

# Monkeypatch: the planner constants assume the real model sizes; fine for a tiny one.
dev = "cuda"
pipe = QwenImage21Pipeline(
    scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(tmp / "scheduler"),
    vae=AutoencoderKLQwenImage21.from_pretrained(tmp / "vae", torch_dtype=torch.bfloat16),
    text_encoder=Qwen3VLForConditionalGeneration.from_pretrained(tmp / "text_encoder", torch_dtype=torch.bfloat16),
    processor=AutoProcessor.from_pretrained(tmp / "processor"),
    transformer=QwenImage21Transformer2DModel.from_pretrained(tmp / "transformer", torch_dtype=torch.bfloat16),
).to(dev)

PROMPT = 'A neon shop sign that reads "QWEN 2.1", rainy night'
NEG = "blurry"
W = Hh = 256
STEPS = 3


def stock(use_kv, cfg_scale, images=()):
    with torch.no_grad():
        emb, _, _ = pipe.encode_prompt(PROMPT, image=list(images) or None, device=dev)
        out = pipe(prompt=PROMPT, image=list(images) or None, negative_prompt=NEG if cfg_scale > 1 else None,
                   true_cfg_scale=cfg_scale, output_resolution=W,
                   width=W, height=Hh, num_inference_steps=STEPS, generator=torch.Generator("cpu").manual_seed(7),
                   output_type="latent", use_kv_cache=use_kv).images
    return emb[0], out


def ours(resident, te_mode, use_kv, cfg_scale, images=(), lora=None, ram_cache="off"):
    eng = qe.Engine(tmp, qe.Options(resident_blocks=resident, text_encoder=te_mode, ram_cache=ram_cache))
    if lora:
        eng.load_lora(lora)
    eng.h16, eng.w16 = Hh // 16, W // 16
    with torch.inference_mode():
        def enc():
            c = [eng.encode(PROMPT, images)] + ([eng.encode(NEG, images)] if cfg_scale > 1 else [])
            return c
        conds = enc()
        refs = eng.encode_images(images) if images else None
        shapes = [(im.height // 16, im.width // 16) for im in images]
        plan = eng.make_plan(eng.h16 * eng.w16 + conds[0][0].shape[0], conds[0][0].shape[0])
        eng.apply_plan(plan)
        if te_mode == "gpu":  # re-encode with the text encoder resident
            eng.embeds.clear()
            conds = enc()
        lat = qe.randn_tensor((1, 1, 64, eng.h16, eng.w16), generator=torch.Generator("cpu").manual_seed(7),
                              device=torch.device(dev), dtype=torch.bfloat16)
        lat = lat.view(1, 64, eng.h16 * eng.w16).transpose(1, 2)
        lat, _ = eng.denoise(conds, lat, STEPS, cfg_scale, use_kv, lambda *a: None, lambda: False, refs, shapes)
    eng.close()
    return conds[0][0], lat


import numpy as np
from PIL import Image
rng = np.random.default_rng(0)
REF = Image.fromarray((rng.random((W, W, 3)) * 255).astype(np.uint8)).filter(__import__("PIL.ImageFilter").ImageFilter.GaussianBlur(3))

# A random LoRA on every v5 target (7 linears per block + txt_in), applied to the stock model the way
# Chameleon's LoraLinear does: base(x) + B(A(x)) * scale.
TARGETS = ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "img_mlp.proj", "img_mlp.gate_layer", "img_mlp.out")
names = [f"transformer_blocks.{i}.{t}" for i in range(2) for t in TARGETS] + ["txt_in.in_layer", "txt_in.out_layer"]
lora = {}
for n in names:
    lin = pipe.transformer.get_submodule(n)
    lora[f"transformer.{n}.lora_A.weight"] = (torch.randn(8, lin.in_features) * 0.05).to(torch.bfloat16)
    lora[f"transformer.{n}.lora_B.weight"] = (torch.randn(lin.out_features, 8) * 0.05).to(torch.bfloat16)
from safetensors.torch import save_file
save_file(lora, str(tmp / "lora.safetensors"))


class LoraLinear(torch.nn.Module):
    def __init__(self, base, a, b):
        super().__init__()
        self.base, self.A, self.B = base, a.to(dev), b.to(dev)

    def forward(self, x):
        return self.base(x) + torch.nn.functional.linear(torch.nn.functional.linear(x, self.A.to(x.dtype)),
                                                         self.B.to(x.dtype)) * 1.0


def set_lora(on):
    for n in names:
        parent, _, leaf = n.rpartition(".")
        par = pipe.transformer.get_submodule(parent)
        cur = par[int(leaf)] if leaf.isdigit() else getattr(par, leaf)
        new = LoraLinear(cur, lora[f"transformer.{n}.lora_A.weight"], lora[f"transformer.{n}.lora_B.weight"]) if on \
            else cur.base
        if leaf.isdigit():
            par[int(leaf)] = new
        else:
            setattr(par, leaf, new)


fails = 0
cases = [(True, 1.0, (), False), (False, 1.0, (), False), (True, 4.0, (), False),
         (True, 1.0, (REF,), False), (False, 1.0, (REF,), False), (True, 1.0, (REF,), True), (True, 4.0, (REF,), True)]
for use_kv, cfg_scale, images, with_lora in cases:
    if with_lora:
        set_lora(True)
    ref_emb, ref_lat = stock(use_kv, cfg_scale, images)
    if with_lora:
        set_lora(False)
    for resident, te_mode, ram_cache in ((0, "stream", "off"), (1, "stream", "off"), (1, "stream", "on"), (2, "gpu", "off")):
        emb, lat = ours(resident, te_mode, use_kv, cfg_scale, images, tmp / "lora.safetensors" if with_lora else None, ram_cache)
        de = (emb.float() - ref_emb.float()).abs().max().item()
        dl = (lat.float() - ref_lat.float()).abs().max().item()
        ok = de == 0 and dl == 0
        fails += not ok
        print(f"kv={use_kv!s:5} cfg={cfg_scale:3} img={len(images)} lora={with_lora!s:5} resident={resident} "
              f"te={te_mode:6} ram={ram_cache:3} emb maxdiff={de:.3g} latents maxdiff={dl:.3g} {'EXACT' if ok else 'DIFF'}", flush=True)
shutil.rmtree(tmp)
print("ALL EXACT" if not fails else f"{fails} configs differ")
