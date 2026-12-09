"""Sparrow: Qwen-Image-2.1 in BF16 on GPUs much smaller than the model (6 GB and up).

The model code is diffusers' and transformers' own: the stock QwenImage21Transformer2DModel.forward
and Qwen3VLModel.forward run unchanged. Their block lists are swapped for `Streamed` stand-ins
that bind each block's weights just before it runs, so the only thing that differs from the stock
pipeline is where the weights come from:

  - resident: kept on the GPU for good (as many DiT blocks as the VRAM budget allows),
  - streamed: read from disk (O_DIRECT, no page cache) or from a pinned RAM cache, copied to a GPU
    slot on a side stream while the previous block computes.

The sampling loop mirrors QwenImage21Pipeline.__call__ (text-to-image), including its prompt
template, system-token drop, un-normalized last hidden state, dynamic-shift schedule and prefix KV
cache. Everything is BF16 (the F32 VAE checkpoint is cast to BF16 on load).
"""
import os

# Lets empty_cache() hand back pages of a segment that a few small long-lived tensors (RoPE tables,
# cuBLAS workspaces) still sit in; without it ~0.9 GB stays reserved between jobs. Must be set
# before CUDA initialises.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import ctypes
import gc
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKLQwenImage21, FlowMatchEulerDiscreteScheduler, QwenImage21Transformer2DModel
from diffusers.image_processor import VaeImageProcessor
from diffusers.models.transformers.transformer_qwenimage21 import (
    QwenImage21KVCache, QwenImage21KVLayerCache, QwenImage21Rope, QwenImage21TemporalTimesteps,
    _qwenimage21_prefix_segments)
from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_shift, retrieve_timesteps
from diffusers.utils.torch_utils import randn_tensor
from transformers import AutoConfig, AutoProcessor
import torch.nn.functional as F
from accelerate import init_empty_weights
from PIL import Image
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

from stream_core import DEV, DT, Cancelled, Shards, Streamed, Streamer

GIB = 1 << 30
SYS_PROMPT = "Comprehend and analyze the provided prompt."
SLOT = "<image{}><|vision_start|><|image_pad|><|vision_end|>"


def template(prompt, n_images):
    """The raw chat string the checkpoint was trained on, one vision slot per condition image (as the
    pipeline builds it: slots joined by spaces, right before the prompt)."""
    vision = " ".join(SLOT.format(i + 1) for i in range(n_images))
    # Qwen has no BOS token, so an empty prompt would leave nothing to read.
    return (f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n<|im_start|>user\n{vision}{prompt or ' '}<|im_end|>\n"
            "<|im_start|>assistant\n")


class DiskEmbedding(torch.nn.Module):
    """The 1.2 GB token-embedding table, left on disk: a lookup reads only the rows it needs."""

    def __init__(self, shards, name):
        super().__init__()
        self.shards, self.name = shards, name
        self.dim = shards.where[name][3][1]

    def forward(self, ids):
        rows = self.shards.read_rows(self.name, ids.reshape(-1).tolist(), device=ids.device)
        return rows.view(*ids.shape, self.dim)
VAE_SCALE = 16

# Working-memory model for the planner (bytes). Measured on Victoria (RTX 3050 6 GB); see
# README.md "Planner constants". ACT_PER_TOKEN covers the DiT prefill step, the largest one.
ACT_PER_TOKEN = 200_000
KV_PER_PREFIX_TOKEN = 32 * 2 * 4096 * 2  # 32 layers x (K+V) x 4096 x bf16 = 0.5 MiB
TE_ACT_PER_TOKEN = 400_000
RESERVE = 512 << 20                      # allocator fragmentation, cuBLAS workspaces, slack
VAE_PER_PX = 7_000                       # untiled VAE decode working memory per output pixel (bf16)
VAE_TILES = (512, 384, 256)              # tile sizes to try, largest first (stride = 3/4 tile)


def log(*a):
    print(*a, flush=True)


def _trim_host_ram():
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def mem_available():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def flatten_rgb(im):
    """RGB copy for the vision encoder; transparency is composited over white, as the pipeline does."""
    if im.mode == "RGBA":
        white = Image.new("RGB", im.size, (255, 255, 255))
        white.paste(im, mask=im.getchannel("A"))
        return white
    return im.convert("RGB")


def snap32(im):
    """Resize to multiples of 32 px (the VAE is 16x, and the vision encoder merges 2x2 patches of 16)."""
    w, h = max(32, round(im.width / 32) * 32), max(32, round(im.height / 32) * 32)
    return im if (w, h) == im.size else im.resize((w, h), Image.Resampling.LANCZOS)


def image_key(im):
    import hashlib
    return (im.size, hashlib.sha1(im.tobytes()).hexdigest())


@dataclass
class Options:
    """User-facing knobs. None / "auto" means: let the planner decide."""
    vram: float | None = None          # GiB the engine may use; None = all free VRAM
    resident_blocks: int | None = None  # DiT blocks kept on the GPU (0-32)
    text_encoder: str = "auto"          # "gpu" (kept resident) | "stream" | "auto"
    slots: int = 2                      # GPU slots for streamed blocks (>= 2)
    ram_cache: str = "auto"             # "on" | "off" | "auto": keep streamed weights in pinned RAM
    vae_tiling: str = "auto"            # "on" | "off" | "auto" (try untiled, fall back to tiled on OOM)
    reserve_gib: float = RESERVE / GIB
    compile: bool = False               # opt-in torch.compile on DiT blocks (faster at 1024+, not bit-exact)


@dataclass
class Plan:
    budget: int
    resident_blocks: int
    text_encoder: str
    slots: int
    ram_cache: bool
    vae_tiling: str
    est_peak: int
    ram_cache_blocks: int = 0

    def describe(self):
        d = asdict(self)
        d["budget_gib"] = round(self.budget / GIB, 2)
        d["est_peak_gib"] = round(self.est_peak / GIB, 2)
        del d["budget"], d["est_peak"]
        return d


class Engine:
    def __init__(self, root, options=None):
        self.root = Path(root)
        self.opt = options or Options()
        self.processor = AutoProcessor.from_pretrained(self.root / "processor")
        sys_msg = [{"role": "system", "content": [{"type": "text", "text": SYS_PROMPT}]}]
        self.drop_idx = len(self.processor.apply_chat_template(sys_msg, tokenize=True, return_dict=False)[0])

        # ---- text encoder: the Qwen3-VL model, language layers streamed, vision tower loaded on demand ----
        vl_cfg = AutoConfig.from_pretrained(self.root / "text_encoder")
        for c in (vl_cfg, vl_cfg.text_config, vl_cfg.vision_config):
            c._attn_implementation = "sdpa"
        self.te_shards = Shards(self.root / "text_encoder")
        with init_empty_weights(include_buffers=False):  # parameters on meta, buffers (rotary tables) real
            vl = Qwen3VLModel(vl_cfg).eval()
        for m in vl.modules():
            for k, b in m._buffers.items():
                if b is not None:
                    m._buffers[k] = b.to(DEV)
        lm = vl.language_model
        lm.embed_tokens = DiskEmbedding(self.te_shards, "model.language_model.embed_tokens.weight")
        lm.norm = torch.nn.Identity()  # the pipeline reads the last layer *before* the final norm
        self.te_groups = []
        for i, layer in enumerate(lm.layers):
            self.te_groups.append(self.te_shards.group(layer, f"model.language_model.layers.{i}."))
            lm.layers[i] = Streamed(layer)
        self.visual_group = self.te_shards.group(vl.visual, "model.visual.")
        self.visual_bytes = self.visual_group.size
        self._visual_buf = None
        self.vl = vl
        self.img_token_id = vl_cfg.image_token_id
        self.te_streamer = Streamer(self.te_groups, slots=max(2, self.opt.slots))

        # ---- transformer ----
        self.dit_shards = Shards(self.root / "transformer")
        dcfg = QwenImage21Transformer2DModel.load_config(self.root / "transformer")
        with torch.device("meta"):
            dit = QwenImage21Transformer2DModel.from_config(dcfg).to(DT).eval()
        # Not in the checkpoint, so built for real (a meta buffer would break silently).
        dit.pos_embed = QwenImage21Rope(theta=10000, axes_dim=list(dit.config.axes_dims_rope))
        dit.time_text_embed.time_proj = QwenImage21TemporalTimesteps(timestep_dim=256).to(DEV)
        self.blocks = []
        for i, block in enumerate(dit.transformer_blocks):
            self.blocks.append(self.dit_shards.group(block, f"transformer_blocks.{i}."))
            dit.transformer_blocks[i] = Streamed(block)
        small = [n for n in self.dit_shards.where if not n.startswith("transformer_blocks.")]
        if sum(len(g.params) for g in self.blocks) + len(small) != len(self.dit_shards.where):
            raise ValueError("the transformer's weights don't match the model")
        for name in small:  # img_in, txt_in, time embedder, shared modulation, norm_out, proj_out: ~0.3 GB
            owner, _, leaf = name.rpartition(".")
            dit.get_submodule(owner)._parameters[leaf] = torch.nn.Parameter(
                self.dit_shards.read_tensor(name), requires_grad=False)
        self.dit = dit
        self.small_names = small
        self.small_bytes = sum(math.prod(s[3]) * 2 for n, s in self.dit_shards.where.items() if n in small)
        self.dit_streamer = Streamer(self.blocks, slots=max(2, self.opt.slots))

        self.scheduler_dir = self.root / "scheduler"
        self.image_processor = VaeImageProcessor(vae_scale_factor=VAE_SCALE, vae_latent_channels=64)
        self.vae = None
        self.embeds = {}
        self.ref_latents = {}
        self.lora_hooks, self.lora_tensors, self.lora_name, self.lora_scale = [], [], None, 1.0
        self.plan = None
        self._compiled_block = None
        self.block_bytes = self.blocks[0].size
        self.te_layer_bytes = self.te_groups[0].size

    # ------------------------------------------------------------------ planning

    def budget(self):
        """Bytes this process may hold on the GPU, counted from now."""
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
        held = torch.cuda.memory_reserved()
        if self.opt.vram is None:
            return free + held
        cap = int(self.opt.vram * GIB)
        # Enforce it, so a "--vram 8" run on a big card behaves like an 8 GB card.
        torch.cuda.set_per_process_memory_fraction(min(1.0, cap / total))
        return min(cap, free + held)

    def make_plan(self, tokens, prefix_tokens):
        o = self.opt
        budget = self.budget()
        reserve = int(o.reserve_gib * GIB)
        lora_bytes = sum(t.nbytes for t in self.lora_tensors)
        act = tokens * ACT_PER_TOKEN + prefix_tokens * KV_PER_PREFIX_TOKEN
        if o.compile and not self.lora_hooks:
            act += 650 << 20  # Inductor workspace headroom on tight VRAM
        n = len(self.blocks)
        room = budget - reserve - self.small_bytes - lora_bytes - act
        if o.resident_blocks is not None:
            resident = max(0, min(n, o.resident_blocks))
        elif room >= n * self.block_bytes:
            resident = n
        else:
            resident = max(0, min(n, (room - o.slots * self.block_bytes) // self.block_bytes))
        slots_bytes = 0 if resident == n else o.slots * self.block_bytes
        dit_peak = self.small_bytes + lora_bytes + resident * self.block_bytes + slots_bytes + act
        te_all = len(self.te_groups) * self.te_layer_bytes
        if o.text_encoder in ("gpu", "stream"):
            te = o.text_encoder
        else:
            te = "gpu" if budget - reserve - dit_peak >= te_all else "stream"
        if room < (0 if resident == n else o.slots * self.block_bytes) and o.resident_blocks is None:
            log(f"warning: the VRAM budget ({budget / GIB:.2f} GiB) looks too small for this size; trying anyway")
        non_res = n - resident
        blk_staging = self.blocks[0].staging_size
        already_ram = (sum(g.cached.nbytes for g in self.blocks if g.cached is not None) +
                       sum(g.cached.nbytes for g in self.te_groups if g.cached is not None))
        _trim_host_ram()
        avail = mem_available() + already_ram
        # Direct BF16 VAE load needs ~0.65 GiB when not yet loaded; if already on CPU, decode moves it to GPU.
        ram_reserve = int((1.0 if self.vae is not None else 1.35) * GIB)
        if o.ram_cache == "on":
            ram_blocks = non_res
        elif o.ram_cache == "off" or non_res == 0:
            ram_blocks = 0
        else:
            if avail > non_res * blk_staging + ram_reserve:
                ram_blocks = non_res
            else:
                # Leave room for 2 disk staging buffers + OS/VAE headroom; cache as many blocks as fit
                staging_bytes = 2 * blk_staging
                ram_blocks = max(0, min(non_res, (avail - staging_bytes - ram_reserve) // blk_staging))
        te_peak = te_all if te == "gpu" else 0
        return Plan(budget, int(resident), te, o.slots, ram_blocks > 0, o.vae_tiling, dit_peak + te_peak, int(ram_blocks))

    def apply_plan(self, plan):
        """Configure resident and RAM-cached block sets. Pinning and RAM caching happen inline on
        the first denoising pass so there is no extra pre-pass disk stall."""
        s = self.dit_streamer
        n = len(self.blocks)
        res_idx = {i * n // plan.resident_blocks for i in range(plan.resident_blocks)} if plan.resident_blocks else set()
        want_res = {self.blocks[i] for i in res_idx}
        if not set(s.resident).issubset(want_res):
            s.unpin_all()
            torch.cuda.empty_cache()
        s.want_resident = want_res

        rem = [i for i in range(n) if i not in res_idx]
        ram_n = min(plan.ram_cache_blocks, len(rem))
        ram_idx = {rem[i * len(rem) // ram_n] for i in range(ram_n)} if ram_n else set()
        want_ram = {self.blocks[i] for i in ram_idx}
        for g in self.blocks:
            if g.cached is not None and g not in want_ram:
                g.cached = None
        s.want_ram_cache = want_ram

        ts = self.te_streamer
        if plan.text_encoder == "gpu":
            ts.want_resident = set(self.te_groups)
        else:
            if ts.resident:
                ts.unpin_all()
            ts.want_resident = set()
        # Cache TE layers in RAM only when all DiT blocks AND all TE layers fit comfortably
        te_bytes = len(self.te_groups) * self.te_groups[0].staging_size
        dit_ram_bytes = ram_n * self.blocks[0].staging_size
        if plan.text_encoder == "stream" and (
                self.opt.ram_cache == "on" or
                (self.opt.ram_cache == "auto" and ram_n == len(rem) and mem_available() > dit_ram_bytes + te_bytes + 4 * GIB)):
            ts.want_ram_cache = set(self.te_groups)
        else:
            ts.drop_ram_cache()
        self.plan = plan

    # ------------------------------------------------------------------ text

    def _visual(self, device):
        """Load the 1.15 GB vision tower via O_DIRECT (only needed for condition images), or drop it."""
        if device == "meta":
            if self._visual_buf is not None:
                self.visual_group.unbind()
                self._visual_buf = None
            return
        if self._visual_buf is None:
            self._visual_buf = self.visual_group.load_to_gpu(self.te_streamer.pool, self.te_streamer.copy_stream)
            self.visual_group.bind(self._visual_buf)

    @torch.inference_mode()
    def encode(self, prompt, images=(), stop=lambda: False):
        """Prompt (+ condition images) -> (states (L, 4096) bf16, image-slot mask (L,) bool), the way
        QwenImage21Pipeline._get_qwen_prompt_embeds builds them."""
        images = [flatten_rgb(im) for im in images]
        key = (prompt, tuple(image_key(im) for im in images))
        if key in self.embeds:
            emb, slots = self.embeds[key]
            return emb.to(DEV), slots.to(DEV)
        kw = {"images": images} if images else {}
        inputs = self.processor(text=[template(prompt, len(images))], padding=True, padding_side="left",
                                return_tensors="pt", **kw).to(DEV)
        args = {"input_ids": inputs.input_ids, "attention_mask": inputs.attention_mask, "use_cache": False}
        if images:
            args.update(pixel_values=inputs.pixel_values, image_grid_thw=inputs.image_grid_thw)
        if "mm_token_type_ids" in inputs:
            args["mm_token_type_ids"] = inputs.mm_token_type_ids
        feed = None
        try:
            # Load the vision tower BEFORE starting TE streaming so the two don't contend on the NVMe,
            # then let TE streaming prefetch the first language layers while the vision tower computes.
            if images:
                self._visual(DEV)
            feed = self.te_streamer.run(self.te_groups, stop)
            for layer in self.vl.language_model.layers:
                layer.feed = feed
            out = self.vl(**args).last_hidden_state
        finally:
            if feed is not None:
                feed.close()
            self.te_streamer.free_slots()
            torch.accelerator.empty_host_cache()
            if images:
                self._visual("meta")
        emb = out[0, self.drop_idx:].clone()
        slots = inputs.input_ids[0, self.drop_idx:] == self.img_token_id
        if len(self.embeds) >= 16:
            self.embeds.pop(next(iter(self.embeds)))
        self.embeds[key] = (emb.cpu(), slots.cpu())
        return emb, slots

    @torch.inference_mode()
    def encode_images(self, images):
        """Condition images -> packed, normalised VAE latents (1, sum h*w, 64), as the pipeline's prepare_latents."""
        rgbas = [im.convert("RGBA") for im in images]  # the VAE reads all four channels
        keys = [image_key(im) for im in rgbas]
        vae = None
        mean = std = None
        out = []
        for im, key in zip(rgbas, keys):
            if key in self.ref_latents:
                out.append(self.ref_latents[key].to(DEV))
                continue
            if vae is None:
                vae = self._vae()
                mean = torch.tensor(vae.config.latents_mean).view(1, 64, 1, 1, 1).to(DEV, DT)
                std = torch.tensor(vae.config.latents_std).view(1, 64, 1, 1, 1).to(DEV, DT)
            x = self.image_processor.preprocess(im, width=im.width, height=im.height).unsqueeze(2).to(DEV, DT)
            z = vae.encode(x).latent_dist.mode()
            z = (z - mean.to(z.dtype)) / std.to(z.dtype)
            packed = z.view(1, 64, -1).transpose(1, 2)
            if len(self.ref_latents) >= 16:
                self.ref_latents.pop(next(iter(self.ref_latents)))
            self.ref_latents[key] = packed.cpu()
            out.append(packed)
        return torch.cat(out, dim=1)

    def _vae(self):
        if self.vae is None:
            vae_dir = self.root / "vae"
            sf = vae_dir / "diffusion_pytorch_model.safetensors"
            if sf.exists():
                from safetensors import safe_open
                vcfg = AutoencoderKLQwenImage21.load_config(vae_dir)
                with init_empty_weights(include_buffers=False):
                    vae = AutoencoderKLQwenImage21.from_config(vcfg).eval()
                # Stream tensors directly to GPU BF16 when VRAM allows, avoiding a 644 MB CPU copy
                torch.cuda.empty_cache()
                free_vram, _ = torch.cuda.mem_get_info()
                dst = DEV if free_vram > 900 << 20 else "cpu"
                with safe_open(str(sf), framework="pt", device="cpu") as f:
                    state = {k: f.get_tensor(k).to(dst, DT) for k in f.keys()}
                vae.load_state_dict(state, assign=True)
                try:
                    fd = os.open(sf, os.O_RDONLY)
                    try:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    finally:
                        os.close(fd)
                except (OSError, AttributeError):
                    pass
                self.vae = vae
            else:
                self.vae = AutoencoderKLQwenImage21.from_pretrained(vae_dir, torch_dtype=DT).eval()
        return self.vae.to(DEV)

    # ------------------------------------------------------------------ lora

    def load_lora(self, path, scale=1.0):
        """Attach a diffusers/peft-layout LoRA (transformer.<module>.lora_A/B.weight) unfused, as forward
        hooks: y = W x + scale * B (A x), in the activation dtype (Chameleon's LoraLinear, peft's Linear).
        The base weights stay untouched, so they can keep streaming."""
        from safetensors.torch import load_file
        self.unload_lora()
        state = load_file(str(path))
        names = sorted({k.removeprefix("transformer.").rsplit(".lora_", 1)[0] for k in state})
        if 2 * len(names) != len(state):
            raise ValueError("unexpected keys in the LoRA file (only lora_A / lora_B weights are supported)")
        alphas = {}
        for n in names:
            a = state[f"transformer.{n}.lora_A.weight"].to(DEV, DT)
            b = state[f"transformer.{n}.lora_B.weight"].to(DEV, DT)
            if n.startswith("transformer_blocks."):
                _, i, rest = n.split(".", 2)
                mod = self.blocks[int(i)].module.get_submodule(rest)
            else:
                mod = self.dit.get_submodule(n)
            if not isinstance(mod, torch.nn.Linear) or a.shape[1] != mod.in_features or b.shape[0] != mod.out_features:
                raise ValueError(f"LoRA module {n} doesn't fit the model")

            def hook(m, args, out, a=a, b=b):
                return out + F.linear(F.linear(args[0], a), b) * self.lora_scale

            self.lora_hooks.append(mod.register_forward_hook(hook))
            self.lora_tensors += [a, b]
        self.lora_name, self.lora_scale = Path(path).stem, float(scale)
        log(f"lora {self.lora_name}: {len(names)} modules, rank {self.lora_tensors[0].shape[0]}, scale {scale}")

    def unload_lora(self):
        for h in self.lora_hooks:
            h.remove()
        self.lora_hooks, self.lora_tensors, self.lora_name = [], [], None

    # ------------------------------------------------------------------ sampling

    def _block_runner(self):
        """Return a single-graph torch.compile runner shared across all 32 DiT blocks on cached
        decode steps, so all blocks reuse one compilation."""
        if self._compiled_block is None:
            from torch.func import functional_call
            template_blk = self.blocks[0].module

            def block_fn(params, hidden_states, modulation, rotary_emb, target_token_mask, cached_k, cached_v):
                lc = QwenImage21KVLayerCache()
                lc.store(cached_k, cached_v)
                return functional_call(
                    template_blk, params, (),
                    {"hidden_states": hidden_states, "modulation": modulation, "rotary_emb": rotary_emb,
                     "target_token_mask": target_token_mask, "layer_cache": lc, "kv_cache_mode": "cached"})

            self._compiled_block = torch.compile(block_fn, mode="default", dynamic=True)
        fn = self._compiled_block

        def run(inner, *args, **kwargs):
            if (not args and kwargs.get("kv_cache_mode") == "cached"
                    and kwargs.get("attention_mask") is None and kwargs.get("layer_cache") is not None):
                ck, cv = kwargs["layer_cache"].get()
                return fn(dict(inner.named_parameters()), kwargs["hidden_states"], kwargs["modulation"],
                          kwargs["rotary_emb"], kwargs["target_token_mask"], ck, cv)
            return inner(*args, **kwargs)

        return run

    def _dit_cfg_step(self, x, timestep, branches, img_shapes, kv_mode, target_len):
        """Run all CFG branches through each streamed block while its weights are bound, halving
        disk reads compared to calling self.dit() once per branch. Bit-identical to sequential calls."""
        dit = self.dit
        hs = dit.img_in(x)
        ts = timestep.to(hs.dtype)
        if dit.config.causal_condition:
            ts = torch.cat([ts, ts.new_zeros(1)], dim=0)
        temb = dit.time_text_embed(ts, hs)
        modulation = dit.modulation(temb)
        target_tokens = math.prod(img_shapes[0][-1])
        states = []
        for emb, mask, cache in branches:
            ehs = dit.txt_in(emb)
            repeats = torch.where(mask, 4, 1)[0]
            image_pad_mask = torch.repeat_interleave(mask[0], repeats)
            jhs = torch.cat([ehs, ehs.new_zeros(1, target_tokens // 4, ehs.shape[2])], dim=1)
            jhs = jhs.repeat_interleave(repeats, dim=1)
            jhs[:, image_pad_mask] = hs
            rot = dit.pos_embed(img_shapes[0], image_pad_mask, device=hs.device)
            image_ids, target_mask = dit.build_token_metadata(image_pad_mask, img_shapes[0])
            mod_mask = target_mask if dit.config.causal_condition else None
            prefix_len = int((~target_mask).sum())
            if kv_mode == "cached":
                jhs = jhs[:, prefix_len:]
                rot = rot[prefix_len:]
                mod_mask = mod_mask[prefix_len:]
                write_slice = None
                segments = None
            else:
                segments = _qwenimage21_prefix_segments(image_ids, prefix_len)
                write_slice = slice(0, prefix_len) if kv_mode == "extract" else None
            states.append([jhs, rot, mod_mask, cache, write_slice, segments])
        for idx, block in enumerate(dit.transformer_blocks):
            group = next(block.feed)
            if group.module is not block.inner:
                raise RuntimeError("streaming order is out of step with the model's forward")
            for st in states:
                layer_cache = st[3].get_layer(idx) if st[3] is not None else None
                if block.runner is not None:
                    st[0] = block.runner(
                        block.inner, hidden_states=st[0], modulation=modulation, rotary_emb=st[1],
                        attention_mask=None, target_token_mask=st[2], layer_cache=layer_cache,
                        kv_cache_mode=kv_mode, cache_write_slice=st[4], segments=st[5], key_valid=None)
                else:
                    st[0] = block.inner(
                        hidden_states=st[0], modulation=modulation, rotary_emb=st[1],
                        attention_mask=None, target_token_mask=st[2], layer_cache=layer_cache,
                        kv_cache_mode=kv_mode, cache_write_slice=st[4], segments=st[5], key_valid=None)
        return [dit.proj_out(dit.norm_out(st[0], temb, st[2]))[:, -target_len:] for st in states]

    @torch.inference_mode()
    def denoise(self, conds, latents, steps, cfg, use_kv_cache, on_step, stop, refs=None, ref_shapes=()):
        """conds: [cond] or [cond, negative], each (states (T, 4096), image-slot mask (T,)).
        refs: packed condition-image latents (1, R, 64) in slot order, ref_shapes their (h16, w16)."""
        L = latents.shape[1]
        sigmas = np.linspace(1.0, 1 / steps, steps)
        sc = FlowMatchEulerDiscreteScheduler.from_pretrained(self.scheduler_dir)
        mu = calculate_shift(L, sc.config.get("base_image_seq_len", 256), sc.config.get("max_image_seq_len", 4096),
                             sc.config.get("base_shift", 0.5), sc.config.get("max_shift", 1.15))
        timesteps, steps = retrieve_timesteps(sc, steps, DEV, sigmas=sigmas, mu=mu)
        sc.set_begin_index(0)
        branches = []
        for emb, slots in conds:
            mask = torch.cat([slots[None], torch.ones(1, L // 4, dtype=torch.bool, device=DEV)], dim=1)
            cache = QwenImage21KVCache(len(self.blocks)) if use_kv_cache else None
            branches.append((emb[None], mask, cache))
        img_shapes = [[*[(1, h, w) for h, w in ref_shapes], (1, self.h16, self.w16)]]
        order = self.blocks * steps
        s = self.dit_streamer
        s.read_s = s.wait_s = 0.0
        s.bytes_read = 0
        feed = s.run(order, stop)
        runner = self._block_runner() if (self.opt.compile and not self.lora_hooks) else None
        for b in self.dit.transformer_blocks:
            b.feed = feed
            b.runner = runner
        started = time.perf_counter()
        try:
            for i, t in enumerate(timesteps):
                kv_mode = ("extract" if i == 0 else "cached") if use_kv_cache else None
                timestep = t.expand(1).to(latents.dtype)
                x = latents if refs is None else torch.cat([refs, latents], dim=1)
                if len(branches) == 1:
                    emb, mask, cache = branches[0]
                    out = self.dit(hidden_states=x, timestep=timestep / 1000, encoder_hidden_states=emb,
                                   encoder_hidden_states_mask=None, img_shapes=img_shapes, img_mask=mask,
                                   kv_cache=cache, kv_cache_mode=kv_mode, return_dict=False)[0]
                    pred = out[:, -L:]
                else:
                    preds = self._dit_cfg_step(x, timestep / 1000, branches, img_shapes, kv_mode, L)
                    pred = preds[1] + cfg * (preds[0] - preds[1])
                latents = sc.step(pred, t, latents, return_dict=False)[0]
                on_step(i + 1, steps)
        finally:
            for b in self.dit.transformer_blocks:
                b.runner = None
            feed.close()
            s.free_slots()
            torch.accelerator.empty_host_cache()
        n = len(timesteps)
        return latents, {"step_s": round((time.perf_counter() - started) / n, 2),
                         "disk_read_s_per_step": round(s.read_s / n, 2),
                         "wait_s_per_step": round(s.wait_s / n, 2),
                         "gb_read_per_step": round(s.bytes_read / n / 1e9, 2)}

    # ------------------------------------------------------------------ image

    @torch.inference_mode()
    def decode(self, latents):
        vae = self._vae()
        z = latents.transpose(1, 2).reshape(1, 64, 1, self.h16, self.w16).to(DT)
        mean = torch.tensor(vae.config.latents_mean).view(1, vae.config.z_dim, 1, 1, 1).to(DEV, DT)
        std = torch.tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1).to(DEV, DT)
        z = z * std + mean
        # Untiled needs ~VAE_PER_PX per output pixel (measured: 1.7 GB at 512 px, 3.8 GB at 768 px), so
        # pick the best decode that fits instead of provoking OOMs: untiled; untiled after releasing the
        # resident weights (the next request re-pins them, ~1 s); then the largest tile that fits.
        tiling = self.plan.vae_tiling if self.plan else self.opt.vae_tiling
        px = self.h16 * self.w16 * VAE_SCALE * VAE_SCALE
        untiled = [(None, False), (None, True)]
        tiles = [(t, r) for t in VAE_TILES for r in (False, True)]
        cands = {"off": untiled, "on": tiles, "auto": untiled + tiles}[tiling]
        image = choice = None
        for tile, release in cands:
            need = int(((tile * tile) if tile else px) * VAE_PER_PX)
            if release:
                if not (self.dit_streamer.resident or self.te_streamer.resident):
                    continue
                self.dit_streamer.unpin_all()
                self.te_streamer.unpin_all()
                self.plan = None
            torch.cuda.empty_cache()
            if need > self.budget() - torch.cuda.memory_allocated() and (tile, release) != cands[-1]:
                continue
            try:
                if tile:
                    vae.enable_tiling(tile_sample_min_height=tile, tile_sample_min_width=tile,
                                      tile_sample_stride_height=tile * 3 // 4, tile_sample_stride_width=tile * 3 // 4)
                else:
                    vae.disable_tiling()
                image = vae.decode(z, return_dict=False)[0][:, :, 0]
                choice = f"tiled {tile}px" if tile else "untiled"
                break
            except torch.cuda.OutOfMemoryError:
                image = None
                torch.cuda.empty_cache()
        if self.budget() - torch.cuda.memory_allocated() < 4 * GIB:
            vae.to("cpu")  # keep the VAE on the GPU only when there is plenty of room
        torch.cuda.empty_cache()
        if image is None:
            raise RuntimeError("Not enough VRAM to decode the image")
        if not image.isfinite().all():
            raise RuntimeError("The decoded image has NaN or infinite values")
        return self.image_processor.postprocess(image, output_type="pil")[0], choice

    # ------------------------------------------------------------------ entry point

    @torch.inference_mode()
    def generate(self, prompt, negative="", width=1024, height=1024, steps=40, cfg=1.0, seed=0, images=(),
                 use_kv_cache=True, noise="cuda", on_progress=lambda *a: None, stop=lambda: False):
        """Returns (PIL image, stats). on_progress(stage, done, total).

        images: condition images (PIL), in slot order ("image 1", "image 2", ...); each is resized to a
        multiple of 32 px if needed and conditions both the text encoder and the DiT (VAE latents).
        noise: "cuda" (what the diffusers README and Chameleon use) or "cpu" (identical on any machine)."""
        width, height = width // 32 * 32, height // 32 * 32
        if width < 256 or height < 256:
            raise ValueError("width and height must be at least 256")
        images = [snap32(im) for im in images]
        self.h16, self.w16 = height // VAE_SCALE, width // VAE_SCALE
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        try:
            self._small_to(DEV)
            on_progress("text", None, None)
            use_cfg = cfg > 1 and negative is not None
            conds = [self.encode(prompt, images, stop)] + ([self.encode(negative, images, stop)] if use_cfg else [])
            refs, ref_shapes = None, [(im.height // VAE_SCALE, im.width // VAE_SCALE) for im in images]
            if images:
                refs = self.encode_images(images)
                if self.vae is not None:
                    self.vae.to("cpu")
                torch.cuda.empty_cache()
            prefix = max(c[0].shape[0] for c in conds) + sum(h * w for h, w in ref_shapes) * 3 // 4
            plan = self.make_plan(self.h16 * self.w16 + prefix, prefix * len(conds))
            self.apply_plan(plan)
            t1 = time.perf_counter()
            gen = torch.Generator(DEV if noise == "cuda" else "cpu").manual_seed(seed)
            latents = randn_tensor((1, 1, 64, self.h16, self.w16), generator=gen, device=torch.device(DEV), dtype=DT)
            latents = latents.view(1, 64, self.h16 * self.w16).transpose(1, 2)
            on_progress("sampling", 0, steps)
            latents, stats = self.denoise(conds, latents, steps, cfg, use_kv_cache,
                                          lambda i, n: on_progress("sampling", i, n), stop, refs, ref_shapes)
            if not latents.isfinite().all():
                raise RuntimeError("The model produced NaN or infinite values")
            t2 = time.perf_counter()
            stats["peak_denoise_mib"] = torch.cuda.max_memory_reserved() >> 20
            on_progress("decode", None, None)
            image, stats["vae"] = self.decode(latents)
            t3 = time.perf_counter()
            stats.update(plan=plan.describe(), text_s=round(t1 - t0, 1), denoise_s=round(t2 - t1, 1),
                         vae_s=round(t3 - t2, 1), total_s=round(t3 - t0, 1),
                         peak_mib=torch.cuda.max_memory_reserved() >> 20,
                         peak_alloc_mib=torch.cuda.max_memory_allocated() >> 20, prefix_tokens=prefix,
                         lora=self.lora_name and f"{self.lora_name}@{self.lora_scale}",
                         images=[list(im.size) for im in images])
            return image, stats
        finally:
            torch.cuda.empty_cache()

    def _small_to(self, device):
        for name in self.small_names:
            owner, _, leaf = name.rpartition(".")
            m = self.dit.get_submodule(owner)
            if m._parameters[leaf].device.type != torch.device(device).type:
                m._parameters[leaf] = torch.nn.Parameter(m._parameters[leaf].to(device), requires_grad=False)

    def release(self):
        """Give back GPU memory and pinned RAM between jobs (the next job re-pins, a few seconds)."""
        torch.cuda.synchronize()
        self._small_to("cpu")
        for s in (self.dit_streamer, self.te_streamer):
            s.unpin_all()
            s.free_slots()
            s.drop_ram_cache()
        if self.vae is not None:
            self.vae.to("cpu")
        self.plan = None
        torch._C._cuda_clearCublasWorkspaces()
        torch.cuda.empty_cache()

    def close(self):
        self.dit_streamer.close()
        self.te_streamer.close()


def add_options(p):
    p.add_argument("--vram", default="auto",
                   help="GiB of VRAM to use: 'auto' (all free VRAM) or a number, e.g. 6, 8, 12, 16, 24")
    p.add_argument("--resident-blocks", type=int, default=None, help="DiT blocks kept on the GPU (0-32); default: planner")
    p.add_argument("--text-encoder", choices=("auto", "gpu", "stream"), default="auto")
    p.add_argument("--slots", type=int, default=2, help="GPU buffers for streamed blocks (>= 2)")
    p.add_argument("--ram-cache", choices=("auto", "on", "off"), default="auto",
                   help="keep streamed weights in pinned host RAM instead of re-reading the disk")
    p.add_argument("--vae-tiling", choices=("auto", "on", "off"), default="auto")
    p.add_argument("--reserve", type=float, default=RESERVE / GIB, help="GiB of VRAM headroom the planner leaves free")
    p.add_argument("--compile", action="store_true",
                   help="torch.compile DiT blocks (faster at compute-bound sizes like 1024+, not bit-exact)")


def options_from(a):
    return Options(vram=None if a.vram == "auto" else float(a.vram), resident_blocks=a.resident_blocks,
                   text_encoder=a.text_encoder, slots=max(2, a.slots), ram_cache=a.ram_cache,
                   vae_tiling=a.vae_tiling, reserve_gib=a.reserve, compile=a.compile)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Make one Qwen-Image-2.1 image. Hold /tmp/victoria-gpu.lock while this runs.")
    p.add_argument("prompt")
    p.add_argument("out")
    p.add_argument("--model", default=os.environ.get("SPARROW_MODEL", "/data/projects/sparrow/Qwen-Image-2.1"))
    p.add_argument("--negative", default="")
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--height", type=int, default=1024)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--cfg", type=float, default=1.0, help="true CFG scale; 1 = off (the model's default)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-kv-cache", action="store_true")
    p.add_argument("--image", action="append", default=[], help="condition image (repeat for image 1, 2, ...)")
    p.add_argument("--image-size", type=int, default=0,
                   help="center-fit condition images to this square size first (Chameleon style refs: 512)")
    p.add_argument("--lora", help="LoRA .safetensors (diffusers/peft key layout)")
    p.add_argument("--lora-scale", type=float, default=1.0)
    p.add_argument("--noise", choices=("cuda", "cpu"), default="cuda")
    add_options(p)
    a = p.parse_args()
    t = time.perf_counter()
    engine = Engine(a.model, options_from(a))
    if a.lora:
        engine.load_lora(a.lora, a.lora_scale)
    from PIL import ImageOps
    imgs = [Image.open(f) for f in a.image]
    if a.image_size:
        imgs = [ImageOps.fit(im.convert("RGB"), (a.image_size,) * 2, Image.Resampling.LANCZOS) for im in imgs]
    log(f"engine ready in {time.perf_counter() - t:.1f} s")
    img, info = engine.generate(a.prompt, a.negative, a.width, a.height, a.steps, a.cfg, a.seed, imgs,
                                not a.no_kv_cache, a.noise,
                                on_progress=lambda s, i, n: log(f"{time.perf_counter() - t:7.1f} s  {s} {i or ''}/{n or ''}"))
    img.save(a.out)
    log(json.dumps(info))
