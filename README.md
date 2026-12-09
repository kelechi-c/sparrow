# Sparrow

Sparrow runs **Qwen-Image-2.1** (7B DiT + Qwen3-VL-8B text encoder, ~33 GB of weights) entirely in **BF16** on GPUs far smaller than the model. On the reference box, Victoria, that's a 6 GB laptop RTX 3050 with 7.5 GB of system RAM. It has no quantisation and no model surgery, and its output is **bit-identical** to the stock diffusers `QwenImage21Pipeline`.

It also serves Chameleon, the Qwen-Image-2.1 style-reference LoRA [`tensorkelechi/qwen-image-2.1-styleref-lora`](https://huggingface.co/tensorkelechi/qwen-image-2.1-styleref-lora): condition images and a LoRA, through the same streaming path.

- `engine.py`: the engine and a one-shot CLI.
- `stream_core.py`: disk-to-GPU weight streaming.
- `server.py`: an async HTTP job server with the sd-server/zimage-ui API.
- `client.py`: a minimal client.
- `test_equivalence.py`: a bit-exactness test against diffusers.

## How it works

The model code is the stock one: `QwenImage21Transformer2DModel.forward` and transformers' `Qwen3VLModel.forward` run unchanged. Sparrow swaps the 32 DiT blocks and the 36 text-encoder layers for `Streamed` stand-ins. Before each call, a stand-in pulls its block's weights from a `Streamer` and binds them as parameter views into a GPU buffer, so only the *source* of the weights changes.

- **Weight sources**, per block:
  - **resident:** pinned on the GPU for good;
  - **streamed from disk:** `O_DIRECT` page-aligned `preadv` (3 readers × 1 MiB chunks) straight from the safetensors shards into a pinned staging buffer, with no page cache, so it works with 7 GB of RAM;
  - **streamed from a pinned-RAM cache:** as many streamed blocks as fit in spare host RAM, populated inline on step 1 with zero extra disk reads.
- **Overlap:** a two-stage pipeline decouples the disk reader (filling pinned staging buffers without waiting for GPU slots) from the H2D uploader (copying staging or RAM-cached weights into GPU slots on a side CUDA stream) while block *i* computes. Two GPU slots and two pinned staging buffers are reused through CUDA events; resident pinning and RAM-cache population happen inline during step 1.
- **Text encoder:**
  - its 36 language layers stream the same way;
  - the 1.2 GB token-embedding table never leaves disk (`DiskEmbedding` reads only the rows a prompt needs);
  - the 1.15 GB vision tower streams via `O_DIRECT` double-buffered 64 MiB windows only when a condition image is present, while the first language layers prefetch during vision forward.
  
  Like the pipeline, Sparrow reads the last decoder layer *before* the final norm. Prompt embeddings and condition-image VAE latents are cached on CPU (0 bytes VRAM) across `release()`.
- **Transformer:** the ~0.3 GB of non-block weights (`img_in`, `txt_in`, the shared modulation, `norm_out`, `proj_out`) are kept on the GPU during a job. Prefix KV caching (`use_kv_cache`) works unchanged, so steps 2..N recompute only the target-image tokens.
- **LoRA:** attached unfused, as forward hooks on the target `nn.Linear`s: `y = W x + s · B(A x)` in the activation dtype. That's the same expression as Chameleon's `LoraLinear` and peft's `Linear`, so the base weights can keep streaming untouched. LoRA weights stay on the GPU (≈85 MB for the v5 rank-32 adapter).
- **VAE:** cast from the F32 checkpoint to BF16. Decode strategy is chosen from a measured cost of ≈7 KB per output pixel, never by provoking OOMs:
  1. untiled;
  2. untiled after releasing the resident blocks, which the next job re-pins in about 1 s;
  3. tiled with the largest tile that fits (512, 384 or 256 px; stride 3/4).
- **Sampling:** mirrors `QwenImage21Pipeline.__call__`:
  - the raw chat template, with vision slots right before the prompt;
  - dropping the system tokens;
  - the dynamic exponential shift with terminal 0.02;
  - the `t/1000` timestep;
  - the scheduler's own Euler step.
  
  Defaults are 40 steps and CFG 1, the model's recommended no-guidance setting. CFG > 1 with a negative prompt is supported via block-interleaved execution (both branches run on each block while it is bound, halving disk reads).
- **Noise:** a CUDA generator by default (the diffusers README and Chameleon use one); `--noise cpu` gives machine-independent noise.

### VRAM tiers

One byte-budget planner, not hard-coded tiers. It runs before each job. The budget is all free VRAM, or `--vram N` GiB, which is also enforced with `set_per_process_memory_fraction` so a big card can emulate a small one. The planner subtracts, in order:
- a reserve (0.5 GiB);
- the non-block weights and any loaded LoRA weights;
- an activation estimate (`200 KB × tokens + 0.5 MiB × prefix tokens` for the KV cache, plus 0.65 GiB when `--compile` is set);
- streaming slots (default 2 × 436 MB).

It then pins as many of the 32 DiT blocks (436 MB each) as fit, spread evenly so the remaining disk reads are evenly spaced. If all 32 fit, there are no slots. If the 36 text-encoder layers (386 MB each) also fit after that, they stay resident too. A partial pinned-RAM cache is used automatically in spare `MemAvailable` (leaving staging + OS/VAE headroom), spread evenly across the remaining streamed blocks.

The `engine.py` and `server.py` options:

| option | meaning |
|---|---|
| `--vram auto\|N` | GiB budget (auto = all free VRAM) |
| `--resident-blocks N` | override: DiT blocks kept on the GPU (0–32) |
| `--text-encoder auto\|gpu\|stream` | text encoder residency |
| `--slots N` | GPU buffers for streamed blocks (default 2, ≥2) |
| `--ram-cache auto\|on\|off` | keep streamed weights in pinned RAM instead of re-reading disk |
| `--vae-tiling auto\|on\|off` | decode strategy |
| `--reserve G` | VRAM headroom (GiB) |
| `--compile` | opt-in single-graph `torch.compile` on DiT blocks (faster at 1024+, not bit-exact) |

## Measured on Victoria (RTX 3050 Laptop 6 GB, PCIe, NVMe ~5.3 GB/s with 3×1 MiB readers, 7.5 GB RAM)

Everything is BF16 with the base model and no CFG (except the CFG=4 row), measured 2026-12-09. Cold single-shot runs (`engine.py`, seed 0):

| run | plan | s/step | GB read/step | text_s | vae_s | peak alloc | total |
|---|---|---|---|---|---|---|---|
| 512², 20 steps, t2i | 9 res + 6 RAM, 2 slots | 1.76 (1.60 steady) | 7.74 | 4.0 s | 1.7 s | 5.0 GB | 40.8 s |
| 512² + 512² style ref + v5 LoRA, 20 steps | 7 res + 4 RAM, 2 slots | 2.08 (1.95 steady) | 9.40 | 6.0 s | 1.0 s | 5.1 GB | 48.6 s |
| 512², 5 steps, CFG 4 (`--cfg 4`) | 9 res + 5 RAM, 2 slots | 2.89 (2.48 steady) | 9.07 | 7.6 s | 1.7 s | 5.0 GB | 23.8 s |
| 1024², 6 steps, t2i (eager, bit-exact) | 7 res + 6 RAM, 2 slots | 5.70 (5.40 steady) | 9.23 | 4.0 s | 5.6 s | 4.6 GB | 43.8 s |
| 1024², 6 steps, t2i (`--compile`, warm) | 6 res + 5 RAM, 2 slots | 5.10 | 11.78 | — | 5.5 s | 5.1 GB | — |
| 1024², `--vram 4.5` | 4 resident | 5.43 | 12.2 | — | — | 3.8 GB | — |
| 1024², `--vram 3.5` | 1 resident | 5.44 | 13.5 | — | — | 2.6 GB | — |
| 1024², 0 resident (`--vram 3`) | 0 | 5.48 | 14.0 | — | — | 2.6 GB | — |
| 768², auto | 7 resident | 2.96 | 10.9 | — | — | 4.7 GB | — |
| 2048², auto (one-off check) | 1 resident | 28.8 | 13.5 | — | — | 4.3 GB | — |

How to read these numbers:
- **512²:** disk-bound, down from 2.75 s/step (61.7 s total) to **1.76 s/step (40.8 s total, 1.51× faster)** for plain t2i, and from 2.94 s/step (68.1 s total) to **2.08 s/step (48.6 s total, 1.40× faster)** for LoRA + style ref, with bit-identical outputs.
- **1024² and up:** the 3050's compute is the bottleneck, and streaming is hidden completely. **The whole model runs at full speed in 2.6 GB of VRAM** at 1024². Opt-in `--compile` fuses the ~18% elementwise/norm/RoPE overhead (5.54 → 5.10 s/step warm; latent max abs diff `0.67`, pixel mean diff `0.20/255`).
- **Bigger cards** pin more blocks and stop reading the disk. Tiers above 6 GB are **untested on real hardware**. They use the same planner, and the budget logic was exercised with `--vram` caps on Victoria.
- **Idle footprint between jobs:** ~113 MiB, just the CUDA context. This uses `expandable_segments`, plus clearing the cuBLAS workspaces. Without them, about 0.9 GB stayed reserved, pinned by small long-lived tensors in slot-sized segments.
- **Text encoding:** ≈4.0 s per cold prompt with the encoder streamed (≈6.0 s with a 512² reference image + VAE encode). Prompt embeddings and ref-image VAE latents are cached in CPU RAM (0 bytes VRAM) across `release()`, cutting repeated prompts to ≈0.2 s.

## Measured on a Modal A10G (24 GB) vs stock diffusers

`modal run bench_modal.py`: one container (A10G, 64 GB RAM), weights copied to local disk, 20 steps,
CFG 1, seed 0, same prompt. Vanilla is the stock `QwenImage21Pipeline` with `enable_model_cpu_offload()`
(33 GB of bf16 weights do not fit in 24 GB). Sparrow's planner keeps all 32 DiT blocks resident and
streams the text encoder. Each size was run twice in a row; the table shows the second run.

| | vanilla 512² | Sparrow 512² | vanilla 1024² | Sparrow 1024² |
|---|---:|---:|---:|---:|
| end to end | 18.6 s | 5.9 s (8.0 s first call) | 35.9 s | 24.0 s |
| per step | 0.27 s | 0.27 s | 1.14 s | 1.14 s |
| before sampling (text encode + offload moves) | 8.8 s | 0.2 s (1.3 s uncached) | 8.2 s | 0.2 s (cached) |
| after sampling (decode + offload moves) | 4.4 s | 0.2 s | 4.9 s | 1.0 s |
| peak VRAM reserved | 16.5 GiB | 15.9 GiB | 16.5 GiB | 21.5 GiB |

Per-step time is identical: the denoiser is compute-bound once resident. Sparrow's gain is everything around it:
model CPU offload moves the 16 GB text encoder and the DiT across PCIe on every call, while Sparrow streams the
text encoder layer by layer (and caches the prompt embedding) and never evicts the DiT. "Cached" means the
same prompt was encoded earlier in the process; an uncached encode costs about 1.1 s more. Outputs: 512² is
pixel-identical to vanilla; at 1024² 0.67 % of pixels differ by at most 2/255 (not yet traced; latents are
bit-exact in `test_equivalence.py`, so the decode path is the likely source).

## Correctness

`test_equivalence.py` builds a tiny random Qwen-Image-2.1, using the real tokenizer, processor, scheduler and VAE config with 2 DiT blocks and 3 text-encoder layers, and compares Sparrow with the stock `QwenImage21Pipeline` on CUDA. On 2026-12-09, **28 of 28 configurations were bit-exact** (max abs diff 0) for both prompt embeddings and final latents. The configurations covered:
- KV cache on and off;
- CFG 1 and CFG 4 with a negative prompt (block-interleaved);
- 0, 1 (with and without inline pinned-RAM cache) or all blocks resident;
- the text encoder streamed or resident;
- with and without a condition image (vision tower, deepstack and VAE condition latents);
- with and without a random LoRA on all v5 targets, applied on the stock side with Chameleon's `LoraLinear` formula.

On the full model, a "QWEN IMAGE 2.1" neon-sign prompt renders the text correctly. That is the check that would catch a wrong text-encoder readout, such as reading after the final norm.

## Running

```bash
# one image (hold the shared GPU lock on Victoria)
flock /tmp/victoria-gpu.lock /data/projects/sparrow/.venv/bin/python engine.py "prompt" out.png --width 512 --height 512 --steps 20
# Chameleon style transfer
python engine.py "qwen_styleref_transfer, Use image 1 as the exact style reference. a barn owl on a fence post" out.png \
  --image style.png --image-size 512 --lora /data/projects/sparrow/loras/qwen_image21_style_lora_v5_step800.safetensors \
  --width 512 --height 512 --steps 20 --seed 1234
# server (systemd user unit `sparrow` on Victoria, port 7860, Bearer key in /data/projects/sparrow/api-keys.txt)
python client.py "prompt" out.png --width 512 --height 512 --steps 20 --ref style.png --lora qwen_image21_style_lora_v5_step800 --key-file KEYFILE
```

The server API (`/sdcpp/v1/img_gen`) is `prompt`, `negative_prompt`, `width`, `height`, `seed` and `sample_params.{sample_steps, guidance.txt_cfg}`, plus:
- `ref_images`: base64 list, center-fit to `ref_size`, 512 by default;
- `init_image`: the edit or restyle source, which goes first as image 1;
- `lora`: `{name, scale}`, a file stem from the `--loras` folder.

It also has `GET /health` and `/sdcpp/v1/capabilities`. A job holds `/tmp/victoria-gpu.lock` only while it runs, and the server refuses jobs while another CUDA program is active.

## Setup on Victoria

- Weights: `/data/projects/sparrow/Qwen-Image-2.1`, `Qwen/Qwen-Image-2.1` @ `d26bb61231c349cf6b7896fa83353113880e1ba3`, with every LFS file SHA-256-verified (`sha256-verified.txt`). They were downloaded with `pdl.sh`, 8 parallel ranged curl connections: about 8–11 MB/s, where Xet stalled.
- Venv: `/data/projects/sparrow/.venv` reuses the Z-Image stream venv's packages through a `.pth` file (torch 2.13.0+cu130, diffusers git `85c9fa4`, transformers 5.19.0) and adds `torchvision 0.28.0+cu130` for the Qwen3-VL processor.
- Code: `/data/projects/sparrow/server` is an rsync copy of this folder; the launcher is `start-sparrow.sh`.

## Limits and next steps

- Only the Euler sampler, as the pipeline uses; no previews during sampling.
- Planner constants (`ACT_PER_TOKEN`, `VAE_PER_PX`) were measured on one GPU. Bigger cards and other attention backends may need retuning.
- Not yet tried:
  - full pinned-RAM caching on a machine with ≥32 GB of RAM (would eliminate disk I/O after step 1);
  - `torch.compile` with the flex-attention processor.
