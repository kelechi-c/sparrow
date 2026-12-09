# Sparrow Design & Benchmarks

This document holds the deeper architectural notes, VRAM planner details, benchmark breakdowns, and reference-machine notes moved out of the main [README](../README.md).

## Files

- [`engine.py`](../engine.py): the streaming inference engine, VRAM planner, and one-shot CLI.
- [`stream_core.py`](../stream_core.py): disk-to-GPU weight streaming (`O_DIRECT` `preadv`, double-buffered GPU slots, inline pinned-RAM cache).
- [`server.py`](../server.py): async HTTP job server exposing the sd-server/zimage-ui API.
- [`client.py`](../client.py): minimal CLI client for `server.py`.
- [`test_equivalence.py`](../test_equivalence.py): bit-exactness test suite against stock diffusers `QwenImage21Pipeline`.
- [`bench_modal.py`](../bench_modal.py): Modal A10G benchmark comparing Sparrow against vanilla diffusers with `enable_model_cpu_offload()`.

## How streaming works

The model code is stock: `QwenImage21Transformer2DModel.forward` and transformers' `Qwen3VLModel.forward` run unchanged. Sparrow swaps the 32 DiT blocks and the 36 text-encoder layers for `Streamed` stand-ins. Before each call, a stand-in pulls its block's weights from a `Streamer` and binds them as parameter views into a GPU buffer, so only the source of the weights changes.

- **Weight sources, per block:**
  - **Resident:** pinned on the GPU for good.
  - **Streamed from disk:** `O_DIRECT` page-aligned `preadv` (3 readers x 1 MiB chunks) straight from the safetensors shards into a pinned staging buffer, bypassing the OS page cache so it runs within 7.5 GB of host RAM.
  - **Streamed from a pinned-RAM cache:** as many streamed blocks as fit in spare host RAM, populated inline on step 1 with zero extra disk reads.
- **Overlap:** a two-stage pipeline decouples the disk reader (filling pinned staging buffers without waiting for GPU slots) from the H2D uploader (copying staging or RAM-cached weights into GPU slots on a side CUDA stream) while block `i` computes. Two GPU slots and two pinned staging buffers are reused through CUDA events; resident pinning and RAM-cache population happen inline during step 1.
- **Text encoder:**
  - Its 36 language layers stream the same way.
  - The 1.2 GB token-embedding table never leaves disk (`DiskEmbedding` reads only the rows a prompt needs).
  - The 1.15 GB vision tower streams via `O_DIRECT` double-buffered 64 MiB windows only when a condition image is present, while the first language layers prefetch during vision forward.
  - Like `QwenImage21Pipeline`, Sparrow reads the last decoder layer before the final norm. Prompt embeddings and condition-image VAE latents are cached on CPU (0 bytes VRAM) across `release()`.
- **Transformer:** the ~0.3 GB of non-block weights (`img_in`, `txt_in`, the shared modulation, `norm_out`, `proj_out`) are kept on the GPU during a job. Prefix KV caching (`use_kv_cache`) works unchanged, so steps 2..N recompute only the target-image tokens.
- **LoRA:** attached unfused as forward hooks on target `nn.Linear` layers: `y = W x + s * B(A x)` in the activation dtype. That is the same expression as Chameleon's `LoraLinear` and PEFT's `Linear`, so the base weights keep streaming untouched. LoRA weights stay on the GPU (~85 MB for the v5 rank-32 adapter).
- **VAE:** cast from the F32 checkpoint to BF16. Decode strategy is chosen from a measured cost of ~7 KB per output pixel (`VAE_PER_PX = 7_000`), never by provoking OOMs:
  1. untiled;
  2. untiled after releasing the resident blocks (which the next job re-pins in about 1 s);
  3. tiled with the largest tile that fits (`512`, `384`, or `256` px; stride 3/4).
- **Sampling:** mirrors `QwenImage21Pipeline.__call__`:
  - the raw chat template, with vision slots right before the prompt;
  - dropping the system tokens;
  - the dynamic exponential shift with terminal `0.02`;
  - the `t / 1000` timestep;
  - the scheduler's own Euler step.

  Defaults are 40 steps and CFG 1, the model's recommended no-guidance setting. CFG > 1 with a negative prompt is supported via block-interleaved execution (both branches run on each block while it is bound, halving disk reads).
- **Noise:** a CUDA generator by default (matching the diffusers README and Chameleon); `--noise cpu` gives machine-independent noise.

## VRAM planner and constants

Sparrow uses one byte-budget planner rather than hard-coded hardware tiers. It runs before each job against all free VRAM, or `--vram N` GiB (enforced via `torch.cuda.set_per_process_memory_fraction` so a large card can emulate a smaller one). The planner subtracts, in order:

1. a VRAM reserve (`--reserve`, default `0.5` GiB);
2. the non-block weights and any loaded LoRA weights;
3. an activation estimate (`ACT_PER_TOKEN = 200_000` bytes per token + `KV_PER_PREFIX_TOKEN = 0.5 MiB` per prefix token for the KV cache, plus `650 MiB` when `--compile` is set without LoRA hooks);
4. streaming slots (default 2 x 436 MB).

It then pins as many of the 32 DiT blocks (436 MB each) as fit, spread evenly so the remaining disk reads are evenly spaced. If all 32 fit, no streaming slots are allocated. If the 36 text-encoder layers (386 MB each) also fit after that, they stay resident too. A partial pinned-RAM cache is used automatically in spare `MemAvailable` (leaving room for 2 staging buffers plus OS/VAE headroom), spread evenly across the remaining streamed blocks.

## Measured on Victoria (RTX 3050 Laptop 6 GB)

Hardware: RTX 3050 Laptop 6 GB over PCIe, NVMe ~5.3 GB/s with 3 x 1 MiB readers, 7.5 GB system RAM. Everything is BF16 with the base model and no CFG (except the CFG=4 row), measured 2026-12-09 as cold single-shot runs (`engine.py`, seed 0):

| run | plan | s/step | GB read/step | text_s | vae_s | peak alloc | total |
|---|---|---:|---:|---:|---:|---:|---:|
| 512², 20 steps, t2i | 9 res + 6 RAM, 2 slots | 1.76 (1.60 steady) | 7.74 | 4.0 s | 1.7 s | 5.0 GB | 40.8 s |
| 512² + 512² style ref + v5 LoRA, 20 steps | 7 res + 4 RAM, 2 slots | 2.08 (1.95 steady) | 9.40 | 6.0 s | 1.0 s | 5.1 GB | 48.6 s |
| 512², 5 steps, CFG 4 (`--cfg 4`) | 9 res + 5 RAM, 2 slots | 2.89 (2.48 steady) | 9.07 | 7.6 s | 1.7 s | 5.0 GB | 23.8 s |
| 1024², 6 steps, t2i (eager, bit-exact) | 7 res + 6 RAM, 2 slots | 5.70 (5.40 steady) | 9.23 | 4.0 s | 5.6 s | 4.6 GB | 43.8 s |
| 1024², 6 steps, t2i (`--compile`, warm) | 6 res + 5 RAM, 2 slots | 5.10 | 11.78 | - | 5.5 s | 5.1 GB | - |
| 1024², `--vram 4.5` | 4 resident | 5.43 | 12.2 | - | - | 3.8 GB | - |
| 1024², `--vram 3.5` | 1 resident | 5.44 | 13.5 | - | - | 2.6 GB | - |
| 1024², 0 resident (`--vram 3`) | 0 | 5.48 | 14.0 | - | - | 2.6 GB | - |
| 768², auto | 7 resident | 2.96 | 10.9 | - | - | 4.7 GB | - |
| 2048², auto (one-off check) | 1 resident | 28.8 | 13.5 | - | - | 4.3 GB | - |

Notes on these measurements:

- **512²:** disk-bound, down from 2.75 s/step (61.7 s total) to **1.76 s/step (40.8 s total, 1.51x faster)** for plain t2i, and from 2.94 s/step (68.1 s total) to **2.08 s/step (48.6 s total, 1.40x faster)** for LoRA + style ref, with bit-identical outputs.
- **1024² and up:** the 3050's compute is the bottleneck, and streaming is hidden completely. **The whole model runs at full speed in 2.6 GB of VRAM** at 1024². Opt-in `--compile` fuses the ~18% elementwise/norm/RoPE overhead (5.54 to 5.10 s/step warm; latent max abs diff `0.67`, pixel mean diff `0.20/255`).
- **Bigger cards** pin more blocks and stop reading the disk. Tiers above 6 GB use the same planner; the budget logic was exercised with `--vram` caps on Victoria and on a Modal A10G (24 GB).
- **Idle footprint between jobs:** ~113 MiB (just the CUDA context). This relies on `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` plus clearing cuBLAS workspaces; without them, about 0.9 GB stayed reserved, pinned by small long-lived tensors in slot-sized segments.
- **Text encoding:** ~4.0 s per cold prompt with the encoder streamed (~6.0 s with a 512² reference image + VAE encode). Prompt embeddings and ref-image VAE latents are cached in CPU RAM (0 bytes VRAM) across `release()`, cutting repeated prompts to ~0.2 s.

## Measured on Modal A10G (24 GB) vs stock diffusers

Run with `modal run bench_modal.py`: one container (NVIDIA A10G, 64 GB RAM), weights copied to local disk (`30.9 GiB`), 20 steps, CFG 1, seed 0, identical prompt. Vanilla is the stock `QwenImage21Pipeline` with `enable_model_cpu_offload()` (the ~33 GB of BF16 weights do not fit in 24 GB). Sparrow's planner keeps all 32 DiT blocks resident and streams the text encoder. Each size was run twice in a row (cold then warm); the table shows the second (warm) run, with first-call values in parentheses where different (`out/modal_a10g/results.json`).

| | vanilla 512² | Sparrow 512² | vanilla 1024² | Sparrow 1024² |
|---|---:|---:|---:|---:|
| end to end | 18.6 s | 5.9 s (8.0 s cold) | 35.9 s | 24.0 s (23.8 s cold) |
| per step | 0.27 s | 0.27 s (0.31 s cold) | 1.14 s | 1.14 s |
| before sampling (text encode + offload) | 8.8 s | 0.2 s (1.3 s uncached) | 8.2 s | 0.2 s (cached) |
| after sampling (decode + offload) | 4.4 s | 0.2 s (0.4 s cold) | 4.9 s | 1.0 s (0.8 s cold) |
| peak VRAM reserved | 16.5 GiB | 15.9 GiB | 16.5 GiB | 21.5 GiB |

Per-step denoiser time is identical once the DiT is resident. Sparrow's speedup comes from everything around it: `enable_model_cpu_offload()` moves the 16 GB text encoder and the DiT across PCIe on every call, whereas Sparrow streams the text encoder layer by layer (and caches the prompt embedding) and never evicts the DiT. Outputs: 512² is pixel-identical to vanilla (`pixel_maxdiff: 0`); at 1024², 0.67% of pixels differ by at most 2/255 (latents are bit-exact in `test_equivalence.py`, so the BF16 decode path is the likely source).

## Correctness

`test_equivalence.py` builds a tiny random Qwen-Image-2.1 (real tokenizer, processor, scheduler, and VAE config with 2 DiT blocks and 3 text-encoder layers) and compares Sparrow with stock `QwenImage21Pipeline` on CUDA. On 2026-12-09, **28 of 28 configurations were bit-exact** (max abs diff `0`) for both prompt embeddings and final latents, covering:

- KV cache on and off;
- CFG 1 and CFG 4 with a negative prompt (block-interleaved);
- 0, 1 (with and without inline pinned-RAM cache), or all blocks resident;
- text encoder streamed or resident;
- with and without a condition image (vision tower, deepstack, and VAE condition latents);
- with and without a random LoRA on all v5 targets, applied on the stock side with Chameleon's `LoraLinear` formula.

On the full model, a `"QWEN IMAGE 2.1"` neon-sign prompt renders the text cleanly, which checks that the text-encoder readout matches the pipeline (reading the last decoder layer before the final norm).

## Running on a shared box (reference setup)

On Victoria, the GPU is shared across workloads:

- Both `engine.py` and `server.py` default to `/data/projects/sparrow/Qwen-Image-2.1` (`SPARROW_MODEL`), `/data/projects/sparrow/loras` (`SPARROW_LORAS`), `/data/projects/sparrow/api-keys.txt` (`SPARROW_KEYS`), and `/tmp/victoria-gpu.lock` (`SPARROW_GPU_LOCK`).
- `server.py` acquires the `flock` lock file only while a job runs, refuses jobs with `"gpu_busy"` if `nvidia-smi` reports another CUDA process (unless `--no-gpu-check` is passed), and releases all GPU memory and pinned RAM between jobs unless `--keep-loaded` is set.
- For one-off CLI runs alongside a running service, wrap the command with `flock`:
  ```bash
  flock /tmp/victoria-gpu.lock python engine.py "prompt" out.png --width 512 --height 512 --steps 20
  ```
- Tested software stack on Victoria and Modal: Python 3.12, `torch 2.13.0+cu130`, `torchvision 0.28.0+cu130`, `transformers 5.19.0`, `accelerate 1.16.0`, `safetensors 0.8.0`, `diffusers` git `85c9fa4`, `pillow`, `numpy`.
- Weights on Victoria: `Qwen/Qwen-Image-2.1` at revision `d26bb61231c349cf6b7896fa83353113880e1ba3` with SHA-256-verified LFS files.
