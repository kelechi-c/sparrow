# Sparrow

Sparrow runs **Qwen-Image-2.1** (7B DiT + Qwen3-VL-8B text encoder, ~33 GB of weights) entirely in **BF16** on GPUs far smaller than the model (6 GB and up) by streaming weights directly from NVMe with `O_DIRECT`. There is no quantization and no model surgery, and outputs are **bit-identical** to stock diffusers `QwenImage21Pipeline` (verified on 28/28 tiny-model test configurations). It also supports condition images and unfused LoRAs (such as [`tensorkelechi/qwen-image-2.1-styleref-lora`](https://huggingface.co/tensorkelechi/qwen-image-2.1-styleref-lora)) through the same streaming path.

## Headline numbers

| benchmark | config | speed | memory / vs vanilla |
|---|---|---|---|
| **RTX 3050 6 GB** (7.5 GB RAM) | 512², 20 steps, t2i | **40.8 s** total (1.76 s/step, 1.60 s steady) | 5.0 GB peak VRAM (1.51x faster than baseline 61.7 s) |
| **RTX 3050 6 GB** (7.5 GB RAM) | 1024², 6 steps, t2i (eager) | **43.8 s** total (5.70 s/step, 5.40 s steady) | 4.6 GB peak VRAM (runs down to **2.6 GB** with `--vram 3`) |
| **Modal A10G 24 GB** (warm, 20 steps) | 512² t2i | **5.9 s** total (8.0 s first call) vs **18.6 s** vanilla | 15.9 GiB vs 16.5 GiB peak reserved |
| **Modal A10G 24 GB** (warm, 20 steps) | 1024² t2i | **24.0 s** total (23.8 s cold) vs **35.9 s** vanilla | 21.5 GiB vs 16.5 GiB peak reserved |
| **Equivalence (`test_equivalence.py`)** | 28 CUDA test configs | **28/28 bit-exact** (0 max abs diff) | matches `QwenImage21Pipeline` embeddings and latents |

Vanilla on A10G uses stock `QwenImage21Pipeline` with `enable_model_cpu_offload()` because 33 GB of BF16 weights do not fit in 24 GB. See [docs/DESIGN.md](docs/DESIGN.md) for the full benchmark tables and breakdown.

![Sparrow vs. others: GPU memory against latency (BF16)](assets/tradeoff.png)

## Quick start

### Requirements and install

Sparrow targets **Linux** with a filesystem supporting `O_DIRECT` (NVMe recommended) and CUDA. Install Python dependencies (tested with Python 3.12, `torch 2.13.0+cu130`, `torchvision 0.28.0+cu130`, `transformers 5.19.0`, `accelerate 1.16.0`, `safetensors 0.8.0`, and `diffusers` git `85c9fa4` with `QwenImage21Pipeline`):

```bash
pip install torch torchvision transformers accelerate safetensors pillow numpy \
  "diffusers @ https://github.com/huggingface/diffusers/archive/85c9fa4caee33d1c5b473395784471d2d7957c1b.zip"
```

Download `Qwen/Qwen-Image-2.1` locally and point `SPARROW_MODEL` (or `--model`) at the directory:

```bash
export SPARROW_MODEL=/path/to/Qwen-Image-2.1
```

### One-shot CLI (`engine.py`)

```bash
python engine.py "A red fox sitting in a snowy birch forest at dawn" out.png \
  --width 512 --height 512 --steps 20 --seed 0
```

With a style-reference image and LoRA:

```bash
python engine.py "qwen_styleref_transfer, Use image 1 as the exact style reference. a barn owl on a fence post" out.png \
  --image style.png --image-size 512 --lora /path/to/style_lora.safetensors \
  --width 512 --height 512 --steps 20 --seed 1234
```

### Server and client (`server.py`, `client.py`)

Create a key file with one Bearer token per line, then start the HTTP server:

```bash
echo "your-secret-token" > api-keys.txt
python server.py --model "$SPARROW_MODEL" --keys api-keys.txt --loras /path/to/loras --gpu-lock ""
```

Send a job from another terminal:

```bash
SPARROW_KEY="your-secret-token" python client.py "A red fox in a snowy birch forest" out.png \
  --width 512 --height 512 --steps 20
```

**Running on a shared box:** by default `server.py` releases all GPU memory (~113 MiB idle CUDA context) and pinned host RAM between jobs, takes an `flock` lease (`--gpu-lock`) only while a job runs, and rejects requests with `"gpu_busy"` if `nvidia-smi` shows another CUDA process. Pass `--keep-loaded` on a dedicated GPU, or see [docs/DESIGN.md](docs/DESIGN.md) for the reference shared-machine setup.

## How it works

- **Zero-surgery streaming:** stock `QwenImage21Transformer2DModel.forward` and `Qwen3VLModel.forward` run unchanged. Sparrow replaces the 32 DiT blocks and 36 text-encoder layers with `Streamed` stand-ins that bind each block's weights into a GPU slot right before it runs.
- **Overlapped `O_DIRECT` + pinned-RAM pipeline:** a decoupled reader pulls page-aligned chunks (`O_DIRECT` `preadv`, 3 x 1 MiB readers, bypassing the OS page cache) into pinned staging buffers while a side CUDA stream uploads the next block during compute. Spare host RAM holds an inline pinned-RAM cache of streamed blocks, and `DiskEmbedding` reads only the prompt's token rows from the 1.2 GB embedding table.
- **Byte-budget VRAM planner:** before each job, Sparrow measures free VRAM (or `--vram N`), subtracts headroom, non-block weights, LoRA weights, activation/KV estimates, and 2 streaming slots, then pins as many evenly spaced DiT blocks (and text-encoder layers, if room) as fit. VAE decode picks untiled, release-then-untiled, or tiled (512, 384, or 256 px) from a measured ~7 KB/pixel budget without provoking OOMs.
- **Unfused LoRA and CPU caches:** LoRAs attach as forward hooks (`y = W x + s * B(A x)`) so base weights stream untouched. Prompt embeddings and condition-image VAE latents stay cached in CPU RAM across jobs.

For architecture details, planner constants, and full Victoria/Modal numbers, see [docs/DESIGN.md](docs/DESIGN.md).

## Options

### Engine and planner flags (`engine.py` and `server.py`)

| flag | default | description |
|---|---|---|
| `--vram` | `auto` | GiB VRAM budget (`auto` = all free VRAM; `N` enforces a cap via `set_per_process_memory_fraction`) |
| `--resident-blocks` | planner | Override number of DiT blocks pinned on GPU (`0`-`32`) |
| `--text-encoder` | `auto` | Text encoder residency (`auto`, `gpu`, or `stream`) |
| `--slots` | `2` | GPU buffer slots for streamed blocks (`>= 2`) |
| `--ram-cache` | `auto` | Cache streamed blocks in spare pinned host RAM (`auto`, `on`, or `off`) |
| `--vae-tiling` | `auto` | VAE decode tiling mode (`auto`, `on`, or `off`) |
| `--reserve` | `0.5` | GiB of VRAM headroom reserved by the planner |
| `--compile` | off | Opt-in `torch.compile` on DiT blocks (faster at `1024+`, not bit-exact) |

### Generation flags (`engine.py`)

Positional arguments: `prompt out`.

| flag | default | description |
|---|---|---|
| `--model` | `SPARROW_MODEL` | Path to `Qwen-Image-2.1` weights |
| `--negative` | `""` | Negative prompt |
| `--width`, `--height` | `1024` | Output width and height |
| `--steps` | `40` | Sampling steps |
| `--cfg` | `1.0` | True CFG scale (`1.0` disables CFG) |
| `--seed` | `0` | RNG seed |
| `--no-kv-cache` | off | Disable DiT prefix KV caching |
| `--image` | `[]` | Condition image path (repeatable for image 1, 2, ...) |
| `--image-size` | `0` | Center-fit condition images to square `N`x`N` first (`512` for Chameleon refs) |
| `--lora` | none | Path to LoRA `.safetensors` (diffusers/PEFT key layout) |
| `--lora-scale` | `1.0` | LoRA scale |
| `--noise` | `cuda` | Noise generator device (`cuda` or `cpu`) |

### Server flags (`server.py`)

| flag | env var | default | description |
|---|---|---|---|
| `--model` | `SPARROW_MODEL` | `/data/projects/sparrow/Qwen-Image-2.1` | Path to `Qwen-Image-2.1` weights |
| `--host` | `SPARROW_HOST` | `0.0.0.0` | Listen address |
| `--port` | `SPARROW_PORT` | `7860` | Listen port |
| `--keys` | `SPARROW_KEYS` | `/data/projects/sparrow/api-keys.txt` | File with one Bearer key per line |
| `--gpu-lock` | `SPARROW_GPU_LOCK` | `/tmp/victoria-gpu.lock` | `flock` file held during jobs (`''` to disable) |
| `--no-gpu-check` | - | off | Do not refuse jobs when other CUDA programs run |
| `--keep-loaded` | - | off | Keep resident weights and pinned RAM cache between jobs |
| `--loras` | `SPARROW_LORAS` | `/data/projects/sparrow/loras` | Folder of `.safetensors` LoRAs selected by stem |

### Client flags (`client.py`)

Positional arguments: `prompt out`. Auth via `SPARROW_KEY` env var or `--key-file`.

| flag | default | description |
|---|---|---|
| `--url` | `SPARROW_URL` or `http://localhost:7860` | Server base URL |
| `--key-file` | none | File containing Bearer API key (alternative to `SPARROW_KEY`) |
| `--negative` | `""` | Negative prompt |
| `--width`, `--height` | `1024` | Output dimensions |
| `--steps` | `40` | Sampling steps |
| `--seed` | `-1` | RNG seed (`-1` = random) |
| `--cfg` | `1.0` | True CFG scale |
| `--ref` | `[]` | Style/condition reference image (repeatable) |
| `--ref-size` | `512` | Center-fit size for `--ref` images |
| `--init` | none | Edit/restyle source image (goes first as image 1) |
| `--lora` | none | LoRA stem name on the server |
| `--lora-scale` | `1.0` | LoRA scale |

## API

`server.py` implements the async sd-server/zimage-ui subset. Every endpoint except `GET /health` requires `Authorization: Bearer <key>`.

- `GET /health`: returns `ok`, `model`, `gpu_allocated_mib`, `gpu_reserved_mib`.
- `GET /sdcpp/v1/capabilities`: returns supported model (`qwen_image_2.1`), sampler (`euler`), available `loras`, active `options`, and `last_plan`.
- `POST /sdcpp/v1/img_gen`: enqueues a job and returns HTTP `202` with `id` and `poll_url`.
- `GET /sdcpp/v1/jobs/{id}`: polls job status, `progress`, `result` (`b64_json` PNG + `generation_info`), or `error`.
- `POST /sdcpp/v1/jobs/{id}/cancel`: cancels a queued or running job.

Standard `img_gen` fields are `model` (`"qwen_image_2.1"`), `prompt`, `negative_prompt`, `width` / `height` (`256`-`2752`, multiples of `32`, max `2752 * 1536` ~4.2 MP), `seed` (`-1` for random), `batch_count` (`1`), and `sample_params` (`sample_steps` `1`-`100` default `40`, `sample_method` `"euler"`, `guidance.txt_cfg` `1`-`20` default `1.0`). Sparrow adds:

- `ref_images`: list of up to 4 base64 images, center-fit to `ref_size`.
- `ref_size`: integer `0`-`2048` (default `512`; `0` keeps original size).
- `init_image`: base64 edit/restyle source image, placed first as image 1 (aspect preserved, scaled near output size and rounded to multiples of `32`).
- `lora`: `{"name": "<stem>", "scale": 1.0}` (or `"<stem>"`), matching a `.safetensors` stem in `--loras` (`scale` from `-4` to `4`).

## Correctness

`test_equivalence.py` builds a tiny random Qwen-Image-2.1 (real tokenizer, processor, scheduler, and VAE config with 2 DiT blocks and 3 text-encoder layers) and compares Sparrow against stock `QwenImage21Pipeline` on CUDA across 28 combinations of KV cache, CFG 1/4, 0/1/all resident blocks, inline RAM cache, streamed/resident text encoder, condition images, and unfused LoRAs. All **28/28 configurations were bit-exact** (0 max abs diff) on prompt embeddings and final latents. On the Modal A10G benchmark, 512² outputs are pixel-identical (`pixel_maxdiff: 0`) and 1024² outputs match within `2/255` on 0.67% of pixels (`pixel_maxdiff: 2`).

## Limits

- Euler sampler only (`sample_method: "euler"`), matching the pipeline; no intermediate step previews.
- Linux with `O_DIRECT` + `preadv` support required for disk streaming.
- Planner constants (`ACT_PER_TOKEN`, `VAE_PER_PX`) were measured on one RTX 3050 6 GB; larger cards or other attention backends may benefit from tuning.
- VRAM tiers above 6 GB were exercised via `--vram` simulation on Victoria and on Modal A10G (24 GB); intermediate 8-16 GB cards have not been benchmarked directly.
- Full pinned-RAM caching on >=32 GB RAM machines and `torch.compile` with flex-attention are not yet tested.

## Further reading

- Full write-up: [Sparrow: Running Qwen-Image-2.1 in BF16 on Low-VRAM GPUs](https://artifacts.kelechi.cc/articles/sparrow-qwen-image-21-low-vram)
- Architecture, planner math, and full benchmarks: [docs/DESIGN.md](docs/DESIGN.md)
