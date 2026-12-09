# Sparrow Usage, CLI Options & API

This guide holds the full CLI reference, LoRA and reference-image usage, HTTP server/client setup, and API details moved out of [README.md](../README.md). For architecture and benchmark tables, see [docs/DESIGN.md](DESIGN.md).

## One-shot CLI (`engine.py`)

Text-to-image:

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

## Server and client (`server.py`, `client.py`)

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

**Running on a shared box:** by default `server.py` releases all GPU memory (~113 MiB idle CUDA context) and pinned host RAM between jobs, takes an `flock` lease (`--gpu-lock`) only while a job runs, and rejects requests with `"gpu_busy"` if `nvidia-smi` shows another CUDA process. Pass `--keep-loaded` on a dedicated GPU, or see [docs/DESIGN.md](DESIGN.md) for the reference shared-machine setup.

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
