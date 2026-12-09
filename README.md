# Sparrow

Sparrow runs **Qwen-Image-2.1** (7B DiT + Qwen3-VL-8B text encoder, ~33 GB of weights) entirely in **BF16** on GPUs far smaller than the model (6 GB and up) by streaming weights directly from NVMe with `O_DIRECT`. There is no quantization and no model surgery, and outputs are **bit-identical** to stock diffusers `QwenImage21Pipeline` (verified on 28/28 tiny-model test configurations). It also supports condition images and unfused LoRAs (such as [`tensorkelechi/qwen-image-2.1-styleref-lora`](https://huggingface.co/tensorkelechi/qwen-image-2.1-styleref-lora)) through the same streaming path.

## Results

| benchmark | config | speed | memory / vs vanilla |
|---|---|---|---|
| **RTX 3050 6 GB** (7.5 GB RAM) | 512², 20 steps, t2i | **40.8 s** total (1.76 s/step, 1.60 s steady) | 5.0 GB peak VRAM (1.51x faster than baseline 61.7 s) |
| **RTX 3050 6 GB** (7.5 GB RAM) | 1024², 6 steps, t2i (eager) | **43.8 s** total (5.70 s/step, 5.40 s steady) | 4.6 GB peak VRAM (runs down to **2.6 GB** with `--vram 3`) |
| **Modal A10G 24 GB** (warm, 20 steps) | 512² t2i | **5.9 s** total (8.0 s first call) vs **18.6 s** vanilla | 15.9 GiB vs 16.5 GiB peak reserved |
| **Modal A10G 24 GB** (warm, 20 steps) | 1024² t2i | **24.0 s** total (23.8 s cold) vs **35.9 s** vanilla | 21.5 GiB vs 16.5 GiB peak reserved |
| **Equivalence (`test_equivalence.py`)** | 28 CUDA test configs | **28/28 bit-exact** (0 max abs diff) | matches `QwenImage21Pipeline` embeddings and latents |

Vanilla on A10G uses stock `QwenImage21Pipeline` with `enable_model_cpu_offload()` because 33 GB of BF16 weights do not fit in 24 GB. On the Modal A10G benchmark, 512² outputs are pixel-identical (`pixel_maxdiff: 0`) and 1024² outputs match within `2/255` on 0.67% of pixels.

![Sparrow vs. others: GPU memory against latency (BF16)](assets/tradeoff.png)

## How it works

- **Zero-surgery streaming:** stock `QwenImage21Transformer2DModel.forward` and `Qwen3VLModel.forward` run unchanged. Sparrow replaces the 32 DiT blocks and 36 text-encoder layers with `Streamed` stand-ins that bind each block's weights into a GPU slot right before it runs.
- **Overlapped `O_DIRECT` + pinned-RAM pipeline:** a decoupled reader pulls page-aligned chunks (`O_DIRECT` `preadv`, 3 x 1 MiB readers, bypassing the OS page cache) into pinned staging buffers while a side CUDA stream uploads the next block during compute. Spare host RAM holds an inline pinned-RAM cache of streamed blocks, and `DiskEmbedding` reads only the prompt's token rows from the 1.2 GB embedding table.
- **Byte-budget VRAM planner:** before each job, Sparrow measures free VRAM (or `--vram N`), subtracts headroom, non-block weights, LoRA weights, activation/KV estimates, and 2 streaming slots, then pins as many evenly spaced DiT blocks (and text-encoder layers, if room) as fit. VAE decode picks untiled, release-then-untiled, or tiled (512, 384, or 256 px) from a measured ~7 KB/pixel budget without provoking OOMs.
- **Unfused LoRA and CPU caches:** LoRAs attach as forward hooks (`y = W x + s * B(A x)`) so base weights stream untouched. Prompt embeddings and condition-image VAE latents stay cached in CPU RAM across jobs.

## Quick start

Sparrow targets **Linux** with CUDA and a filesystem supporting `O_DIRECT` (NVMe recommended). Install dependencies (tested with Python 3.12 and `torch 2.13.0+cu130`):

```bash
pip install torch torchvision transformers accelerate safetensors pillow numpy \
  "diffusers @ https://github.com/huggingface/diffusers/archive/85c9fa4caee33d1c5b473395784471d2d7957c1b.zip"
```

Point `SPARROW_MODEL` (or `--model`) at a local `Qwen/Qwen-Image-2.1` directory and run a generation:

```bash
export SPARROW_MODEL=/path/to/Qwen-Image-2.1
python engine.py "A red fox sitting in a snowy birch forest at dawn" out.png \
  --width 512 --height 512 --steps 20 --seed 0
```

For LoRAs and reference images, HTTP server/client setup, all CLI flags, and the API, see [docs/USAGE.md](docs/USAGE.md).

## Further reading

- Usage, CLI options, server/client, and HTTP API: [docs/USAGE.md](docs/USAGE.md)
- Architecture, planner math, correctness details, and full benchmarks: [docs/DESIGN.md](docs/DESIGN.md)
- Full write-up: [Sparrow: Running Qwen-Image-2.1 in BF16 on Low-VRAM GPUs](https://artifacts.kelechi.cc/articles/sparrow-qwen-image-21-low-vram)
