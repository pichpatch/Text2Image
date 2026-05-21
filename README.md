# Text2Image

Local text-to-image service powered by [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) — a 6B-parameter image model that runs on consumer hardware under Apache 2.0.

Runs locally on Apple Silicon (MPS), CUDA, or CPU. Tested target: **MacBook Pro M2 Pro / 32GB**. No internet required after the initial weight download.

---

## TL;DR — the three commands

```bash
./run               # start the server at http://127.0.0.1:8000 (foreground, Ctrl+C to stop)
./gen "your prompt" # generate an image (auto-starts the server if it isn't running)
./close             # stop the server
```

That's it.

---

## First-time setup

```bash
cd /Users/whaikung/Documents/code/whai/projects/Text2Image
./run
```

`./run` self-bootstraps:

1. Creates a Python 3.13 virtual environment in `.venv/`.
2. Installs PyTorch, diffusers (from git — Z-Image needs the latest), FastAPI, etc.
3. Downloads ~12 GB of model weights from HuggingFace to `~/.cache/huggingface/` *(only on the very first image generation, not at startup)*.
4. Starts the server at <http://127.0.0.1:8000/>.

Once you see `Uvicorn running on http://127.0.0.1:8000`, the server is ready.

> **Note:** model weights are downloaded the first time the model is loaded into memory (i.e. the first generation request), not when the server starts. The first image will take ~10 minutes; every subsequent image is fast.

---

## How it works (architecture)

```
                            ┌────────────────────────┐
                            │   Z-Image-Turbo model  │
                            │   (12 GB, in RAM/GPU)  │
                            └───────────▲────────────┘
                                        │
       ┌───────────────────┐    ┌───────┴────────┐    ┌──────────────────┐
       │  Web UI           │    │ FastAPI server │    │   ./gen CLI      │
       │ http://127.0.0.1  │◄──►│ (uvicorn)      │◄──►│ (curl wrapper)   │
       │       :8000/      │    │ port 8000      │    │                  │
       └───────────────────┘    └────────────────┘    └──────────────────┘
```

The Python app is a **FastAPI server** that holds the model in memory. You talk to it three ways:

- 🌐 **Web UI** in the browser
- 🛠 **CLI** (`./gen`) — fastest, reuses the warm model
- 🔌 **HTTP API** (`POST /generate`) — for scripts and other apps

You only need one server running. `./gen` automatically starts one if it isn't already up.

---

## The three commands in detail

### `./run` — start the server (foreground)

```bash
./run                  # http://127.0.0.1:8000
./run 0.0.0.0          # listen on all network interfaces (LAN access)
PORT=9000 ./run        # custom port
```

- Runs in the foreground so you can see the logs.
- Press **Ctrl+C** to stop.
- Auto-frees the port if something is already bound.
- Auto-installs dependencies on first run.

### `./gen` — generate an image from the CLI

```bash
./gen "a red apple on a wooden table"
./gen "anime girl in a cafe, soft light" --seed 42 -o cafe.png
./gen "wide mountain landscape at sunset" --width 1280 --height 768 --steps 9 --no-open --out mountain.png
./gen --help
```

| Flag | Default | Description |
|---|---|---|
| *(positional)* | — | The prompt text. Wrap in quotes. |
| `-o, --out` | `image-<timestamp>.png` | Output filename |
| `--width` | `1024` | Pixels (multiples of 64) |
| `--height` | `1024` | Pixels (multiples of 64) |
| `--steps` | `9` | Denoising steps (8 DiT forwards) |
| `--seed` | random | Set an integer for reproducible output |
| `--no-open` | (off) | Skip auto-opening the result in Preview |

What it does:

1. Pings <http://127.0.0.1:8000/health>.
2. If the server isn't running, **auto-starts it in the background** and waits until it's ready.
3. Sends your prompt to `/generate`.
4. Saves the PNG and opens it in Preview (unless `--no-open`).

### `./close` — stop the server

```bash
./close                 # default port 8000
PORT=9000 ./close       # if you launched on a custom port
```

Stops any server started by `./run` or auto-launched by `./gen`. Safe to run when nothing is up (just prints "nothing was running").

---

## Web UI & HTTP API

Once `./run` is up (or `./gen` has auto-started a server), the web UI lives at:

<http://127.0.0.1:8000/>

For scripts, use the HTTP API directly:

```bash
curl -X POST http://127.0.0.1:8000/generate \
  -H 'content-type: application/json' \
  -d '{"prompt":"a tiny dragon perched on a teacup, watercolor","seed":42}' \
  --output dragon.png
```

Returns raw `image/png`. Use `POST /generate_json` if you'd rather have a base64 JSON response.

Request body fields:

```jsonc
{
  "prompt": "string (required)",
  "width": 1024,             // 256–1536, multiples of 64
  "height": 1024,            // 256–1536
  "num_inference_steps": 9,  // 4–20, default 9
  "seed": null,              // integer or null
  "format": "png"            // "png" or "jpeg"
}
```

---

## Configuration

Project config lives in `.env` (gitignored). Copy `.env.example` to `.env` and edit. All variables are optional:

| Variable | Default | What it does |
|---|---|---|
| `Z_IMAGE_MODEL_ID` | `Tongyi-MAI/Z-Image-Turbo` | HuggingFace model id or local folder path |
| `HF_TOKEN` | *(none)* | Only needed for gated/private models |
| `Z_IMAGE_DTYPE` | auto | Override precision: `bfloat16`, `float16`, `float32` |
| `PORT` | `8000` | Server port (used by `./run` and `./close`) |

---

## Performance (M2 Pro, 32 GB)

| Resolution | Time per image |
|---|---|
| 768×768 | ~2 minutes |
| 1024×1024 | ~3–4 minutes |
| 1024×1536 | ~5–6 minutes |

- First generation also includes a one-time ~12 GB weight download.
- Subsequent images reuse the warm model — no reload.
- `guidance_scale` is forced to `0.0` (required by the Turbo variant).
- `num_inference_steps=9` produces 8 DiT forwards (the canonical Turbo setting).

### Why isn't it sub-second like the model card says?

Those benchmarks are on an NVIDIA H800 (a ~$30 k datacenter GPU). On Apple Silicon MPS the same model runs in **bfloat16** instead of float16 (fp16 produces NaN/black images on current MPS builds) and the VAE is forced to float32 for numerical stability. That trade keeps images correct but is much slower than a 4090 or H100.

If you want fast inference, run the **same code** on a CUDA box — `pipeline.py` auto-detects CUDA and switches to bf16 there too. Expect ~1–3 s per image on an A10G/L4/4090.

---

## Project layout

```
.
├── run                  # ./run    — start server (foreground)
├── close                # ./close  — stop server
├── gen                  # ./gen    — CLI client (auto-starts server)
├── app.py               # FastAPI app (HTTP endpoints + web UI)
├── pipeline.py          # Model loader + generate() function (auto-picks MPS/CUDA/CPU)
├── generate.py          # Standalone CLI (loads model in-process; slow but server-less)
├── static/index.html    # Web UI
├── requirements.txt
├── .env                 # Local config (gitignored)
└── .env.example
```

---

## Common questions

**Does it need the internet?**
Only for the one-time model download. After that, fully offline.

**Can I make it better at my style / subject?**
Train a small LoRA on a cloud GPU (~$5–50). Out of scope for this repo.

**Why does generation produce a black image?**
Pre-existing bug in MPS float16 for this transformer. We default to bfloat16 on MPS to avoid it. If you ever see black output, set `Z_IMAGE_DTYPE=float32` in `.env` (slow but maximally stable).

**Can I run on AWS Lambda?**
No — Lambda has no GPU and a 10 GB memory cap. Use serverless GPU (Modal, RunPod, Replicate) or EC2 g5.

**Can I run it in Docker on Mac?**
You *can*, but Docker on macOS has no MPS access, so it falls back to CPU and becomes 30–50× slower. Run directly on macOS for dev. Docker is for Linux+CUDA deployment.
