"""Shared pipeline loader for Z-Image-Turbo on Apple Silicon (MPS), CUDA, or CPU."""
from __future__ import annotations

import os
import torch
from diffusers import ZImagePipeline
from dotenv import load_dotenv

# Load .env from the project root if present. Values already in os.environ win.
load_dotenv()

# Allow ops not implemented on MPS to silently fall back to CPU.
# Without this, certain VAE/transformer kernels can raise on Apple Silicon.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

MODEL_ID = os.environ.get("Z_IMAGE_MODEL_ID", "Tongyi-MAI/Z-Image-Turbo")
HF_TOKEN = os.environ.get("HF_TOKEN")  # only needed for gated/private models

# Override the transformer/text dtype, e.g. "float32" if you still see black images.
_DTYPE_OVERRIDE = os.environ.get("Z_IMAGE_DTYPE", "").strip().lower()


def _parse_dtype(name: str) -> torch.dtype | None:
    return {
        "float32": torch.float32, "fp32": torch.float32,
        "float16": torch.float16, "fp16": torch.float16,
        "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
    }.get(name)


def pick_device() -> tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        dt = _parse_dtype(_DTYPE_OVERRIDE) or torch.bfloat16
        return "cuda", dt
    if torch.backends.mps.is_available():
        # bfloat16 default: float16 produces NaN/black images for Z-Image on
        # current MPS builds. bf16 has the same exponent range as fp32 so it
        # stays numerically stable while running ~8x faster than fp32.
        dt = _parse_dtype(_DTYPE_OVERRIDE) or torch.bfloat16
        return "mps", dt
    return "cpu", _parse_dtype(_DTYPE_OVERRIDE) or torch.float32


_pipe: ZImagePipeline | None = None


def get_pipeline() -> ZImagePipeline:
    global _pipe
    if _pipe is not None:
        return _pipe

    device, dtype = pick_device()
    print(f"[pipeline] loading {MODEL_ID} on {device} ({dtype})...")
    pipe = ZImagePipeline.from_pretrained(MODEL_ID, torch_dtype=dtype, token=HF_TOKEN)
    pipe.to(device)

    if device == "mps":
        # The classic Apple Silicon "black image" fix: VAE is numerically
        # fragile in fp16/bf16, so keep it in fp32. Adds a small overhead
        # only at the final decode step.
        if hasattr(pipe, "vae") and pipe.vae is not None:
            print("[pipeline] forcing VAE to float32 (MPS stability)")
            pipe.vae.to(dtype=torch.float32)
        pipe.enable_attention_slicing()

    _pipe = pipe
    return _pipe


def generate(
    prompt: str,
    width: int = 1024,
    height: int = 1024,
    num_inference_steps: int = 9,
    seed: int | None = None,
):
    pipe = get_pipeline()
    device, _ = pick_device()
    generator = (
        torch.Generator(device=device if device != "mps" else "cpu").manual_seed(seed)
        if seed is not None
        else None
    )
    result = pipe(
        prompt=prompt,
        width=width,
        height=height,
        num_inference_steps=num_inference_steps,
        guidance_scale=0.0,  # Turbo requires guidance_scale=0
        generator=generator,
    )
    return result.images[0]
