"""FastAPI service exposing Z-Image-Turbo text-to-image generation."""
from __future__ import annotations

import base64
import io
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from pipeline import generate, get_pipeline

app = FastAPI(title="Z-Image-Turbo Text-to-Image")

STATIC_DIR = Path(__file__).parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=2000)
    width: int = Field(1024, ge=256, le=1536)
    height: int = Field(1024, ge=256, le=1536)
    num_inference_steps: int = Field(9, ge=4, le=20)
    seed: int | None = None
    format: str = Field("png", pattern="^(png|jpeg)$")


@app.on_event("startup")
def _warmup() -> None:
    get_pipeline()


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


def _image_bytes(image, fmt: str) -> bytes:
    buf = io.BytesIO()
    pil_fmt = "JPEG" if fmt == "jpeg" else "PNG"
    image.save(buf, format=pil_fmt)
    return buf.getvalue()


@app.post("/generate")
def generate_image(req: GenerateRequest) -> Response:
    try:
        image = generate(
            prompt=req.prompt,
            width=req.width,
            height=req.height,
            num_inference_steps=req.num_inference_steps,
            seed=req.seed,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    data = _image_bytes(image, req.format)
    media = "image/jpeg" if req.format == "jpeg" else "image/png"
    return Response(content=data, media_type=media)


@app.post("/generate_json")
def generate_image_json(req: GenerateRequest) -> dict:
    image = generate(
        prompt=req.prompt,
        width=req.width,
        height=req.height,
        num_inference_steps=req.num_inference_steps,
        seed=req.seed,
    )
    data = _image_bytes(image, req.format)
    return {
        "format": req.format,
        "width": req.width,
        "height": req.height,
        "image_base64": base64.b64encode(data).decode("ascii"),
    }
