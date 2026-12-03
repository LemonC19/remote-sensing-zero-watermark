"""HTTP adapter for the stateless zero-watermark core."""
from contextlib import asynccontextmanager
import os
from pathlib import Path
from threading import Lock

import cv2
from fastapi import FastAPI, HTTPException

from stateless_core import ExtractRequest, ExtractResponse, extract_features
from watermark import sha256


@asynccontextmanager
async def lifespan(app):
    cv2.setNumThreads(2)
    model = os.environ.get("SSCD_MODEL_PATH")
    app.state.encoder = None
    if model:
        try:
            import torch
            from sscd import SSCD
        except ImportError as exc:
            raise RuntimeError(
                "SSCD requires requirements-model.txt or a Docker build with INCLUDE_SSCD=true."
            ) from exc
        torch.set_num_threads(4)
        app.state.encoder = SSCD(Path(model), "cpu", 16)
    app.state.model_sha256 = sha256(Path(model)) if model else "none"
    app.state.inference_lock = Lock()
    yield


app = FastAPI(title="Stateless zero-watermark core", version="1.1.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "algorithm": "image-features-v2",
            "retrieval_enabled": app.state.encoder is not None,
            "model_sha256": app.state.model_sha256}


@app.post("/v1/extract", response_model=ExtractResponse)
def extract(request: ExtractRequest):
    try:
        with app.state.inference_lock:
            return extract_features(request, app.state.encoder, app.state.model_sha256)
    except (ValueError, cv2.error) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
