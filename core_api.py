"""HTTP adapter for the stateless zero-watermark core."""
from contextlib import asynccontextmanager
import os
from pathlib import Path
from threading import Lock

import cv2
from fastapi import FastAPI, HTTPException
import torch

from round2 import SSCD
from stateless_core import (
    ExtractRequest, ExtractResponse, VerifyRequest, VerifyResponse, extract_features, verify_features,
)
from watermark import sha256


@asynccontextmanager
async def lifespan(app):
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    model = os.environ.get("SSCD_MODEL_PATH")
    app.state.encoder = SSCD(Path(model), "cpu", 16) if model else None
    app.state.model_sha256 = sha256(Path(model)) if model else "none"
    app.state.inference_lock = Lock()
    yield


app = FastAPI(title="Stateless zero-watermark core", version="1.1.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "algorithm": "dct-sift-v1"}


@app.post("/v1/extract", response_model=ExtractResponse)
def extract(request: ExtractRequest):
    try:
        with app.state.inference_lock:
            return extract_features(request, app.state.encoder, app.state.model_sha256)
    except (ValueError, cv2.error) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/v1/verify", response_model=VerifyResponse)
def verify(request: VerifyRequest):
    try:
        return verify_features(request)
    except (ValueError, cv2.error) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
