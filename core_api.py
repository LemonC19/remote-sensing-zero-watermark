"""HTTP adapter for the stateless zero-watermark core."""
from contextlib import asynccontextmanager
from threading import Lock

import cv2
from fastapi import FastAPI, HTTPException

from stateless_core import ExtractRequest, ExtractResponse, extract_features


@asynccontextmanager
async def lifespan(app):
    cv2.setNumThreads(2)
    app.state.inference_lock = Lock()
    yield


app = FastAPI(title="Stateless zero-watermark core", version="1.1.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "algorithm": "image-features-v2",
            "retrieval_enabled": False, "model_sha256": "none"}


@app.post("/v1/extract", response_model=ExtractResponse)
def extract(request: ExtractRequest):
    try:
        with app.state.inference_lock:
            return extract_features(request)
    except (ValueError, cv2.error) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
