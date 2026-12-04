"""HTTP adapter for the stateless zero-watermark core."""
from contextlib import asynccontextmanager
from threading import Lock

import cv2
from fastapi import FastAPI, HTTPException

from feature_match import compare_features
from stateless_core import CompareRequest, CompareResponse, ExtractRequest, ExtractResponse, extract_features


@asynccontextmanager
async def lifespan(app):
    cv2.setNumThreads(2)
    app.state.inference_lock = Lock()
    yield


app = FastAPI(title="Stateless zero-watermark core", version="1.2.0", lifespan=lifespan)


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


@app.post("/v1/compare", response_model=CompareResponse)
def compare(request: CompareRequest):
    try:
        with app.state.inference_lock:
            return compare_features(request.reference_features.model_dump(mode="json"),
                                    request.query_features.model_dump(mode="json"))
    except (ValueError, cv2.error) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
