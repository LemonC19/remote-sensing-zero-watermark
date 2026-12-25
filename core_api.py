"""HTTP adapter for the stateless zero-watermark core."""
from contextlib import asynccontextmanager
from threading import Lock
from zipfile import BadZipFile

import cv2
from fastapi import FastAPI, HTTPException, UploadFile

from batch_extract import MAX_UPLOAD, BatchResponse, extract_archive
from feature_match import compare_many
from stateless_core import (CompareRequest, CompareResponse, ExtractRequest,
                            ExtractResponse, extract_features)


@asynccontextmanager
async def lifespan(app):
    cv2.setNumThreads(2)
    app.state.inference_lock = Lock()
    yield


app = FastAPI(title="Stateless zero-watermark core", version="1.3.0", lifespan=lifespan)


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


@app.post("/v1/extract/batch", response_model=BatchResponse, response_model_exclude_none=True)
def extract_batch(file: UploadFile):
    if file.size is not None and file.size > MAX_UPLOAD:
        raise HTTPException(413, "ZIP exceeds 64 MiB.")
    try:
        with app.state.inference_lock:
            return extract_archive(file.file)
    except OverflowError as exc:
        raise HTTPException(413, str(exc)) from exc
    except (BadZipFile, ValueError, EOFError, OSError) as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/v1/compare", response_model=CompareResponse, response_model_exclude_none=True)
def compare(request: CompareRequest):
    try:
        with app.state.inference_lock:
            return CompareResponse(results=compare_many(
                request.query_features.model_dump(),
                (item.model_dump() for item in request.candidates),
                request.method))
    except (ValueError, cv2.error) as exc:
        raise HTTPException(422, str(exc)) from exc
