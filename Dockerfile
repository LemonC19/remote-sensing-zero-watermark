FROM python:3.11-slim
WORKDIR /app
ENV OPENCV_IO_MAX_IMAGE_PIXELS=16777216 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY core_api.py stateless_core.py content_keypoints.py image_features.py feature_match.py batch_extract.py ./
RUN useradd --uid 10001 --create-home core
USER core
ARG VCS_REF=unknown
LABEL org.opencontainers.image.source="https://github.com/LemonC19/remote-sensing-zero-watermark" \
      org.opencontainers.image.revision=$VCS_REF
EXPOSE 8000
CMD ["uvicorn", "core_api:app", "--host", "0.0.0.0", "--port", "8000"]
