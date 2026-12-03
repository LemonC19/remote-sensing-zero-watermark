FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements-service.txt ./
RUN pip install --no-cache-dir -r requirements-service.txt
ARG INCLUDE_SSCD=false
RUN if [ "$INCLUDE_SSCD" = "true" ]; then \
      pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0'; \
    fi
COPY core_api.py stateless_core.py watermark_core.py archive_replay.py content_keypoints.py ./
COPY image_features.py sscd.py watermark.py ./
RUN useradd --uid 10001 --create-home core
USER core
ARG VCS_REF=unknown
LABEL org.opencontainers.image.source="https://github.com/LemonC19/remote-sensing-zero-watermark" \
      org.opencontainers.image.revision=$VCS_REF
EXPOSE 8000
CMD ["uvicorn", "core_api:app", "--host", "0.0.0.0", "--port", "8000"]
