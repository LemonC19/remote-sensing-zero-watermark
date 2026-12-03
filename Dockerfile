FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements-service.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch>=2.8,<3' \
    && pip install --no-cache-dir -r requirements-service.txt
COPY core_api.py stateless_core.py watermark_core.py archive_replay.py ./
COPY round2.py round2_pipeline.py run.py train_sdae.py watermark.py ./
RUN useradd --uid 10001 --create-home core
USER core
EXPOSE 8000
CMD ["uvicorn", "core_api:app", "--host", "0.0.0.0", "--port", "8000"]
