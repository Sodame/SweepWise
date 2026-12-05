# syntax=docker/dockerfile:1

# --- Frontend: build the React app once; only the static files reach the final image.
FROM node:22-slim AS frontend
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# --- Application: FastAPI backend serving the built frontend on one port.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1
WORKDIR /app

# CPU-only PyTorch (for the optional reranker) keeps the image far smaller than the CUDA build.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt ./
RUN pip install -r requirements.txt

COPY . .
COPY --from=frontend /frontend/dist frontend/dist

# Run as an unprivileged user. The writable folders become Docker volumes;
# on first start each volume is seeded from the image (e.g. the bundled knowledge documents).
RUN useradd --create-home --uid 10001 sweepwise \
    && mkdir -p storage chroma_db logs \
    && chown -R sweepwise:sweepwise storage chroma_db logs data \
    && chmod +x docker/entrypoint.sh
USER sweepwise

EXPOSE 8000
# The first start builds both indexes before the server starts (about 3 minutes),
# so failed checks are ignored for the first 10 minutes.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10m --start-interval=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"
ENTRYPOINT ["docker/entrypoint.sh"]
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
