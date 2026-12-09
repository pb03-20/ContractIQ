FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/.hf

RUN useradd --create-home --uid 1000 app
WORKDIR /app

COPY pyproject.toml README.md ./
COPY contractiq ./contractiq
COPY configs ./configs
COPY eval ./eval
# CPU-only PyTorch wheels keep the image much smaller.
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu ".[ml,hf-api,postgres]" \
    && mkdir -p /app/data /app/.hf && chown -R app /app/data /app/.hf

USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1
CMD ["uvicorn", "contractiq.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
