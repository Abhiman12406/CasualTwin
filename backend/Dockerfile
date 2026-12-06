FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CAUSALTWIN_DUCKDB_PATH=/app/data/causaltwin_telemetry.duckdb \
    CAUSALTWIN_SQLITE_PATH=/app/data/causaltwin_meta.db

WORKDIR /app

# Create non-root user
RUN addgroup --system --gid 1001 appgroup \
    && adduser --system --uid 1001 --ingroup appgroup appuser

COPY pyproject.toml README.md ./
COPY causaltwin ./causaltwin
COPY backend ./backend

RUN pip install --upgrade pip \
    && pip install . \
    && mkdir -p /app/data/datasets \
    && chown -R appuser:appgroup /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3)" || exit 1

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
