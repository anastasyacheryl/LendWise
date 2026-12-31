# Build from the project folder: docker compose -f docker-compose.yml -f docker-compose.build.yml build
FROM python:3.13-slim

# LightGBM needs the OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app/backend

COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# A new volume takes over the owner of /data/reports, so the app can write to it without root.
RUN useradd --create-home --uid 10001 lendwise && mkdir -p /data/reports && chown lendwise /data/reports
ENV REPORT_DIR=/data/reports

COPY models /app/models
# The prebuilt policy index. Chroma opens its SQLite file for writing, so the app user owns it.
COPY --chown=lendwise backend/storage/chroma storage/chroma
COPY backend/app app

USER lendwise
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=60s --retries=5 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
