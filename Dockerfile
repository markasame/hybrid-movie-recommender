# Single image used by both services (api + ui) in docker-compose.yml.
# CPU-only: torch is pulled from the CPU wheel index to keep the image lean.
FROM python:3.11-slim

# libgomp1 is required by LightGBM and implicit (OpenMP).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu

COPY . .

EXPOSE 8000 8501

# Default command runs the API; docker-compose overrides per service.
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
