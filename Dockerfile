FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 \
    AEGIS_OFFLINE_FALLBACK=true \
    PORT=8080

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
RUN pip install --no-cache-dir \
    numpy pydantic opencv-python-headless pyproj shapely networkx \
    fastapi uvicorn google-genai

COPY . .

# Pre-generate sample mission outputs so the container boots with a preloaded demo
RUN python run_pipeline.py

EXPOSE 8080
CMD ["uvicorn", "viz.app:app", "--host", "0.0.0.0", "--port", "8080"]
