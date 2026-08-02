FROM python:3.11-slim

# System dependencies — only what's strictly needed
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first (layer-cached unless requirements change)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project
COPY . .

# Ensure outputs directory exists at build time
RUN mkdir -p outputs

EXPOSE 8000 8501

# Health check using the FastAPI /health endpoint
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["bash", "-c", \
     "uvicorn api.main:app --host 0.0.0.0 --port 8000 & \
      streamlit run dashboard/app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true"]
