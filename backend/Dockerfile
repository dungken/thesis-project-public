# Backend Dockerfile — Render-compatible
# Build: docker build -t cv-assistant-backend backend/
# Run:   docker run -p 5002:5002 --env-file .env cv-assistant-backend

FROM python:3.12-slim

# System deps cho psycopg2 + pdf/docx parsing
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc \
        libpq-dev \
        poppler-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install deps first (cache layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy backend code
COPY . .

# Render sets $PORT dynamically. Default to 5002 for local.
ENV PORT=5002
EXPOSE 5002

# Use shell form so $PORT expands properly on Render
CMD uvicorn main:app --host 0.0.0.0 --port ${PORT}
