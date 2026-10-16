# DeepShield — production container image
#
# Builds the Flask API (and optionally the Streamlit dashboard, run as a
# separate service by docker-compose.yml using this same image).

FROM python:3.11-slim

# PYTHONUNBUFFERED: logs show up in `docker compose logs` immediately.
# HOST=0.0.0.0: inside the container the app must listen on all interfaces
# so the published port works. Debug mode stays OFF (FLASK_DEBUG defaults
# to false) -- never enable it in a container.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HOST=0.0.0.0 \
    PORT=5000

WORKDIR /app

# System dependencies needed by matplotlib / tensorflow at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# .dockerignore keeps .env, credentials/, the dataset, venv/ etc. out of the image.
COPY . .

# Directories mounted as persistent volumes in docker-compose.yml. Created
# here too so `docker run` without compose still works out of the box.
RUN mkdir -p models outputs logs database datasets/CIC-IDS-2017 credentials

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:5000/health || exit 1

CMD ["python", "app.py"]
