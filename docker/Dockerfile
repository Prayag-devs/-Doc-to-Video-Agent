FROM mcr.microsoft.com/playwright/python:v1.65.3-noble

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app/backend

COPY backend/requirements.lock /app/backend/requirements.lock
RUN pip install --upgrade pip && pip install -r /app/backend/requirements.lock

COPY backend /app/backend
COPY evals /app/evals
COPY gemini_audio_pipeline /app/gemini_audio_pipeline

RUN pip install --no-deps -e /app/gemini_audio_pipeline -e /app/backend

EXPOSE 8000

CMD ["sh", "-c", "alembic upgrade head && uvicorn app.main:app --host 0.0.0.0 --port 8000"]
