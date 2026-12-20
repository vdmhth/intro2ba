# Scoring API image. Works on Hugging Face Spaces (port 7860) and Render (sets $PORT).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MALLOC_ARENA_MAX=2 \
    PORT=7860

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces run containers as user 1000.
RUN useradd --create-home --uid 1000 app
WORKDIR /home/app/service

COPY app/api/requirements.txt app/api/requirements.txt
RUN pip install --no-cache-dir -r app/api/requirements.txt

COPY src/fraud src/fraud
COPY app/api app/api
COPY models/model.joblib models/model.json models/serving.json models/recipient_history.npz models/

USER app
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"7860\")}/health')"
CMD ["sh", "-c", "uvicorn app.api.main:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1"]
