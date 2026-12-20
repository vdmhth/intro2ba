# Streamlit review queue image (Hugging Face Spaces or Render). Set API_URL at runtime.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    DECISIONS_FILE=/tmp/analyst_decisions.csv

RUN useradd --create-home --uid 1000 app
WORKDIR /home/app/service

COPY app/dashboard/requirements.txt app/dashboard/requirements.txt
RUN pip install --no-cache-dir -r app/dashboard/requirements.txt

COPY app/dashboard app/dashboard
COPY reports/monitoring reports/monitoring
COPY tests/golden/golden_stream.parquet tests/golden/golden_stream.parquet

USER app
EXPOSE 7860
CMD ["sh", "-c", "streamlit run app/dashboard/app.py --server.port ${PORT:-7860} --server.address 0.0.0.0 --server.headless true --browser.gatherUsageStats false"]
