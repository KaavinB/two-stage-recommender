# Serving image: FastAPI + the exported bundle in artifacts/serving.
# Build from the repository root: docker build -f serving/Dockerfile -t recommender-serving .
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# OpenMP runtime used by the XGBoost and FAISS wheels.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-serving.txt .
RUN pip install --no-cache-dir -r requirements-serving.txt

# Every package serving imports at runtime. evaluation holds the PyArrow snapshot loaders,
# metrics and top_up that retrieval.export, ranking.candidates and serving import; pipelines
# is Spark-only and stays out.
COPY common/ common/
COPY evaluation/ evaluation/
COPY retrieval/ retrieval/
COPY ranking/ ranking/
COPY serving/ serving/
COPY artifacts/serving/ artifacts/serving/
# The "Next Week's Bag" site served at GET /: pages, game rounds, charts and fonts.
COPY docs/ docs/

ENV SERVING_BUNDLE_DIR=/app/artifacts/serving

EXPOSE 8000

CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
