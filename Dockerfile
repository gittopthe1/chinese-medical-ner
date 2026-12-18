FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    OMP_NUM_THREADS=4

WORKDIR /app

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY app ./app
COPY src ./src
COPY knowledge ./knowledge
COPY configs ./configs
COPY examples ./examples
COPY evaluation ./evaluation

RUN python -m src.rag_index --source-dir knowledge --output outputs/rag_index.joblib --lexical-only

EXPOSE 8000 7860

CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
