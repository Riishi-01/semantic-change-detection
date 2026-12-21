FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

# The assistant only needs the lightweight web/LLM stack (not torch/rasterio).
RUN pip install --no-cache-dir fastapi "uvicorn[standard]" httpx

COPY src/ai_assistant /app/src/ai_assistant

EXPOSE 8000

CMD ["sh", "-c", "uvicorn ai_assistant.server:app --host 0.0.0.0 --port ${PORT:-8000}"]
