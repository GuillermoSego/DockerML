# Imagen base estable (bookworm en vez de trixie)
FROM python:3.11-slim-bookworm

# Variables de entorno básicas
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/src \
    APP_PORT=8000 \
    MODEL_PATH=/app/models/regression1.joblib

WORKDIR /app

# Instala dependencias de sistema mínimas
# (curl + certificados, estable y sin proxy cacheado)
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# Instala uv (gestor de dependencias)
RUN pip install --no-cache-dir uv

# Copia definición de dependencias y resuelve
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

# Copia código y modelo
COPY src ./src
COPY models ./models

# Crear usuario no root
RUN useradd --create-home --shell /bin/bash app \
 && chown -R app:app /app
USER app

EXPOSE 8000

# Ejecuta la app con uvicorn
CMD ["uv", "run", "uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]

