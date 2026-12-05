# Imagen reproducible del modelo final del Reto 2 (forma x nivel + anti-julio).
# Se construye desde la RAÍZ del repositorio:  docker compose -f docker/docker-compose.yml up --build
FROM python:3.12.15-slim-bookworm

# LightGBM necesita OpenMP (libgomp1) en Linux.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Versiones fijas. Solo ruedas binarias: si alguna no existe para Linux, la construcción falla en vez de compilar algo distinto.
COPY requirements.txt .
RUN pip install --only-binary=:all: -r requirements.txt

COPY src/Modelo_Reto_2_final.py src/verificar.py submissions/referencia_sha256.txt docker/correr.sh ./
# Si correr.sh quedó con fin de línea CRLF (Windows), se corrige aquí.
RUN sed -i 's/\r$//' correr.sh \
 && chmod 755 correr.sh \
 && useradd --create-home --uid 1000 analista

# No corre como administrador.
USER analista

# Los datos de Kaggle NO van dentro de la imagen: se montan en /trabajo/data (solo lectura).
WORKDIR /trabajo
ENTRYPOINT ["/app/correr.sh"]
