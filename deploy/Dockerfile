# Immagine del Forecast Zoo: solo cio' che serve a previsioni, registro e pubblicazione
# (niente Streamlit, niente TensorFlow). Si costruisce dalla radice del repository:
#   docker compose -f deploy/docker-compose.yml build
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    TZ=Europe/Rome \
    HOME=/tmp

RUN apt-get update && apt-get install -y --no-install-recommends tzdata \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY deploy/requirements.txt /app/deploy/requirements.txt
RUN pip install --root-user-action=ignore -r /app/deploy/requirements.txt

COPY fantarepo /app/fantarepo

CMD ["python", "-m", "fantarepo.zoo", "servizio"]
