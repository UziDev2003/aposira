# APOSIRA forecasting service image.
#
# Build from integrations/runpod-vision so `apocore` can be installed alongside the
# service:
#
#   docker build -f services/forecasting/Dockerfile -t aposira-forecasting .
#
# LightGBM and Prophet use CPU inference in this image.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /srv

RUN apt-get update \
        && apt-get install -y --no-install-recommends curl build-essential libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY apocore/requirements.txt /tmp/apocore-requirements.txt
COPY services/forecasting/requirements.txt /tmp/service-requirements.txt

RUN pip install --upgrade pip \
    && pip install -r /tmp/apocore-requirements.txt -r /tmp/service-requirements.txt \
    && pip install "lightgbm>=4,<5" "prophet>=1.1,<2" "scikit-learn>=1.3" "joblib>=1.3" "hijri-converter>=2.3,<3"

COPY apocore /srv/apocore
RUN pip install --no-deps /srv/apocore
COPY services/forecasting /srv/forecasting

RUN useradd --create-home --uid 10001 aposira \
    && chown -R aposira:aposira /srv
USER aposira

WORKDIR /srv/forecasting
ENV PYTHONPATH=/srv/forecasting:/srv PORT=8000

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
    CMD curl -fsS "http://127.0.0.1:${PORT}/ready" || exit 1

CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port \"$PORT\" --proxy-headers"]
