FROM python:3.10-slim

ARG APP_UID=1000
ARG APP_GID=1000

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CHAT_DATA_DIR=/app/data \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl

COPY requirements.lock ./
RUN python -m venv .venv \
    && .venv/bin/python -m pip install --no-cache-dir -r requirements.lock \
    && cksum < requirements.lock | awk '{ print $1 ":" $2 }' > .venv/.requirements-checksum

COPY --chown=${APP_UID}:${APP_GID} . .
RUN mkdir -p /app/data && chown "${APP_UID}:${APP_GID}" /app/data

USER ${APP_UID}:${APP_GID}

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl --fail --silent http://127.0.0.1:8000/health || exit 1

CMD ["sh", "./run.sh"]
