FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Optional deep-matcher layer: docker build --build-arg INSTALL_ML=1 .
ARG INSTALL_ML=0
ARG REQUIREMENTS=requirements.txt

COPY ${REQUIREMENTS} ./requirements.txt
RUN pip install -r requirements.txt \
 && test "$INSTALL_ML" = "1" && pip install -r requirements-ml.txt || true \
 && test "$INSTALL_ML" = "1" && cp requirements-ml.txt /requirements-ml.txt || true

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install -e .

EXPOSE 8000
CMD ["uvicorn", "entity_resolution.api:app", "--host", "0.0.0.0", "--port", "8000"]
