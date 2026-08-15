# Reviewed, reproducible execution image for untrusted Penrose extensions.
# The multi-architecture base manifest and every Python wheel are immutable.
FROM python:3.11.15-slim-bookworm@sha256:f5cf0344c9886ff24d34797578d5d7dd6e8911ae0fe5962bb55d0f89603ec361

ARG PENROSE_SANDBOX_DEFINITION_DIGEST
LABEL org.opencontainers.image.title="penrose-extension-sandbox" \
      org.penrose.sandbox.definition-digest="${PENROSE_SANDBOX_DEFINITION_DIGEST}"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONHASHSEED=0 \
    PYTHONNOUSERSITE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

COPY penrose/sandbox_image/requirements.lock /opt/penrose-sandbox/requirements.lock
RUN python -m pip install --no-cache-dir --require-hashes \
      -r /opt/penrose-sandbox/requirements.lock \
    && groupadd --gid 65532 sandbox \
    && useradd --uid 65532 --gid 65532 --no-create-home \
         --home-dir /nonexistent --shell /usr/sbin/nologin sandbox

COPY --chown=65532:65532 penrose /opt/penrose-sandbox/engine/penrose
COPY --chown=65532:65532 penrose/sandbox_image/runner.py /opt/penrose-sandbox/runner.py

USER 65532:65532
WORKDIR /nonexistent
ENTRYPOINT ["python", "-I", "/opt/penrose-sandbox/runner.py"]
