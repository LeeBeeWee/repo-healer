FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    ripgrep \
    patch \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir pytest pytest-timeout

RUN useradd --create-home --shell /bin/bash sandbox
WORKDIR /workspace
RUN chown sandbox:sandbox /workspace
USER sandbox

CMD ["/bin/bash"]
