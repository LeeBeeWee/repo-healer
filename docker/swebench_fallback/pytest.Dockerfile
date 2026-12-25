FROM python:3.9-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends \
        bash ca-certificates coreutils git patch \
    && rm -rf /var/lib/apt/lists/*
# Exercise pytest directly from the checkout, including subprocess tests using the CLI.
RUN python -m pip install --no-cache-dir \
        setuptools==65.5.1 atomicwrites==1.4.1 attrs==23.1.0 iniconfig==2.0.0 \
        more-itertools==10.1.0 packaging==23.1 pluggy==0.13.1 py==1.11.0 \
        importlib-metadata==4.13.0 zipp==3.17.0 toml==0.10.2 tomli==2.0.1 \
        wcwidth==0.2.6 mock==4.0.3 \
    && printf '%s\n' '#!/bin/sh' 'exec python -m pytest "$@"' > /usr/local/bin/pytest \
    && chmod 755 /usr/local/bin/pytest \
    && ln -s pytest /usr/local/bin/py.test

WORKDIR /testbed
ENV PYTHONPATH=/testbed/src:/testbed
COPY checkout.py /opt/repo-healer/checkout.py
ARG BASE_COMMIT
ARG PYTEST_SERIES
RUN python /opt/repo-healer/checkout.py pytest-dev/pytest "$BASE_COMMIT" "$PYTEST_SERIES"
CMD ["/bin/bash"]
