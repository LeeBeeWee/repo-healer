FROM python:3.9-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends \
        bash ca-certificates coreutils git patch \
    && rm -rf /var/lib/apt/lists/*
# The selected Requests 1.1 tree vendors its HTTP and encoding dependencies.
RUN python -m pip install --no-cache-dir \
        pytest==7.2.2 attrs==22.2.0 iniconfig==2.0.0 packaging==23.0 pluggy==1.0.0 \
        exceptiongroup==1.1.3 tomli==2.0.1

WORKDIR /testbed
ENV PYTHONPATH=/testbed/src:/testbed
COPY checkout.py /opt/repo-healer/checkout.py
ARG BASE_COMMIT
RUN python /opt/repo-healer/checkout.py psf/requests "$BASE_COMMIT"
CMD ["/bin/bash"]
