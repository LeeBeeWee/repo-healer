FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends \
        bash ca-certificates coreutils git patch \
    && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir \
        Werkzeug==2.3.7 Jinja2==3.1.2 itsdangerous==2.1.2 click==8.1.3 MarkupSafe==2.1.1 \
        asgiref==3.6.0 blinker==1.5 python-dotenv==1.0.0 \
        pytest==7.2.2 attrs==22.2.0 iniconfig==2.0.0 packaging==23.0 pluggy==1.0.0

WORKDIR /testbed
ENV PYTHONPATH=/testbed/src:/testbed
COPY checkout.py /opt/repo-healer/checkout.py
ARG BASE_COMMIT
RUN python /opt/repo-healer/checkout.py pallets/flask "$BASE_COMMIT"
CMD ["/bin/bash"]
