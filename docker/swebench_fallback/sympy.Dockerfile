FROM python:3.9-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends \
        bash ca-certificates coreutils git patch \
    && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir \
        pytest==7.2.2 attrs==22.2.0 iniconfig==2.0.0 packaging==23.0 pluggy==1.0.0 \
        exceptiongroup==1.1.3 tomli==2.0.1 mpmath==1.3.0

WORKDIR /testbed
ENV PYTHONPATH=/testbed/src:/testbed
COPY checkout.py /opt/repo-healer/checkout.py
ARG BASE_COMMIT
# The LaTeX parser in this historical checkout uses the ANTLR 4.7.2 runtime.
RUN if [ "$BASE_COMMIT" = "b4777fdcef467b7132c055f8ac2c9a5059e6a145" ]; then \
        python -m pip install --no-cache-dir antlr4-python3-runtime==4.7.2; \
    fi
RUN python /opt/repo-healer/checkout.py sympy/sympy "$BASE_COMMIT"
CMD ["/bin/bash"]
