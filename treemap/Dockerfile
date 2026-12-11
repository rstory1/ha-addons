ARG BUILD_FROM=ghcr.io/home-assistant/amd64-base-debian:bookworm
FROM ${BUILD_FROM}

# Debian (glibc) so opencv-python-headless / numpy manylinux wheels install; Alpine has no opencv wheel.
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-venv python3-pip libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir -r /tmp/requirements.txt
ENV PATH="/opt/venv/bin:${PATH}" PYTHONUNBUFFERED=1

COPY app/ /app/
COPY run.sh /run.sh
RUN chmod a+x /run.sh
WORKDIR /app
CMD ["/run.sh"]
