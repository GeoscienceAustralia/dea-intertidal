# Base image with:
# - Ubuntu 24.04
# - Python 3.12.3
# - GDAL 3.12.4
FROM ghcr.io/osgeo/gdal:ubuntu-small-3.12.4

ENV DEBIAN_FRONTEND=noninteractive \
    LC_ALL=C.UTF-8 \
    LANG=C.UTF-8

# Install system dependencies and remove the compromised
# emSign ECC Root CA - G3 certificate from the system trust store.
# Upgrade first, as the base image predates Ubuntu security fixes.
RUN apt-get update && \
    apt-get upgrade -y && \
    apt-get install -y --no-install-recommends \
      curl \
      ca-certificates \
      build-essential \
      libpq-dev \
      python3-dev \
      git && \
    if grep -q '^mozilla/emSign_ECC_Root_CA_-_G3.crt$' /etc/ca-certificates.conf; then \
      sed -i \
        's|^mozilla/emSign_ECC_Root_CA_-_G3.crt$|!mozilla/emSign_ECC_Root_CA_-_G3.crt|' \
        /etc/ca-certificates.conf; \
    fi && \
    update-ca-certificates --fresh && \
    ! grep -Ril "emSign ECC Root CA - G3" \
      /etc/ssl/certs \
      /usr/local/share/ca-certificates \
      2>/dev/null && \
    rm -rf /var/lib/apt/lists/*

# eMudhra/emSign CA compromise remediation.
ARG UV_VERSION=0.13.13

# Download and install the approved uv version.
ADD https://astral.sh/uv/${UV_VERSION}/install.sh /uv-installer.sh
RUN sh /uv-installer.sh && \
    rm /uv-installer.sh

ENV PATH="/root/.local/bin:$PATH"

# Copy project files into image.
ADD . /app
WORKDIR /app

# Sync exactly from uv.lock. --no-cache keeps downloaded sdists out of the
# image; their bundled files (e.g. psycopg2's doc/requirements.txt) get
# flagged by image scanners.
RUN uv sync --locked --extra datacube --no-cache

# Make the uv virtual environment accessible.
ENV PATH="/app/.venv/bin:$PATH"

# Verify installation.
RUN uv pip check && \
    dea-intertidal --help
