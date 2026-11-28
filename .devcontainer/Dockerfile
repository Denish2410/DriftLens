# GitHub Codespaces / Dev Container image for DriftLens (CPU only).
FROM mcr.microsoft.com/devcontainers/python:1-3.12-bookworm

# The base image ships a Yarn apt source whose signing key fails; drop it so apt-get works.
RUN rm -f /etc/apt/sources.list.d/yarn.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 postgresql-client redis-tools \
 && rm -rf /var/lib/apt/lists/*
