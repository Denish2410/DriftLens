# GitHub Codespaces / Dev Container image for DriftLens (CPU only).
FROM mcr.microsoft.com/devcontainers/python:1-3.12-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 postgresql-client redis-tools \
 && rm -rf /var/lib/apt/lists/*
