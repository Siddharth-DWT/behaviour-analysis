# NEXUS MCP server, hosted mode. Its own image because the MCP library needs a
# newer pydantic than the backend pins.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
COPY pyproject.toml ./
COPY nexus_mcp ./nexus_mcp
RUN pip install . && useradd --system --no-create-home nexus-mcp

USER nexus-mcp
# 0.0.0.0 is inside the container only; docker-compose publishes it on loopback.
ENV MCP_TRANSPORT=http MCP_HOST=0.0.0.0 MCP_PORT=8082
EXPOSE 8082

# The sign-in metadata is public, so this works without a token.
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8082/.well-known/oauth-protected-resource/mcp', timeout=4)"]

CMD ["nexus-mcp"]
