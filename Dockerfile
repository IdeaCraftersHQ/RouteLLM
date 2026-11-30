# The RouteLLM server: an OpenAI-compatible router, one process per container.
#
# Build:  docker build -t routellm .
# Run:    docker run -p 127.0.0.1:6060:6060 \
#           -v "$PWD/config.yaml:/etc/routellm/config.yaml:ro" routellm
#
# The config is read from /etc/routellm/config.yaml, the system layer: the
# only layer whose governance keys are honoured. See docs/deploy.md.
#
# EXTRAS picks the package extras. The default runs the `random` router and
# threshold routing over config tiers; the model-backed routers (`mf`,
# `bert`, `causal_llm`, `sw_ranking`) need `ml` as well:
#   docker build --build-arg EXTRAS=serve,ml \
#     --build-arg PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu \
#     -t routellm:ml .

FROM python:3.12-slim AS build
WORKDIR /src
COPY pyproject.toml README.md ./
COPY routellm ./routellm
RUN pip wheel --no-cache-dir --no-deps --wheel-dir /wheels .

FROM python:3.12-slim
ARG EXTRAS=serve
ARG PIP_EXTRA_INDEX_URL
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN --mount=type=bind,from=build,source=/wheels,target=/wheels \
    pip install --no-cache-dir "$(ls /wheels/routellm-*.whl)[${EXTRAS}]"

RUN useradd --create-home --home-dir /home/routellm --uid 10001 routellm \
    && mkdir -p /etc/routellm
USER routellm
WORKDIR /home/routellm

EXPOSE 6060
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:6060/health', timeout=4)"]

# 0.0.0.0 so the published port reaches the server. Without an `auth:`
# section the server logs a warning at startup: anyone who can reach the
# port can use it. Publish on loopback, or configure `auth:`.
ENTRYPOINT ["python", "-m", "routellm.openai_server", "--host", "0.0.0.0", "--port", "6060"]
CMD ["--routers", "random"]
