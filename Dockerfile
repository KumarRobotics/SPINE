# SPINE (ICRA 2025): LLM-enabled semantic planner. Core Python package, no ROS, no OpenAI account.
#
# Default image: checks of the validator, graph simulator and frontier search (no LLM, no GPU, seconds)
#   docker build -t spine:demo .
#   docker run --rm --network none spine:demo
#   docker run --rm --network none -e DEMO_PATCH=1 spine:demo   # with docker/suggested_fixes.patch
#
# Optional image: the same checks, then one mission with a small local LLM standing in for GPT-4.
# The second command downloads that LLM (4.7 GB) once:
#   docker build --target llm -t spine:llm .
#   mkdir -p models
#   docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/models:/models" -e DEMO_PULL=1 spine:llm
#   docker run --rm --network none --gpus all --user "$(id -u):$(id -g)" \
#     -v "$PWD/models:/models" spine:llm
#
# Not included: the ROS node, which needs the Jackal autonomy stack (move_base, tracker, VLM).
FROM python:3.10-slim-bookworm AS base

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# "patch" is only used by DEMO_PATCH=1.
RUN apt-get update && apt-get install -y --no-install-recommends patch \
    && rm -rf /var/lib/apt/lists/*

# The repository lists no dependencies (setup.py: "todo add deps"); versions of September 2024.
RUN python3 -m pip install \
        "numpy==1.26.4" "scipy==1.13.1" "networkx==3.3" \
        "opencv-python-headless==4.10.0.84" "openai==1.47.0" "httpx==0.27.2"

# src/spine has no __init__.py, so setup.py's find_packages() finds nothing: use PYTHONPATH.
ENV HOME=/tmp \
    SPINE_ROOT=/opt/spine \
    PYTHONPATH=/opt/spine/src

COPY . /opt/spine
RUN useradd -m spine

WORKDIR /opt/spine
USER spine
CMD ["bash", "/opt/spine/docker/run_demo.sh"]


FROM ollama/ollama:0.13.5 AS ollama

FROM base AS llm
USER root
COPY --from=ollama /usr/bin/ollama /usr/bin/ollama
COPY --from=ollama /usr/lib/ollama /usr/lib/ollama
ENV OLLAMA_MODELS=/models \
    OLLAMA_HOST=127.0.0.1:11434 \
    OLLAMA_CONTEXT_LENGTH=16384 \
    DEMO_STAGES=all
RUN mkdir -p /models && chmod 777 /models
USER spine


# Last stage: what a plain "docker build ." gives.
FROM base AS offline
