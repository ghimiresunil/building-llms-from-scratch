# syntax=docker/dockerfile:1
#
# An image for training and for running the test suite on a real GPU, built with uv.
#
#   docker build -t blfs .
#   docker run --rm --gpus all blfs                      # default CMD: the test suite
#   docker run --rm --gpus all -v "$PWD/data:/app/data" -v "$PWD/models:/app/models" \
#       blfs python scripts/train_transformer.py --preset small
#
# By default the image installs exactly what uv.lock pins: torch from PyPI, whose Linux wheels
# bundle CUDA 13 (the host needs NVIDIA driver 580 or newer and nvidia-container-toolkit).
# For an older driver, or a CPU-only image, pick another PyTorch wheel index:
#
#   docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu126 -t blfs:cu126 .
#   docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu   -t blfs:cpu .
#
# With TORCH_INDEX set, every other package still comes from uv.lock; only torch and its CUDA
# libraries are swapped, so the run commands use `--no-sync` (see docs/howto/hardware.md).

ARG PYTHON_VERSION=3.12
FROM ghcr.io/astral-sh/uv:python${PYTHON_VERSION}-bookworm-slim

ARG TORCH_INDEX=""

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    SHAPE_CHECKS=1

WORKDIR /app

# Dependency layer, cached separately from the source: it is rebuilt only when
# pyproject.toml or uv.lock change.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    if [ -z "$TORCH_INDEX" ]; then \
        uv sync --frozen --no-install-project --extra train; \
    else \
        uv venv "$VIRTUAL_ENV" \
        && uv pip install torch --index-url "$TORCH_INDEX" \
        && uv export --frozen --no-hashes --no-emit-project --extra train --group dev \
            | grep -vE '^(torch|triton|nvidia-|cuda-)' > /tmp/requirements.txt \
        && uv pip install -r /tmp/requirements.txt; \
    fi

COPY . .

# The project itself (an editable install of config/, data_loader/ and src/).
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ -z "$TORCH_INDEX" ]; then \
        uv sync --frozen --extra train; \
    else \
        uv pip install --no-deps -e .; \
    fi

# Any arguments override this, e.g. `docker run blfs ruff check .`.
CMD ["pytest", "-q"]
