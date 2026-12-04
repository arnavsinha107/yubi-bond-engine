FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CARGO_HOME=/usr/local/cargo \
    RUSTUP_HOME=/usr/local/rustup \
    PATH="/usr/local/cargo/bin:${PATH}" \
    UV_LINK_MODE=copy

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

# Install pinned stable Rust toolchain
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain 1.85.0 --profile minimal

# Install pinned uv binary
COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /uvx /bin/

WORKDIR /app

# Copy manifests & lockfiles first for cached reproducible build
COPY pyproject.toml uv.lock Cargo.toml Cargo.lock Makefile .python-version ./
COPY src ./src
COPY tests ./tests
COPY data ./data

RUN uv sync --frozen --no-install-project && uv sync --frozen

CMD ["uv", "run", "--frozen", "bond-engine", "run-all"]
