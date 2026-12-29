# GPU diffusion worker: freya-worker HTTP facade + Diffusers/CUDA engine.
# Build: docker build -t freya-diffusion-worker:local .
# Run:   ./scripts/run-local-worker.sh
#
# Stub-only (no GPU) is Dockerfile.stub for CI/wiring.
# cargo-chef on the Rust builder; pytorch/pip stages unchanged.
# Do NOT copy rust-toolchain.toml into these stages: that file asks for
# channel=stable + rustfmt/clippy, which would rustup-download away from the
# pinned image toolchain on every planner rebuild (any src change).
# Do NOT add a `# syntax=docker/dockerfile:…` line (GitLab rootless buildkit).

FROM rust:1.89-bookworm AS chef
WORKDIR /src
RUN cargo install cargo-chef --locked --version 0.1.72

FROM chef AS planner
COPY Cargo.toml Cargo.lock ./
COPY src ./src
RUN cargo chef prepare --recipe-path recipe.json

FROM chef AS builder
COPY --from=planner /src/recipe.json recipe.json
RUN cargo chef cook --release --recipe-path recipe.json
COPY Cargo.toml Cargo.lock ./
COPY src ./src
RUN cargo build --release

# PyTorch CUDA runtime — torch is preinstalled; we add Diffusers + FastAPI.
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

USER root
ENV DEBIAN_FRONTEND=noninteractive \
    FREYA_MODELS_DIR=/models \
    FREYA_WORKER_PORT=8091 \
    FREYA_ENGINE_HOST=127.0.0.1 \
    FREYA_ENGINE_PORT=8092 \
    FREYA_ENGINE_URL=http://127.0.0.1:8092 \
    FREYA_ENGINE_KEEP_LOADED=0 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models/.hf-cache

RUN apt-get update && apt-get install -y --no-install-recommends \
      curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY deploy/worker/engine/requirements.txt /opt/freya/engine/requirements.txt
RUN pip install --no-cache-dir -r /opt/freya/engine/requirements.txt

COPY deploy/worker/engine/server.py /opt/freya/engine/server.py
COPY deploy/worker/engine/arch.py /opt/freya/engine/arch.py
COPY deploy/worker/engine/vae_path.py /opt/freya/engine/vae_path.py
COPY deploy/worker/engine/adetailer.py /opt/freya/engine/adetailer.py
COPY deploy/worker/entrypoint.sh /opt/freya/entrypoint.sh
RUN chmod +x /opt/freya/entrypoint.sh

COPY --from=builder /src/target/release/freya-worker /usr/local/bin/freya-worker

WORKDIR /models
EXPOSE 8091
HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 \
  CMD curl -sf http://127.0.0.1:8091/health || exit 1

ENTRYPOINT ["/opt/freya/entrypoint.sh"]
CMD ["--port", "8091", "--models-dir", "/models"]
