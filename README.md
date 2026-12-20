# Freya Worker

![Freya Worker](docs/hero.jpg)

**Freya diffusion worker** — the GPU-side HTTP facade for [DataKnifeAI](https://dataknife.ai) Freya. Serves OpenAI-shaped image/GIF generation, checkpoint + LoRA install jobs, and inventory for Studio sessions. This repo builds Harbor image **`library/freya-diffusion-worker`**.

Called by **[freya-api](https://github.com/DataKnifeAI/freya-api)** (`FREYA_DIFFUSION_WORKER_URL`). Meta compose/pins, stack docs, and the channel/compat scaffold live in [freya-web](https://github.com/DataKnifeAI/freya-web) (`deploy/compose/`, `docs/stack/`, `channels/`).

## What it is

- Rust `freya-worker` binary on `:8091` — auth-gated `/v1/*`, open `/health`
- Optional Diffusers/CUDA engine sidecar on `:8092` (`FREYA_ENGINE_URL`) for real GPU generate
- Without an engine URL, generate returns a **stub PNG** (CI / wiring)
- Models tree under `FREYA_MODELS_DIR` (`loras/`, `checkpoints/`); weights load on demand and unload after generate unless `FREYA_ENGINE_KEEP_LOADED=1`

## API contract (freya-api ↔ worker)

freya-api talks to this worker over HTTP. Bearer auth when `FREYA_WORKER_TOKEN` is set (same secret on API).

| Method | Path | Role |
|--------|------|------|
| `GET` | `/health` | Liveness (no auth) |
| `GET` | `/v1/stats` | Inventory + engine/VRAM hints |
| `GET`/`PUT` | `/v1/base-model` | Active checkpoint / HF id |
| `GET` | `/v1/loras`, `/v1/checkpoints`, `/v1/embeddings`, `/v1/vae` | Asset lists |
| `POST` | `/v1/images/generations` | Still generate (OpenAI-ish JSON) |
| `POST` | `/v1/videos/generations` | Local multi-frame GIF (`format=gif`) |
| `POST` | `/v1/assets/install` | Sync install (operator / legacy) |
| `GET`/`POST` | `/v1/assets/jobs` | Async install queue |
| `POST` | `/v1/assets/jobs/clear` | Clear finished jobs |
| `GET`/`POST` | `/v1/assets/jobs/{id}` / `…/cancel` | Job status / cancel |
| `DELETE` | `/v1/assets` | Remove asset under models dir |

Compat: treat as **api ^0.1 ↔ worker ^0.1** until the FOO-48 channel matrix is published from [freya-web `channels/`](https://github.com/DataKnifeAI/freya-web/tree/main/channels). Pin via `FreyaDiffusionWorker.spec.image` or [Compose](https://github.com/DataKnifeAI/freya-web/tree/main/deploy/compose) `FREYA_WORKER_IMAGE`.

Sister components: [freya-api](https://github.com/DataKnifeAI/freya-api), [freya-web](https://github.com/DataKnifeAI/freya-web), [freya-mcp](https://github.com/DataKnifeAI/freya-mcp), [freya-operator](https://github.com/DataKnifeAI/freya-operator).

## Quick start (binary, stub generate)

```bash
cp .env.example .env   # optional
cargo build --release
mkdir -p data/models/loras data/models/checkpoints
./target/release/freya-worker --port 8091 --models-dir ./data/models
# curl -sS http://127.0.0.1:8091/health
```

## Docker / Harbor

**GPU image** (Diffusers + CUDA — production worker hosts):

```bash
docker build -t freya-diffusion-worker:local .
./scripts/run-local-worker.sh
# or:
# docker run --rm --gpus all -p 8091:8091 \
#   -e FREYA_WORKER_TOKEN=… \
#   -v "$FREYA_MODELS_DIR:/models" \
#   freya-diffusion-worker:local
```

**Stub image** (no GPU, for CI/wiring):

```bash
docker build -f Dockerfile.stub -t freya-diffusion-worker:stub .
```

Published image name: **`library/freya-diffusion-worker`** (Harbor). Operator / [freya-web Compose](https://github.com/DataKnifeAI/freya-web/tree/main/deploy/compose) pin the tag; this repo does not own cluster manifests.

## Layout

| Path | Purpose |
|------|---------|
| `src/` | Rust HTTP worker |
| `deploy/worker/engine/` | Diffusers FastAPI engine (`server.py`) |
| `deploy/worker/entrypoint.sh` | Starts engine then worker |
| `Dockerfile` | GPU Harbor image |
| `Dockerfile.stub` | Distroless stub binary only |
| `scripts/` | Local GPU host setup / update / image-watch helpers |

## External GPU host image rolls

GitLab `deploy` patches `FreyaDiffusionWorker.spec.image`. In-cluster workers roll via the operator. **External** workers (`placement: external`) keep the Docker container on the GPU host — Studio cannot restart that URL.

`setup-local-worker.sh` installs that systemd unit by default (`--no-watch` to skip). Studio `curl | bash` fetches companion scripts only over **https** `--api-url` (the UI origin) into `~/.config/freya/scripts`.

One-shot:

```bash
./scripts/update-local-worker.sh --from-cr freya-gpu --namespace freya
```

Standalone reinstall:

```bash
./scripts/install-worker-updater.sh --from-cr freya-gpu   # systemd --user
```

Kubeconfig on the GPU host needs **get** on `FreyaDiffusionWorker` only. Token still comes from `~/.config/freya/local-worker.env`.

## Guidelines

Freya is a tool: you supply keys and hardware, and you are liable for prompts and outputs. Third-party terms (Civitai, Hugging Face, model licenses) still apply.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
