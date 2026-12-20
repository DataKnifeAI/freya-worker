#!/usr/bin/env bash
# Start a docker companion that polls FreyaDiffusionWorker.spec.image and
# recreates freya-local-worker via the host docker socket.
#
# Prefer systemd (scripts/install-worker-updater.sh) when the GPU host already
# has kubectl + docker. Use this when you want a container instead of a unit.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
FROM_CR="${FREYA_WORKER_CR:-freya-gpu}"
CR_NS="${FREYA_CR_NAMESPACE:-freya}"
NAME="${FREYA_WORKER_UPDATER_CONTAINER:-freya-worker-updater}"
WORKER="${FREYA_WORKER_CONTAINER:-freya-local-worker}"
INTERVAL="${FREYA_WORKER_WATCH_INTERVAL:-60}"
IMAGE="${FREYA_WORKER_UPDATER_IMAGE:-alpine/k8s:1.31.12}"
KUBE="${KUBECONFIG:-$HOME/.kube/config}"
CONFIG_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/freya"
NO_GPU=()

usage() {
  cat <<'EOF'
Usage: run-worker-updater.sh [options]

  --from-cr NAME      FreyaDiffusionWorker name (default: freya-gpu).
  --namespace NS      Namespace (default: freya).
  --interval SECONDS  Poll period (default: 60).
  --name NAME         Companion container name (default: freya-worker-updater).
  --no-gpu            Pass through when rolling the worker.
  -h, --help          Show this help.

Mounts: docker.sock, kubeconfig (read-only), ~/.config/freya (read-only), this repo.
Least privilege: kubeconfig needs get on FreyaDiffusionWorker only.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --from-cr) FROM_CR="${2:-freya-gpu}"; shift 2 ;;
    --namespace) CR_NS="${2:-}"; shift 2 ;;
    --interval) INTERVAL="${2:-60}"; shift 2 ;;
    --name) NAME="${2:-}"; shift 2 ;;
    --no-gpu) NO_GPU=(--no-gpu); shift ;;
    -h|--help) usage; exit 0 ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ ! -f "$KUBE" ]]; then
  echo "error: kubeconfig not found at $KUBE" >&2
  exit 1
fi
if ! docker info >/dev/null 2>&1; then
  echo "error: docker not usable" >&2
  exit 1
fi

if docker inspect "$NAME" >/dev/null 2>&1; then
  echo "Removing existing container $NAME"
  docker rm -f "$NAME" >/dev/null
fi

ARGS=(
  run -d --name "$NAME"
  --restart unless-stopped
  -v /var/run/docker.sock:/var/run/docker.sock
  -v "$KUBE:/root/.kube/config:ro"
  -v "$ROOT:/src:ro"
  -e KUBECONFIG=/root/.kube/config
  -e FREYA_WORKER_CONTAINER="$WORKER"
  -e FREYA_CR_NAMESPACE="$CR_NS"
  -e FREYA_WORKER_WATCH_INTERVAL="$INTERVAL"
)
if [[ ! -d "$CONFIG_DIR" ]]; then
  echo "error: $CONFIG_DIR missing (run setup-local-worker.sh first)" >&2
  exit 1
fi
ARGS+=(-v "$CONFIG_DIR:/root/.config/freya:ro")

WATCH_CMD=(/src/scripts/watch-local-worker.sh --from-cr "$FROM_CR" --namespace "$CR_NS" --name "$WORKER" --interval "$INTERVAL")
if [[ ${#NO_GPU[@]} -gt 0 ]]; then
  WATCH_CMD+=(--no-gpu)
fi

echo "Starting $NAME (image=$IMAGE) watching $FROM_CR…"
docker "${ARGS[@]}" "$IMAGE" sh -c \
  'need=0
   command -v docker >/dev/null || need=1
   command -v python3 >/dev/null || need=1
   command -v bash >/dev/null || need=1
   [ "$need" -eq 0 ] || apk add --no-cache docker-cli python3 bash >/dev/null
   exec "$@"' \
  watch-local-worker "${WATCH_CMD[@]}"
echo "Logs: docker logs -f $NAME"
