#!/usr/bin/env bash
# Install a systemd user unit that watches FreyaDiffusionWorker.spec.image
# and rolls freya-local-worker. Uses host docker + kubectl (no extra image).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
FROM_CR="${FREYA_WORKER_CR:-freya-gpu}"
CR_NS="${FREYA_CR_NAMESPACE:-freya}"
INTERVAL="${FREYA_WORKER_WATCH_INTERVAL:-60}"
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
UNIT="$UNIT_DIR/freya-worker-updater.service"

usage() {
  cat <<'EOF'
Usage: install-worker-updater.sh [options]

  --from-cr NAME      FreyaDiffusionWorker name (default: freya-gpu).
  --namespace NS      Namespace (default: freya).
  --interval SECONDS  Poll period (default: 60).
  --uninstall         Stop and remove the user unit.
  -h, --help          Show this help.

Requires: systemctl --user, docker, kubectl, python3.
Kubeconfig must be able to get FreyaDiffusionWorker (get only).
EOF
}

UNINSTALL=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --from-cr) FROM_CR="${2:-freya-gpu}"; shift 2 ;;
    --namespace) CR_NS="${2:-}"; shift 2 ;;
    --interval) INTERVAL="${2:-60}"; shift 2 ;;
    --uninstall) UNINSTALL=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if ! command -v systemctl >/dev/null 2>&1; then
  echo "error: systemctl required; use ./scripts/run-worker-updater.sh for a docker companion" >&2
  exit 1
fi

if [[ "$UNINSTALL" -eq 1 ]]; then
  systemctl --user disable --now freya-worker-updater.service 2>/dev/null || true
  rm -f "$UNIT"
  systemctl --user daemon-reload
  echo "removed $UNIT"
  exit 0
fi

mkdir -p "$UNIT_DIR"
cat >"$UNIT" <<EOF
[Unit]
Description=Freya GPU worker image watcher
After=docker.service
Wants=docker.service

[Service]
Type=simple
ExecStart=$ROOT/scripts/watch-local-worker.sh --from-cr $FROM_CR --namespace $CR_NS --interval $INTERVAL
Restart=always
RestartSec=15

[Install]
WantedBy=default.target
EOF

chmod 644 "$UNIT"
systemctl --user daemon-reload
systemctl --user enable --now freya-worker-updater.service
echo "installed $UNIT (watching $FROM_CR in $CR_NS every ${INTERVAL}s)"
echo "logs: journalctl --user -u freya-worker-updater -f"
