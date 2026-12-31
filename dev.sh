#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOST="${CORE_HOST:-127.0.0.1}"
PORT="${CORE_PORT:-7777}"
RELOAD_FLAG="--reload"
LAN_MODE=0

usage() {
  cat <<'EOF'
Usage: ./dev.sh [options]

Starts Local Agent Core from the repo root (automatically runs inside core/).

Options:
  --lan              Bind to 0.0.0.0 so phones/devices on your Wi-Fi can connect
  --host <addr>      Bind address (default: 127.0.0.1)
  --port <port>      Port number (default: 7777)
  --no-reload        Disable uvicorn auto-reload
  -h, --help         Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --lan)
      HOST="0.0.0.0"
      LAN_MODE=1
      shift
      ;;
    --host)
      HOST="${2:?Missing value for --host}"
      shift 2
      ;;
    --port)
      PORT="${2:?Missing value for --port}"
      shift 2
      ;;
    --no-reload)
      RELOAD_FLAG=""
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

detect_lan_ip() {
  local ip=""
  if command -v ip >/dev/null 2>&1; then
    ip="$(ip -4 route get 1.1.1.1 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="src"){print $(i+1); exit}}')"
    if [[ -z "$ip" ]]; then
      ip="$(ip -4 -o addr show scope global 2>/dev/null | awk '{split($4,a,"/"); print a[1]; exit}')"
    fi
  fi
  if [[ -z "$ip" ]] && command -v hostname >/dev/null 2>&1; then
    ip="$(hostname -I 2>/dev/null | awk '{print $1}')"
  fi
  printf '%s' "$ip"
}

echo "Local Agent Core"
echo "  Local:   http://127.0.0.1:${PORT}/"
if [[ "$HOST" == "0.0.0.0" || "$LAN_MODE" -eq 1 ]]; then
  LAN_IP="$(detect_lan_ip || true)"
  if [[ -n "$LAN_IP" ]]; then
    echo "  Network: http://${LAN_IP}:${PORT}/  (open this on your phone)"
  else
    echo "  Network: http://<your-laptop-ip>:${PORT}/  (bound to 0.0.0.0)"
  fi
  echo "  Tip: if your phone cannot connect, allow port ${PORT} in your firewall (e.g. sudo ufw allow ${PORT}/tcp)."
fi

cd "${ROOT_DIR}/core"
# Use --no-sync when .venv already exists so optional extras (e.g. `uv sync --extra asr`)
# are preserved across restarts instead of being uninstalled by `uv run`.
UV_RUN_FLAGS=()
if [[ -x ".venv/bin/python" ]]; then
  UV_RUN_FLAGS+=(--no-sync)
fi

if [[ -n "$RELOAD_FLAG" ]]; then
  exec uv run "${UV_RUN_FLAGS[@]}" uvicorn core.main:app --host "$HOST" --port "$PORT" --reload
else
  exec uv run "${UV_RUN_FLAGS[@]}" uvicorn core.main:app --host "$HOST" --port "$PORT"
fi
