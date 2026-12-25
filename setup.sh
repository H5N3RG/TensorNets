#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON=${PYTHON:-python3}
venv="$PWD/.venv"
systemd=0; init_only=0; host=""; port=""; corpus=""; no_install=0
usage(){ cat <<'EOF'
Usage: ./setup.sh [--systemd] [--host IPv4] [--port PORT] [--corpus FILE]
                  [--init-only] [--no-install]
Set up the coordinator and control panel; optionally enable a user service.
--init-only  Initialize files without starting the server (useful for inspection).
--no-install Use an existing .venv (or PYTHON) with torch installed.
EOF
}
while (($#)); do
  case "$1" in
    --systemd) systemd=1; shift;;
    --init-only) init_only=1; shift;;
    --no-install) no_install=1; shift;;
    --host|--port|--corpus) (($# >= 2)) || { usage >&2; exit 2; }; case "$1" in --host) host=$2;; --port) port=$2;; --corpus) corpus=$2;; esac; shift 2;;
    -h|--help) usage; exit 0;;
    *) echo "Unbekannter Parameter: $1" >&2; usage >&2; exit 2;;
  esac
done
if ((systemd && init_only)); then echo '--systemd und --init-only schließen sich aus.' >&2; exit 2; fi
"$PYTHON" -c 'import sys; assert sys.version_info >= (3,10), "Python 3.10+ erforderlich"'
if ((!no_install)); then
  if [[ ! -x "$venv/bin/python" ]]; then "$PYTHON" -m venv "$venv"; fi
  py="$venv/bin/python"
  if ! "$py" -c 'import torch' >/dev/null 2>&1; then
    echo 'Installiere PyTorch CPU für den Koordinator (Worker behalten ihre eigenen GPU-Umgebungen).'
    "$py" -m pip install --index-url https://download.pytorch.org/whl/cpu -r requirements.txt
  fi
else
  if [[ -x "$venv/bin/python" ]]; then py="$venv/bin/python"; else py=$(command -v "$PYTHON"); fi
fi
"$py" -c 'import torch'
unset TN_TOKEN
"$py" setup_config.py --host "$host" --port "$port" --corpus "$corpus" --python "$py" $([[ $systemd == 1 ]] && echo --systemd || true)
if ((init_only)); then exit 0; fi
if ((systemd)); then
  if ! systemctl --user daemon-reload || ! systemctl --user enable --now tensornets.service; then
    echo 'Unit wurde erstellt, aber der systemd-User-Manager konnte sie nicht starten. Prüfe systemctl --user status tensornets.service.' >&2
    exit 1
  fi
  systemctl --user is-active tensornets.service
  echo 'Status: systemctl --user status tensornets.service'
else
  exec "$py" -u server.py
fi
