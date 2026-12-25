#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON=${PYTHON:-python3}
venv="$PWD/.venv"
systemd=0; init_only=0; host=""; port=""; corpus=""; no_install=0; worker=0; worker_name=""; allow_coordinator=""; preset=""; sample_corpus=""; torch_backend="auto"; detect_only=0
usage(){ cat <<'EOF'
Usage: ./setup.sh [--systemd] [--host IPv4] [--port PORT] [--corpus FILE]
                  [--preset NAME] [--sample-corpus [ID]] [--torch-backend BACKEND]
                  [--init-only] [--no-install]
       ./setup.sh --worker [--host IPv4] [--port PORT] [--name NAME]
                  [--allow-coordinator IPv4] [--torch-backend BACKEND] [--no-install]
Set up the coordinator and control panel; optionally enable a user service.
--init-only  Initialize files without starting the server (useful for inspection).
--no-install Use an existing .venv (or PYTHON) with torch installed.
--preset NAME Apply a training preset (default, laptop-cpu, desktop-gpu, datacenter-h200 or a custom preset).
--torch-backend BACKEND PyTorch build to install: auto (default), cpu, cuda, rocm, xpu or mps.
             auto detects an NVIDIA GPU (nvidia-smi), AMD ROCm (/dev/kfd or rocminfo),
             an Intel GPU, or Apple Silicon; otherwise the CPU build is installed.
             An existing PyTorch installation in .venv is never replaced.
--sample-corpus [ID] Copy the bundled starter corpus (samples/starter_corpus.txt) to corpus.txt.
EOF
}
while (($#)); do
  case "$1" in
    --systemd) systemd=1; shift;;
    --worker) worker=1; shift;;
    --name|--allow-coordinator) (($# >= 2)) || { usage >&2; exit 2; }; if [[ $1 == --name ]]; then worker_name=$2; else allow_coordinator=$2; fi; shift 2;;
    --init-only) init_only=1; shift;;
    --no-install) no_install=1; shift;;
    --host|--port|--corpus|--preset) (($# >= 2)) || { usage >&2; exit 2; }; case "$1" in --host) host=$2;; --port) port=$2;; --corpus) corpus=$2;; --preset) preset=$2;; esac; shift 2;;
    --torch-backend) (($# >= 2)) || { usage >&2; exit 2; }; torch_backend=$2; shift 2;;
    --torch-backend=*) torch_backend=${1#*=}; shift;;
    --detect-torch-backend) detect_only=1; shift;;
    --sample-corpus) sample_corpus=starter_corpus; shift; if (($#)) && [[ $1 != -* ]]; then sample_corpus=$1; shift; fi;;
    --sample-corpus=*) sample_corpus=${1#*=}; shift;;
    -h|--help) usage; exit 0;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2;;
  esac
done
case "$torch_backend" in auto|cpu|cuda|rocm|xpu|mps) ;; *) echo "Unknown --torch-backend: $torch_backend (use auto, cpu, cuda, rocm, xpu or mps)" >&2; exit 2;; esac

# Phase 3: hardware-aware PyTorch installation.
has_nvidia(){ command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L 2>/dev/null | grep -q '^GPU'; }
has_rocm(){ [[ -e /dev/kfd ]] || { command -v rocminfo >/dev/null 2>&1 && rocminfo >/dev/null 2>&1; } || [[ -d /opt/rocm ]]; }
has_intel_gpu(){
  # Only discrete Intel GPUs supported by the XPU build (Arc / Data Center GPU / Flex).
  command -v xpu-smi >/dev/null 2>&1 && return 0
  if command -v lspci >/dev/null 2>&1 && lspci 2>/dev/null | grep -Ei '(VGA|Display|3D).*Intel' | grep -Eiq 'Arc|Data Center GPU|Flex'; then return 0; fi
  return 1
}
has_apple_silicon(){ [[ $(uname -s) == Darwin && $(uname -m) == arm64 ]]; }
detect_torch_backend(){
  if has_nvidia; then echo cuda
  elif has_rocm; then echo rocm
  elif has_apple_silicon; then echo mps
  elif has_intel_gpu; then echo xpu
  else echo cpu
  fi
}
if ((detect_only)); then detect_torch_backend; exit 0; fi

install_torch(){
  local want=$1
  if [[ $want == auto ]]; then
    want=$(detect_torch_backend)
    if [[ $want == cpu ]]; then echo 'No GPU detected; installing CPU PyTorch.'
    else echo "Detected $want accelerator; installing matching PyTorch."; fi
  else
    echo "Installing PyTorch for backend: $want (--torch-backend)."
  fi
  case "$want" in
    cpu) "$py" -m pip install --index-url https://download.pytorch.org/whl/cpu torch;;
    cuda) "$py" -m pip install torch;;
    rocm) "$py" -m pip install --index-url "${TN_TORCH_ROCM_INDEX:-https://download.pytorch.org/whl/rocm6.3}" torch;;
    xpu) "$py" -m pip install --index-url "${TN_TORCH_XPU_INDEX:-https://download.pytorch.org/whl/xpu}" torch;;
    mps) "$py" -m pip install torch;;
  esac
}

if ((worker && (systemd || init_only))); then echo "Pair the worker interactively first; --systemd is for the coordinator." >&2; exit 2; fi
if ((systemd && init_only)); then echo '--systemd and --init-only are mutually exclusive.' >&2; exit 2; fi
"$PYTHON" -c 'import sys; assert sys.version_info >= (3,10), "Python 3.10+ is required"'
if ((!no_install)); then
  if [[ ! -x "$venv/bin/python" ]]; then "$PYTHON" -m venv "$venv"; fi
  py="$venv/bin/python"
  if ! "$py" -c 'import torch' >/dev/null 2>&1; then
    install_torch "$torch_backend"
  else
    echo "PyTorch already installed in the environment; keeping it ($( "$py" -c 'import torch; print(torch.__version__)' 2>/dev/null || echo unknown))."
  fi
  if ((!worker)); then "$py" -m pip install 'Flask>=3,<4' 'waitress>=3,<4' 'safetensors>=0.4,<1' 'numpy>=1.26,<3'; fi
else
  if [[ -x "$venv/bin/python" && "$PYTHON" == python3 ]]; then py="$venv/bin/python"; else py=$(command -v "$PYTHON"); fi
fi
"$py" -c 'import torch'
if ((worker)); then
  if [[ -z "$host" ]]; then host=$("$py" -c 'import config; print(config.lan_ip())'); fi
  args=(--listen "$host:${port:-8700}")
  [[ -z "$worker_name" ]] || args+=(--name "$worker_name")
  [[ -z "$allow_coordinator" ]] || args+=(--allow-coordinator "$allow_coordinator")
  exec "$py" -u node.py "${args[@]}"
fi
"$py" -c 'import flask, waitress, safetensors, numpy'
unset TN_TOKEN
setup_args=(--host "$host" --port "$port" --corpus "$corpus" --python "$py")
[[ -z "$preset" ]] || setup_args+=(--preset "$preset")
[[ -z "$sample_corpus" ]] || setup_args+=(--sample-corpus "$sample_corpus")
"$py" setup_config.py "${setup_args[@]}" $([[ $systemd == 1 ]] && echo --systemd || true)
if ((init_only)); then exit 0; fi
if ((systemd)); then
  if ! systemctl --user daemon-reload || ! systemctl --user enable --now tensornets.service; then
    echo 'The unit was created, but the systemd user manager could not start it. Check systemctl --user status tensornets.service.' >&2
    exit 1
  fi
  systemctl --user is-active tensornets.service
  echo 'Status: systemctl --user status tensornets.service'
else
  exec "$py" -u server.py
fi
