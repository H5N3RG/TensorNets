#!/usr/bin/env bash
set -euo pipefail
SOURCE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$SOURCE_DIR"

PYTHON="${PYTHON:-python3}"
runtime_python=auto
repair_venv=0
rollback_venv=0

# Rootless installer defaults (XDG user-space, no sudo required)
DEFAULT_PREFIX="${TENSORNETS_HOME:-${XDG_DATA_HOME:-$HOME/.local/share}/tensornets}"
DEFAULT_CONFIG_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/tensornets"
DEFAULT_BIN_DIR="${XDG_BIN_HOME:-$HOME/.local/bin}"

prefix=""
bin_dir=""
config_dir=""
backend="auto"
backend_explicit=0
dev_mode=0
non_interactive=0
dry_run=0
no_systemd=0
no_path=0
skip_wizard=0
uninstall_mode=0
installer_mode=0

# Legacy local-checkout flags (kept for backward compatibility)
systemd=0
init_only=0
host=""
port=""
corpus=""
no_install=0
worker=0
worker_name=""
allow_coordinator=""
preset=""
sample_corpus=""
detect_only=0

usage() {
  cat <<'EOF'
TensorNets Rootless System Installer (no sudo required)

Usage:
  ./setup.sh [INSTALLER OPTIONS]
  ./setup.sh --dry-run [--prefix DIR] [--backend auto|cuda|rocm|vulkan|cpu]
  ./setup.sh --uninstall [--prefix DIR] [--bin-dir DIR]

Rootless Installer Options:
  --prefix DIR          Install directory (default: $XDG_DATA_HOME/tensornets or ~/.local/share/tensornets)
  --bin-dir DIR         CLI shim directory (default: $XDG_BIN_HOME or ~/.local/bin)
  --config-dir DIR      Config/state directory (default: $XDG_CONFIG_HOME/tensornets or ~/.config/tensornets)
  --backend BACKEND     PyTorch backend: auto (default), cuda, rocm, vulkan, cpu, xpu, or mps
  --torch-backend B     Alias for --backend
  --python VERSION      Managed runtime: auto (3.13, then 3.12), 3.13, or 3.12
  --repair-venv         Rebuild and verify a new venv; retain old venv for rollback
  --rollback-venv       Restore the most recent venv backup (while stopped)
  --dev, --link-repo    Link directly to this git checkout instead of copying files into --prefix
  -y, --yes             Accept recommended defaults without interactive prompts
  --non-interactive     Run without interactive prompts (implies --skip-wizard)
  --dry-run             Run hardware audit and print exact install plan without modifying disk
  --no-systemd          Skip installing ~/.config/systemd/user/tensornets.service
  --no-path             Do not modify user shell startup files
  --skip-wizard         Do not launch 'tns init' after installation
  --uninstall           Remove the tns CLI shim and user systemd service (use --prefix to also remove app dir)
  -h, --help            Show this help message

Legacy Local-Checkout Options (backward-compatible):
  --init-only           Initialize config in this checkout without starting the server
  --no-install          Skip venv/pip package installation (use existing .venv or PYTHON)
  --systemd             Install and enable user systemd service for this checkout
  --worker              Start a local worker process from this checkout
  --host IPv4           Bind host IPv4 address
  --port PORT           Bind port
  --corpus FILE         Copy a corpus file into corpus.txt
  --preset NAME         Apply a training preset (default, laptop-cpu, desktop-gpu, modern-200m, ...)
  --sample-corpus [ID]  Copy bundled starter corpus to corpus.txt
  --detect-torch-backend Print detected recommended PyTorch backend and exit
EOF
}

while (($#)); do
  case "$1" in
    --prefix) (($# >= 2)) || { usage >&2; exit 2; }; prefix=$2; installer_mode=1; shift 2;;
    --prefix=*) prefix=${1#*=}; installer_mode=1; shift;;
    --bin-dir) (($# >= 2)) || { usage >&2; exit 2; }; bin_dir=$2; installer_mode=1; shift 2;;
    --bin-dir=*) bin_dir=${1#*=}; installer_mode=1; shift;;
    --config-dir) (($# >= 2)) || { usage >&2; exit 2; }; config_dir=$2; installer_mode=1; shift 2;;
    --config-dir=*) config_dir=${1#*=}; installer_mode=1; shift;;
    --backend|--torch-backend) (($# >= 2)) || { usage >&2; exit 2; }; backend=$2; backend_explicit=1; shift 2;;
    --backend=*|--torch-backend=*) backend=${1#*=}; backend_explicit=1; shift;;
    --python) (($# >= 2)) || { usage >&2; exit 2; }; runtime_python=$2; shift 2;;
    --python=*) runtime_python=${1#*=}; shift;;
    --repair-venv) repair_venv=1; shift;;
    --rollback-venv) rollback_venv=1; shift;;
    --dev|--link-repo) dev_mode=1; installer_mode=1; shift;;
    -y|--yes) non_interactive=1; shift;;
    --non-interactive) non_interactive=1; skip_wizard=1; shift;;
    --dry-run) dry_run=1; installer_mode=1; shift;;
    --no-systemd) no_systemd=1; installer_mode=1; shift;;
    --no-path) no_path=1; shift;;
    --skip-wizard) skip_wizard=1; installer_mode=1; shift;;
    --uninstall) uninstall_mode=1; installer_mode=1; shift;;
    # Legacy flags
    --systemd) systemd=1; shift;;
    --worker) worker=1; shift;;
    --name|--allow-coordinator)
      (($# >= 2)) || { usage >&2; exit 2; }
      if [[ $1 == --name ]]; then worker_name=$2; else allow_coordinator=$2; fi
      shift 2;;
    --init-only) init_only=1; shift;;
    --no-install) no_install=1; shift;;
    --host|--port|--corpus|--preset)
      (($# >= 2)) || { usage >&2; exit 2; }
      case "$1" in
        --host) host=$2;;
        --port) port=$2;;
        --corpus) corpus=$2;;
        --preset) preset=$2;;
      esac
      shift 2;;
    --detect-torch-backend) detect_only=1; shift;;
    --sample-corpus)
      sample_corpus=starter_corpus; shift
      if (($#)) && [[ $1 != -* ]]; then sample_corpus=$1; shift; fi;;
    --sample-corpus=*) sample_corpus=${1#*=}; shift;;
    -h|--help) usage; exit 0;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2;;
  esac
done

case "$backend" in
  auto|cpu|cuda|rocm|vulkan|xpu|mps) ;;
  *) echo "Unknown --backend / --torch-backend: $backend (use auto, cpu, cuda, rocm, vulkan, xpu or mps)" >&2; exit 2;;
esac

case "$runtime_python" in
  auto|3.12|3.13) ;;
  *) echo "Unsupported --python: $runtime_python (use auto, 3.13 or 3.12)" >&2; exit 2;;
esac
if ((no_install && (repair_venv || rollback_venv))) || ((repair_venv && rollback_venv)); then
  echo "Conflicting runtime options." >&2; exit 2
fi

PREFIX="${prefix:-$DEFAULT_PREFIX}"
BIN_DIR="${bin_dir:-$DEFAULT_BIN_DIR}"
CONFIG_DIR="${config_dir:-$DEFAULT_CONFIG_DIR}"

detect_torch_backend() {
  if [[ -f "$SOURCE_DIR/hardware.py" ]]; then
    "$PYTHON" "$SOURCE_DIR/hardware.py" --prefix "$PREFIX" --backend-only
    return
  fi
  echo cpu
}

if ((detect_only)); then
  detect_torch_backend
  exit 0
fi

prepare_runtime() {
  local target=$1
  local args=(reconcile --app-dir "$target" --python "$runtime_python" --backend "$backend")
  ((repair_venv)) && args+=(--repair-venv)
  "$PYTHON" "$SOURCE_DIR/runtime_env.py" "${args[@]}"
}

if ((rollback_venv && !dry_run)); then
  if ((dev_mode || (!installer_mode && (systemd || init_only || worker)))); then
    target="$SOURCE_DIR"
  else
    target="$PREFIX"
  fi
  "$PYTHON" "$SOURCE_DIR/runtime_env.py" rollback --app-dir "$target"
  exit $?
fi

# ── Uninstall mode ──────────────────────────────────────────────────────────
if ((uninstall_mode)); then
  echo "Uninstalling TensorNets user-space installation..."
  if [[ -e "$BIN_DIR/tns" ]]; then
    rm -f "$BIN_DIR/tns"
    echo "Removed CLI shim: $BIN_DIR/tns"
  fi
  unit_file="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/tensornets.service"
  if [[ -e "$unit_file" ]]; then
    if command -v systemctl >/dev/null 2>&1; then
      systemctl --user disable --now tensornets.service >/dev/null 2>&1 || true
      systemctl --user daemon-reload >/dev/null 2>&1 || true
    fi
    rm -f "$unit_file"
    echo "Removed user systemd unit: $unit_file"
  fi
  if [[ -n "$prefix" && -d "$PREFIX" ]]; then
    rm -rf "$PREFIX"
    echo "Removed install prefix: $PREFIX"
  fi
  echo "Uninstall complete."
  exit 0
fi

# ── Legacy local-checkout mode (for existing scripts & test_setup.py) ───────
if ((!installer_mode)) && ((init_only || worker || systemd || no_install)); then
  if ((worker && (systemd || init_only))); then
    echo "Pair the worker interactively first; --systemd is for the coordinator." >&2
    exit 2
  fi
  if ((systemd && init_only)); then
    echo '--systemd and --init-only are mutually exclusive.' >&2
    exit 2
  fi
  "$PYTHON" -c 'import sys; assert sys.version_info >= (3,10), "Python 3.10+ is required"'
  venv="$SOURCE_DIR/.venv"
  if ((!no_install)); then
    selected_backend="$backend"
    [[ "$selected_backend" != auto ]] || selected_backend=$(detect_torch_backend)
    prepare_runtime "$SOURCE_DIR" "$selected_backend"
    py="$venv/bin/python"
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
  exit 0
fi

# ── Rootless System Installer Mode ──────────────────────────────────────────
"$PYTHON" -c 'import sys; assert sys.version_info >= (3,10), "Python 3.10+ is required"'

echo ""
"$PYTHON" "$SOURCE_DIR/hardware.py" --prefix "$PREFIX"
echo ""

recommended_backend=$("$PYTHON" "$SOURCE_DIR/hardware.py" --prefix "$PREFIX" --backend-only)
selected_backend="$backend"
if [[ "$selected_backend" == "auto" ]]; then
  selected_backend="$recommended_backend"
fi

if ((dev_mode)); then
  app_dir="$SOURCE_DIR"
  install_kind="dev-link (uses current checkout directly)"
else
  app_dir="$PREFIX"
  install_kind="copy into $PREFIX"
fi

if ((!backend_explicit)) && [[ -f "$app_dir/.tensornets-install.json" ]]; then
  saved_backend=$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("backend_request","auto"))' "$app_dir/.tensornets-install.json" 2>/dev/null || echo auto)
  case "$saved_backend" in auto|cpu|cuda|rocm|vulkan|xpu|mps) backend="$saved_backend";; esac
  selected_backend="$backend"
  [[ "$selected_backend" != auto ]] || selected_backend="$recommended_backend"
fi

systemd_unit_path="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/tensornets.service"
systemd_plan="disabled (--no-systemd)"
if ((!no_systemd)); then
  if command -v systemctl >/dev/null 2>&1; then
    systemd_plan="install $systemd_unit_path (if user systemd is available)"
  else
    systemd_plan="skipped (systemctl not found)"
  fi
fi

if ((dry_run)); then
  echo "TensorNets Rootless Install Plan (DRY RUN — no files will be modified)"
  echo "======================================================================"
  echo "  Source checkout  : $SOURCE_DIR"
  echo "  Install mode     : $install_kind"
  echo "  Install prefix   : $PREFIX"
  echo "  Config directory : $CONFIG_DIR"
  echo "  CLI shim         : $BIN_DIR/tns"
  if ((no_path)); then path_plan="disabled (--no-path)"; else path_plan="configure user shell startup files when supported"; fi
  echo "  Shell PATH       : $path_plan"
  echo "  Python venv      : $app_dir/.venv (runtime=$runtime_python, repair=$repair_venv, rollback=$rollback_venv, no_install=$no_install)"
  echo "  Selected backend : $selected_backend (requested: $backend, recommended: $recommended_backend)"
  echo "  Systemd user unit: $systemd_plan"
  if ((skip_wizard || non_interactive)); then wiz_plan="skipped"; else wiz_plan="run tns init after install"; fi
  echo "  First-run wizard : $wiz_plan"
  echo "======================================================================"
  exit 0
fi

if ((!non_interactive)) && [[ -t 0 ]]; then
  read -r -p "Install PyTorch backend [$selected_backend] (press Enter to accept, or type cpu/cuda/rocm/vulkan/xpu/mps): " user_choice || true
  if [[ -n "${user_choice:-}" ]]; then
    case "$user_choice" in
      cpu|cuda|rocm|vulkan|xpu|mps) selected_backend="$user_choice"; backend="$user_choice";;
      *) echo "Invalid backend choice: $user_choice" >&2; exit 2;;
    esac
  fi
fi

if ((repair_venv)) || [[ "$runtime_python" != auto ]]; then
  if [[ -d "$app_dir" ]]; then
    "$PYTHON" -c 'import sys; from pathlib import Path; from runtime_env import require_stopped; require_stopped(Path(sys.argv[1]).resolve())' "$app_dir"
  fi
fi

mkdir -p "$BIN_DIR" "$CONFIG_DIR"
chmod 700 "$CONFIG_DIR" 2>/dev/null || true

if ((!dev_mode)) && [[ "$SOURCE_DIR" != "$PREFIX" ]]; then
  mkdir -p "$PREFIX"
  echo "Syncing TensorNets files into $PREFIX ..."
  "$PYTHON" -c 'import sys; sys.path.insert(0,sys.argv[1]); import config; config.validate_package_copy(sys.argv[1],sys.argv[2])' "$SOURCE_DIR" "$PREFIX"
  for f in "$SOURCE_DIR"/*.py "$SOURCE_DIR"/ui.html "$SOURCE_DIR"/requirements.txt "$SOURCE_DIR"/tns "$SOURCE_DIR"/setup.sh; do
    [[ -f "$f" ]] && cp -f "$f" "$PREFIX/"
  done
  # Keep this explicit application-directory allowlist aligned with cli.py.
  # "tensornets" is reserved for packaged code, never runtime/user state.
  for d in samples assets docs; do
    if [[ -d "$SOURCE_DIR/$d" ]]; then
      mkdir -p "$PREFIX/$d"
      cp -rf "$SOURCE_DIR/$d/." "$PREFIX/$d/"
    fi
  done
  if [[ -d "$SOURCE_DIR/tensornets" ]]; then
    "$PYTHON" -c 'import sys,shutil; shutil.copytree(sys.argv[1],sys.argv[2],dirs_exist_ok=True,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))' "$SOURCE_DIR/tensornets" "$PREFIX/tensornets"
  fi
  chmod +x "$PREFIX/tns" "$PREFIX/cli.py" "$PREFIX/hardware.py" "$PREFIX/setup.sh" 2>/dev/null || true
fi

if ((!no_install)); then
  venv="$app_dir/.venv"
  prepare_runtime "$app_dir" "$selected_backend"
  py="$venv/bin/python"
else
  if [[ -x "$app_dir/.venv/bin/python" ]]; then
    py="$app_dir/.venv/bin/python"
  else
    py="$(command -v "$PYTHON")"
  fi
fi

# Record install metadata so 'tns update' can self-update copied (rootless) installs.
write_install_metadata() {
  local mode="$1" dest="$2"
  TN_META_BACKEND="$backend" TN_META_MODE="$mode" TN_META_SRC_DIR="$SOURCE_DIR" TN_META_DEST="$dest/.tensornets-install.json" \
  "$PYTHON" - <<'PY'
import json, os, re, subprocess
from datetime import datetime, timezone

src = os.environ["TN_META_SRC_DIR"]
default_source = "https://github.com/H5N3RG/TensorNets.git"

def git(*args):
    try:
        r = subprocess.run(["git", "-C", src, *args], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return ""
    return r.stdout.strip() if r.returncode == 0 else ""

def normalize(url):
    url = url.strip()
    m = re.match(r"^git@([^:]+):(.+)$", url)
    if m:
        url = f"https://{m.group(1)}/{m.group(2)}"
    elif url.startswith("ssh://"):
        rest = url[len("ssh://"):]
        rest = rest.split("@", 1)[1] if "@" in rest.split("/", 1)[0] else rest
        url = "https://" + rest
    if not url.startswith(("http://", "https://")):
        return ""
    # Never record credentials embedded in a remote URL.
    return re.sub(r"^(https?://)[^/@]*@", r"\1", url)

source_repo = ""
for remote in ("github", "origin"):
    candidate = normalize(git("remote", "get-url", remote))
    if candidate:
        source_repo = candidate
        break
branch = git("rev-parse", "--abbrev-ref", "HEAD")
commit = git("rev-parse", "HEAD")
meta = {
    "mode": os.environ["TN_META_MODE"],
    "backend_request": os.environ["TN_META_BACKEND"],
    "source_repo": source_repo or default_source,
    "branch": branch if branch and branch != "HEAD" else "main",
    "commit": commit,
    "installed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
}
with open(os.environ["TN_META_DEST"], "w", encoding="utf-8") as fh:
    json.dump(meta, fh, indent=2)
    fh.write("\n")
PY
  echo "Recorded install metadata: $dest/.tensornets-install.json"
}

if ((dev_mode)); then
  write_install_metadata "dev" "$app_dir"
else
  write_install_metadata "copy" "$PREFIX"
fi

# Install rootless CLI shim into $BIN_DIR/tns
cat > "$BIN_DIR/tns" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export TENSORNETS_HOME="\${TENSORNETS_HOME:-$app_dir}"
export TENSORNETS_CONFIG_DIR="\${TENSORNETS_CONFIG_DIR:-$CONFIG_DIR}"
PY_BIN="\${TENSORNETS_PYTHON:-$py}"
if [[ ! -x "\$PY_BIN" ]]; then
  echo "TensorNets Python runtime is missing; rerun setup.sh --repair-venv." >&2
  exit 1
fi
exec "\$PY_BIN" "\$TENSORNETS_HOME/cli.py" "\$@"
EOF
chmod +x "$BIN_DIR/tns"
echo "Installed CLI shim: $BIN_DIR/tns"

# Optional user systemd service (never fails on containers/WSL without systemd)
if ((!no_systemd)) && command -v systemctl >/dev/null 2>&1; then
  if systemctl --user show-environment >/dev/null 2>&1; then
    unit_dir="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
    mkdir -p "$unit_dir"
    cat > "$unit_dir/tensornets.service" <<EOF
[Unit]
Description=TensorNets Coordinator and Control Panel
After=network-online.target

[Service]
Type=simple
WorkingDirectory=$app_dir
ExecStart=$py -u $app_dir/server.py
Restart=on-failure
RestartSec=5
UMask=0077
NoNewPrivileges=yes

[Install]
WantedBy=default.target
EOF
    systemctl --user daemon-reload >/dev/null 2>&1 || true
    echo "Installed user systemd unit: $unit_dir/tensornets.service"
  else
    echo "Note: user systemd manager is not running here; skipped tensornets.service (use 'tns start' instead)."
  fi
fi

# A curl | bash child cannot change its parent shell's environment. Persist a
# guarded PATH entry for subsequent shells, and print a command for this one.
# Never source user startup files from the installer or overwrite their contents.
"$PYTHON" - "$BIN_DIR" "$no_path" <<'PYTHON_PATH_SETUP' || echo "Warning: could not configure the shell PATH; use the full CLI path." >&2
import os
import shlex
import sys
from pathlib import Path

bin_dir = str(Path(sys.argv[1]).absolute())
shell = Path(os.environ.get("SHELL") or "bash").name
home = Path.home()
if ":" in bin_dir or "\n" in bin_dir or "\r" in bin_dir:
    print("Warning: CLI directory cannot be added to PATH safely; use its full path.", file=sys.stderr)
    sys.exit(0)

quoted = shlex.quote(bin_dir)
posix_command = f'export PATH={quoted}${{PATH:+:$PATH}}'
if shell == "fish":
    # fish single quotes support only backslash and escaped single quote.
    quoted = "'" + bin_dir.replace("\\", "\\\\").replace("'", "\\'") + "'"
    command = f"set -gx PATH {quoted} $PATH"
    body = f"if not contains -- {quoted} $PATH\n    {command}\nend"
    files = [Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config") / "fish/conf.d/tensornets-path.fish"]
elif shell == "bash":
    # Bash reads only the first existing login profile; interactive non-login
    # shells read .bashrc. Guards prevent a duplicate entry if one sources the other.
    login = next((home / name for name in (".bash_profile", ".bash_login", ".profile")
                  if (home / name).is_file()), home / ".profile")
    files = [home / ".bashrc", login]
    command = posix_command
elif shell == "zsh":
    zdot = Path(os.environ.get("ZDOTDIR") or home)
    files = [zdot / ".zshrc", zdot / ".zprofile"]
    command = posix_command
elif shell in ("sh", "dash", "ksh", "ash"):
    files = [home / ".profile"]
    command = posix_command
else:
    files = []
    command = None

if shell != "fish" and command:
    body = f'case ":${{PATH-}}:" in\n    *:{quoted}:*) ;;\n    *) {command} ;;\nesac'

configured = False
if sys.argv[2] == "0":
    if not files:
        print(f"Note: automatic PATH configuration is not supported for {shell}.")
    else:
        block = ("# >>> TensorNets PATH >>>\n" + body + "\n# <<< TensorNets PATH <<<\n").encode("utf-8")
        for file in files:
            try:
                current = file.read_bytes() if file.exists() else b""
                if block in current:
                    print(f"CLI PATH already configured: {file}")
                    configured = True
                    continue
                file.parent.mkdir(parents=True, exist_ok=True)
                with file.open("ab") as fh:
                    if current:
                        fh.write(b"\n" if current.endswith(b"\n") else b"\n\n")
                    fh.write(block)
                print(f"Configured CLI PATH: {file}")
                configured = True
            except OSError as exc:
                print(f"Warning: could not configure PATH in {file}: {exc}", file=sys.stderr)
else:
    print("Shell PATH configuration skipped (--no-path).")

if bin_dir not in os.environ.get("PATH", "").split(os.pathsep):
    if command:
        print("Open a new terminal to use tns, or run this in the current shell:"
              if configured else "To use tns in the current shell, run:")
        print(f"  {command}")
    print(f"You can also run {shlex.quote(bin_dir + '/tns')} directly.")
PYTHON_PATH_SETUP

echo ""
echo "TensorNets installation complete!"
echo "  CLI : $BIN_DIR/tns"
echo "  App : $app_dir"
echo "  Run : tns doctor   (verify health)"
echo "        tns init     (first-run setup wizard)"
echo "        tns start    (start TensorNets)"

if ((!skip_wizard && !non_interactive)) && [[ -t 0 ]]; then
  echo ""
  "$BIN_DIR/tns" init
fi
