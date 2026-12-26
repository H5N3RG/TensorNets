#!/usr/bin/env bash
# TensorNets bootstrap installer.
#
# One-liner:
#   curl -fsSL https://raw.githubusercontent.com/H5N3RG/TensorNets/main/install.sh | bash
#
# Downloads the TensorNets sources into a temporary directory (git clone, or a
# tarball when git is unavailable) and runs ./setup.sh from there, forwarding
# every argument. The temporary directory is removed on exit.
#
# Environment overrides:
#   TENSORNETS_REPO         Source repository (default: https://github.com/H5N3RG/TensorNets.git)
#   TENSORNETS_BRANCH       Branch to install (default: main)
#   TENSORNETS_TARBALL_URL  Download this tarball instead of cloning with git

set -euo pipefail

REPO="${TENSORNETS_REPO:-https://github.com/H5N3RG/TensorNets.git}"
BRANCH="${TENSORNETS_BRANCH:-main}"
TARBALL_URL="${TENSORNETS_TARBALL_URL:-}"

die() {
  echo "install.sh: $*" >&2
  exit 1
}

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/tensornets-install.XXXXXX")"
cleanup() {
  rm -rf -- "$WORK_DIR"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Derive the GitHub source tarball URL for a repository URL.
github_tarball_url() {
  local repo="$1" branch="$2" path=""
  case "$repo" in
    https://github.com/*) path="${repo#https://github.com/}" ;;
    http://github.com/*) path="${repo#http://github.com/}" ;;
    git@github.com:*) path="${repo#git@github.com:}" ;;
    ssh://git@github.com/*) path="${repo#ssh://git@github.com/}" ;;
    *) return 1 ;;
  esac
  path="${path%/}"
  path="${path%.git}"
  [[ "$path" == */* && "$path" != */*/* ]] || return 1
  printf 'https://github.com/%s/archive/refs/heads/%s.tar.gz\n' "$path" "$branch"
}

download_to() {
  local url="$1" dest="$2"
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL "$url" -o "$dest" </dev/null
  elif command -v wget >/dev/null 2>&1; then
    wget -qO "$dest" "$url" </dev/null
  else
    die "neither curl nor wget is installed; cannot download $url"
  fi
}

# Find the directory that contains setup.sh inside an extracted tarball.
find_setup_dir() {
  local root="$1" candidate
  if [[ -f "$root/setup.sh" ]]; then
    printf '%s\n' "$root"
    return 0
  fi
  for candidate in "$root"/*/; do
    if [[ -f "${candidate}setup.sh" ]]; then
      printf '%s\n' "${candidate%/}"
      return 0
    fi
  done
  return 1
}

SRC_DIR=""
if [[ -n "$TARBALL_URL" ]] || ! command -v git >/dev/null 2>&1; then
  if [[ -z "$TARBALL_URL" ]]; then
    TARBALL_URL="$(github_tarball_url "$REPO" "$BRANCH")" \
      || die "git is not installed and no tarball URL can be derived from '$REPO' (set TENSORNETS_TARBALL_URL)"
  fi
  echo "Downloading TensorNets from $TARBALL_URL ..."
  download_to "$TARBALL_URL" "$WORK_DIR/src.tar.gz" || die "download failed: $TARBALL_URL"
  mkdir -p "$WORK_DIR/extract"
  tar -xzf "$WORK_DIR/src.tar.gz" -C "$WORK_DIR/extract" || die "could not extract $TARBALL_URL"
  SRC_DIR="$(find_setup_dir "$WORK_DIR/extract")" || die "setup.sh not found in the downloaded archive"
else
  echo "Cloning TensorNets ($REPO, branch $BRANCH) ..."
  # Local paths are cloned too; --branch works for branches in local repositories.
  GIT_TERMINAL_PROMPT=0 git clone --quiet --depth 1 --branch "$BRANCH" -- "$REPO" "$WORK_DIR/src" </dev/null \
    || die "git clone failed: $REPO (branch $BRANCH)"
  SRC_DIR="$WORK_DIR/src"
  [[ -f "$SRC_DIR/setup.sh" ]] || die "setup.sh not found in $REPO (branch $BRANCH)"
fi

# Inspect the forwarded arguments for flags that make setup.sh non-interactive
# or that never prompt.
already_non_interactive=0
no_prompt_mode=0
for arg in "$@"; do
  case "$arg" in
    --yes|-y|--non-interactive) already_non_interactive=1 ;;
    --dry-run|--help|-h) no_prompt_mode=1 ;;
  esac
done

setup_args=("$@")
status=0
if [[ -t 0 ]]; then
  bash "$SRC_DIR/setup.sh" "${setup_args[@]}" || status=$?
elif (( ! already_non_interactive && ! no_prompt_mode )) && (exec </dev/tty) 2>/dev/null; then
  # stdin is the curl pipe, but a terminal is available: let setup.sh prompt there.
  bash "$SRC_DIR/setup.sh" "${setup_args[@]}" </dev/tty || status=$?
else
  # Piped without a terminal (CI, headless): never wait for input.
  if (( ! already_non_interactive && ! no_prompt_mode )); then
    setup_args+=(--yes)
  fi
  bash "$SRC_DIR/setup.sh" "${setup_args[@]}" </dev/null || status=$?
fi
exit "$status"
