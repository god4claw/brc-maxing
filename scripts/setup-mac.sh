#!/bin/bash
# Run with /bin/bash, including from a GitHub ZIP without executable bits.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
  codex|claude) host=$1 ;;
  *) echo "Запуск: bash scripts/setup-mac.sh codex  (или claude)" >&2; exit 2 ;;
esac
if [[ $(uname -s) != Darwin || $(/usr/sbin/sysctl -n hw.optional.arm64 2>/dev/null || true) != 1 ]]; then
  echo "Для этой команды нужен Mac с Apple Silicon. Для остальных устройств см. GUIDE.md." >&2
  exit 1
fi
if [[ $(uname -m) != arm64 ]]; then
  exec /usr/bin/arch -arm64 /bin/bash scripts/setup-mac.sh "$host"
fi
unset PYTHONHOME PYTHONPATH
export PATH="$PWD/.runtime/node/bin:$PWD/.runtime/python/bin:$PATH:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
mkdir -p .runtime
stage=$(mktemp -d "$PWD/.runtime/setup.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT

# Extract only a verified native archive. Never overwrite another installation.
fetch() {
  local name=$1 url=$2 sha=$3
  if [[ -e .runtime/$name ]]; then
    echo "Проверьте папку .runtime/$name. Существующая установка не изменена." >&2
    exit 1
  fi
  echo "Загружаю $name для Apple Silicon…"
  curl -fsSL --retry 3 --connect-timeout 20 "$url" -o "$stage/$name.tgz"
  if [[ $(shasum -a 256 "$stage/$name.tgz" | cut -d' ' -f1) != "$sha" ]]; then
    echo "Не совпала контрольная сумма $name. Архив не распакован." >&2
    exit 1
  fi
  mkdir "$stage/$name"
  tar -xzf "$stage/$name.tgz" -C "$stage/$name" --strip-components=1
  mv "$stage/$name" .runtime/
  hash -r
}

if ! python3.12 -c 'import platform,sys; sys.exit(not (platform.machine()=="arm64" and sys.version_info[:2]==(3,12)))' 2>/dev/null; then
  fetch python \
    'https://github.com/astral-sh/python-build-standalone/releases/download/20261211/cpython-3.12.16%2B20261211-aarch64-apple-darwin-install_only_stripped.tar.gz' \
    3bd0bed8be496ce15ab7cd4e6d0426a43d72c238c3e101a618f078b8204ce937
fi
# A Node visible only in an interactive shell (e.g. nvm) may be absent in Codex.
node_path=$(command -v node || true)
if [[ "$node_path" != "$PWD/.runtime/node/bin/node" && "$node_path" != /opt/homebrew/bin/node && "$node_path" != /usr/local/bin/node ]] ||
   ! node -e 'const [a,b]=process.versions.node.split(".").map(Number);process.exit(process.arch==="arm64" && (a>22 || a===22 && b>=17) ? 0 : 1)' 2>/dev/null || ! npm --version >/dev/null 2>&1; then
  fetch node https://nodejs.org/dist/v22.24.0/node-v22.24.0-darwin-arm64.tar.gz \
    3c50870c74752340f1413be9b5005f1b1d71dbbe8e1a890a9425568614a75b5b
fi
python3.12 brc.py install
.venv/bin/python brc.py doctor --device cpu
.venv/bin/python brc.py skill "$host"
style=georg
if [[ -f .data/models/georg-studio.pt ]]; then style=georg-studio; fi
if [[ -f models/georg-studio2.pt ]]; then style=georg-studio2; fi
.venv/bin/python scripts/check-georg.py "$HOME/.$host/skills/brc-maxing/scripts/brc" "$style"
echo "Готово. Откройте новый чат в $host и попросите brc-maxing оформить текст почерком $style на листе в клетку."
