#!/usr/bin/env bash
# Reconstruct exact patched upstream repos (`run-llama/liteparse` & `GreatV/oar-ocr`)
# on any fresh machine so `nebula-ocr` builds and reproduces identically.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$ROOT/repos"

setup_repo() {
  local name="$1"
  local url="$2"
  local commit="$3"
  local patch="$4"
  local dest="$ROOT/repos/$name"

  if [ -d "$dest/.git" ]; then
    echo "[setup_repos] $dest already exists — skipping clone/patch."
    return 0
  fi

  echo "[setup_repos] Cloning $url -> $dest @ $commit"
  git clone "$url" "$dest"
  git -C "$dest" checkout "$commit"
  echo "[setup_repos] Applying $patch"
  git -C "$dest" apply --whitespace=nowarn "$ROOT/$patch"
  echo "[setup_repos] Done: $name"
}

setup_repo "oar-ocr"   "https://github.com/GreatV/oar-ocr.git"    "7d99225" "patches/oar-ocr_7d99225.patch"
setup_repo "liteparse" "https://github.com/run-llama/liteparse.git" "44ceb6a" "patches/liteparse_44ceb6a.patch"

echo ""
echo "[setup_repos] All upstream repos cloned and patched cleanly."
echo "Next step: build the Python wheel:"
echo "  cd $ROOT/repos/liteparse/crates/liteparse-python"
echo "  uv run --with maturin maturin build --release --features nebula-ocr-cuda --out /tmp/liteparse_wheels"
