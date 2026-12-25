#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE_NAME="scrollstitch-wasm-toolchain:local"
CARGO_HOME_VOL="scrollstitch-cargo-home"
CARGO_TARGET_VOL="scrollstitch-cargo-target"

if [[ $# -gt 1 ]]; then
  echo "Usage: $0 [build|check]" >&2
  exit 2
fi

MODE="${1:-build}"
case "$MODE" in
  check|build)
    ;;
  *)
    echo "Usage: $0 [build|check]" >&2
    exit 2
    ;;
esac

if [[ ! -f "$REPO_ROOT/Cargo.lock" ]]; then
  echo "ERROR: Cargo.lock not found at $REPO_ROOT/Cargo.lock" >&2
  exit 1
fi

EXPECTED_WB_VERSION="$(awk '
  /^\[\[package\]\]/ { in_pkg = 0 }
  /^name = "wasm-bindgen"$/ { in_pkg = 1; next }
  in_pkg && /^version = "/ {
    gsub(/^version = "|"/, "")
    print
    exit
  }
' "$REPO_ROOT/Cargo.lock")"

if [[ -z "$EXPECTED_WB_VERSION" ]]; then
  echo "ERROR: Could not determine wasm-bindgen version from Cargo.lock" >&2
  exit 1
fi

NEED_BUILD=0
if ! podman image exists "$IMAGE_NAME"; then
  NEED_BUILD=1
else
  IMAGE_WB_VERSION="$(podman image inspect --format '{{index .Config.Labels "org.scrollstitch.wasm-bindgen-version"}}' "$IMAGE_NAME" 2>/dev/null || true)"
  if [[ "$IMAGE_WB_VERSION" != "$EXPECTED_WB_VERSION" ]]; then
    NEED_BUILD=1
  fi
fi

if [[ "$NEED_BUILD" -eq 1 ]]; then
  echo "Building $IMAGE_NAME (wasm-bindgen-cli $EXPECTED_WB_VERSION)..."
  podman build \
    --target wasm-toolchain \
    --build-arg "WASM_BINDGEN_VERSION=${EXPECTED_WB_VERSION}" \
    -t "$IMAGE_NAME" \
    -f "$REPO_ROOT/Containerfile" \
    "$REPO_ROOT"
fi

CONTAINER_CMD='
set -euo pipefail
expected="$1"
mode="$2"

actual="$(wasm-bindgen --version | awk "{print \$2}")"
if [[ "$actual" != "$expected" ]]; then
  echo "ERROR: wasm-bindgen-cli ($actual) does not match Cargo.lock ($expected)" >&2
  exit 1
fi

mkdir -p /cargo-home /cargo-target

export RUSTFLAGS="-C target-feature=+simd128"

if [[ "$mode" == "check" ]]; then
  cargo check --locked -p stitch-wasm --target wasm32-unknown-unknown
  exit 0
fi

cargo build --locked -p stitch-wasm --target wasm32-unknown-unknown --release

tmp_dir="/work/repo/web/src/.wasm-pkg.tmp"
out_dir="/work/repo/web/src/wasm-pkg"
old_dir="/work/repo/web/src/.wasm-pkg.old"

cleanup() {
  if [[ ! -e "$out_dir" && ! -L "$out_dir" && ( -e "$old_dir" || -L "$old_dir" ) ]]; then
    mv "$old_dir" "$out_dir" || true
  fi
  rm -rf "$tmp_dir"
}
trap cleanup EXIT

rm -rf "$tmp_dir"
mkdir -p "$tmp_dir"
wasm-bindgen --target web --out-dir "$tmp_dir" \
  /cargo-target/wasm32-unknown-unknown/release/stitch_wasm.wasm

if [[ ! -s "$tmp_dir/stitch_wasm_bg.wasm" || ! -s "$tmp_dir/stitch_wasm.js" ]]; then
  echo "ERROR: wasm-bindgen did not produce expected outputs" >&2
  exit 1
fi

rm -rf "$old_dir"
if [[ -e "$out_dir" || -L "$out_dir" ]]; then
  mv "$out_dir" "$old_dir"
fi
mv "$tmp_dir" "$out_dir"
rm -rf "$old_dir"
'

podman run --rm \
  --userns=keep-id \
  -v "$REPO_ROOT:/work/repo" \
  -v "${CARGO_HOME_VOL}:/cargo-home:U" \
  -v "${CARGO_TARGET_VOL}:/cargo-target:U" \
  -e HOME=/cargo-home \
  -e CARGO_HOME=/cargo-home \
  -e CARGO_TARGET_DIR=/cargo-target \
  -w /work/repo \
  "$IMAGE_NAME" \
  bash -c "$CONTAINER_CMD" -- "$EXPECTED_WB_VERSION" "$MODE"
