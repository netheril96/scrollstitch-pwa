#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ ! -f "$REPO_ROOT/Cargo.lock" ]]; then
  echo "ERROR: Cargo.lock not found at $REPO_ROOT/Cargo.lock" >&2
  exit 1
fi

if [[ ! -f "$REPO_ROOT/package.json" ]]; then
  echo "ERROR: package.json not found at $REPO_ROOT/package.json" >&2
  exit 1
fi

if [[ ! -f "$REPO_ROOT/pnpm-lock.yaml" ]]; then
  echo "ERROR: pnpm-lock.yaml not found. Run ./scripts/podman-web.sh lock first." >&2
  exit 1
fi

WB_VERSION="$(awk '
  /^\[\[package\]\]/ { in_pkg = 0 }
  /^name = "wasm-bindgen"$/ { in_pkg = 1; next }
  in_pkg && /^version = "/ {
    gsub(/^version = "|"/, "")
    print
    exit
  }
' "$REPO_ROOT/Cargo.lock")"

PNPM_VERSION="$(sed -nE 's/.*"packageManager"[[:space:]]*:[[:space:]]*"pnpm@([^"+]+).*/\1/p; T; q' "$REPO_ROOT/package.json")"

if [[ -z "$WB_VERSION" || -z "$PNPM_VERSION" ]]; then
  echo "ERROR: Failed to parse WASM_BINDGEN_VERSION or PNPM_VERSION" >&2
  exit 1
fi

TMP_DIR="$REPO_ROOT/dist.tmp"
OUT_DIR="$REPO_ROOT/dist"
OLD_DIR="$REPO_ROOT/dist.old"

cleanup() {
  if [[ ! -e "$OUT_DIR" && ! -L "$OUT_DIR" && ( -e "$OLD_DIR" || -L "$OLD_DIR" ) ]]; then
    mv "$OLD_DIR" "$OUT_DIR" || true
  fi
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

rm -rf "$TMP_DIR"

podman build \
  --target dist-export \
  --build-arg "WASM_BINDGEN_VERSION=${WB_VERSION}" \
  --build-arg "PNPM_VERSION=${PNPM_VERSION}" \
  --output "type=local,dest=${TMP_DIR}" \
  -f "$REPO_ROOT/Containerfile" \
  "$REPO_ROOT"

if [[ ! -s "$TMP_DIR/index.html" ]]; then
  echo "ERROR: Exported build is missing non-empty index.html" >&2
  exit 1
fi

chmod -R a+rX "$TMP_DIR"

rm -rf "$OLD_DIR"
if [[ -e "$OUT_DIR" || -L "$OUT_DIR" ]]; then
  mv "$OUT_DIR" "$OLD_DIR"
fi
mv "$TMP_DIR" "$OUT_DIR"
rm -rf "$OLD_DIR"

echo "Built production bundle into $OUT_DIR"
