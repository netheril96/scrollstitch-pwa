#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE_NAME="scrollstitch-e2e:local"
WEB_ENV_VOL="scrollstitch-web-env"

if [[ ! -f "$REPO_ROOT/package.json" ]]; then
  echo "ERROR: package.json not found at $REPO_ROOT/package.json" >&2
  exit 1
fi

PNPM_VERSION="$(sed -nE 's/.*"packageManager"[[:space:]]*:[[:space:]]*"pnpm@([^"+]+).*/\1/p; T; q' "$REPO_ROOT/package.json")"
PLAYWRIGHT_VERSION="$(sed -nE 's/.*"@playwright\/test"[[:space:]]*:[[:space:]]*"([^"]+)".*/\1/p; T; q' "$REPO_ROOT/package.json")"

if [[ -z "$PNPM_VERSION" || -z "$PLAYWRIGHT_VERSION" ]]; then
  echo "ERROR: Could not parse pnpm or @playwright/test version from package.json" >&2
  exit 1
fi

SKIP_BUILD=0
PW_ARGS=()
for arg in "$@"; do
  if [[ "$arg" == "--skip-build" ]]; then
    SKIP_BUILD=1
  else
    PW_ARGS+=("$arg")
  fi
done

if [[ "$SKIP_BUILD" -eq 0 || ! -s "$REPO_ROOT/dist/index.html" ]]; then
  "$REPO_ROOT/scripts/podman-build.sh"
fi

if [[ ! -s "$REPO_ROOT/web/src/wasm-pkg/stitch_wasm.js" ]]; then
  "$REPO_ROOT/scripts/podman-wasm.sh"
fi

NEED_BUILD=0
if ! podman image exists "$IMAGE_NAME"; then
  NEED_BUILD=1
else
  IMG_PW="$(podman image inspect --format '{{index .Config.Labels "org.scrollstitch.playwright-version"}}' "$IMAGE_NAME" 2>/dev/null || true)"
  IMG_PNPM="$(podman image inspect --format '{{index .Config.Labels "org.scrollstitch.pnpm-version"}}' "$IMAGE_NAME" 2>/dev/null || true)"
  if [[ "$IMG_PW" != "$PLAYWRIGHT_VERSION" || "$IMG_PNPM" != "$PNPM_VERSION" ]]; then
    NEED_BUILD=1
  fi
fi

if [[ "$NEED_BUILD" -eq 1 ]]; then
  echo "Building $IMAGE_NAME (Playwright ${PLAYWRIGHT_VERSION}, pnpm ${PNPM_VERSION})..."
  podman build \
    --build-arg "PLAYWRIGHT_VERSION=${PLAYWRIGHT_VERSION}" \
    --build-arg "PNPM_VERSION=${PNPM_VERSION}" \
    -t "$IMAGE_NAME" \
    -f "$REPO_ROOT/containers/Containerfile.e2e" \
    "$REPO_ROOT/containers"
fi

CONTAINER_CMD='
set -euo pipefail
mkdir -p /work/home/.cache /work/pnpm-store /tmp/synth-fixtures

compute_hash() {
  sha256sum /work/repo/package.json /work/repo/pnpm-lock.yaml | awk "{print \$1}" | sha256sum | awk "{print \$1}"
}

exec 9>/work/.deps.lock
flock 9

desired_hash="$(compute_hash)"
current_hash="$(cat /work/.deps-hash 2>/dev/null || true)"
if [[ "$desired_hash" != "$current_hash" || ! -d /work/node_modules ]]; then
  rm -f /work/pnpm-workspace.yaml
  cp /work/repo/package.json /work/package.json
  cp /work/repo/pnpm-lock.yaml /work/pnpm-lock.yaml
  (cd /work && pnpm install --frozen-lockfile --store-dir /work/pnpm-store)
  printf "%s\n" "$desired_hash" > /work/.deps-hash
fi

exec 9>&-

cd /work/repo
node /work/repo/tools/synth-gen/generate.mjs /tmp/synth-fixtures
export SCROLLSTITCH_SYNTH_DIR=/tmp/synth-fixtures
export SCROLLSTITCH_DIST_DIR=/work/repo/dist
exec playwright test --config playwright.config.ts "$@"
'

podman run --rm \
  --userns=keep-id \
  --shm-size=1g \
  --init \
  -v "${WEB_ENV_VOL}:/work:U" \
  -v "$REPO_ROOT:/work/repo" \
  -e SCROLLSTITCH_IN_CONTAINER=1 \
  -e HOME=/work/home \
  -e XDG_CACHE_HOME=/work/home/.cache \
  -e PNPM_STORE_DIR=/work/pnpm-store \
  -e PLAYWRIGHT_BROWSERS_PATH=/ms-playwright \
  -e "PATH=/work/node_modules/.bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
  -w /work/repo \
  "$IMAGE_NAME" \
  bash -c "$CONTAINER_CMD" -- ${PW_ARGS[@]+"${PW_ARGS[@]}"}
