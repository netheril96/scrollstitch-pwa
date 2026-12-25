#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE_NAME="scrollstitch-web-dev:local"
WEB_ENV_VOL="scrollstitch-web-env"

if [[ ! -f "$REPO_ROOT/package.json" ]]; then
  echo "ERROR: package.json not found at $REPO_ROOT/package.json" >&2
  exit 1
fi

PNPM_VERSION="$(sed -nE 's/.*"packageManager"[[:space:]]*:[[:space:]]*"pnpm@([^"+]+).*/\1/p; T; q' "$REPO_ROOT/package.json")"
if [[ -z "$PNPM_VERSION" ]]; then
  echo "ERROR: Could not determine pnpm version from package.json packageManager field" >&2
  exit 1
fi

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <lock|tsc|build|dev|preview|test:unit|test:wasm|command...>" >&2
  exit 2
fi

NEED_BUILD=0
if ! podman image exists "$IMAGE_NAME"; then
  NEED_BUILD=1
else
  IMAGE_PNPM_VERSION="$(podman image inspect --format '{{index .Config.Labels "org.scrollstitch.pnpm-version"}}' "$IMAGE_NAME" 2>/dev/null || true)"
  if [[ "$IMAGE_PNPM_VERSION" != "$PNPM_VERSION" ]]; then
    NEED_BUILD=1
  fi
fi

if [[ "$NEED_BUILD" -eq 1 ]]; then
  echo "Building $IMAGE_NAME (pnpm $PNPM_VERSION)..."
  podman build \
    --build-arg "PNPM_VERSION=${PNPM_VERSION}" \
    -t "$IMAGE_NAME" \
    -f "$REPO_ROOT/containers/Containerfile.dev" \
    "$REPO_ROOT/containers"
fi

SUBCMD="$1"
shift

PODMAN_ARGS=(
  run --rm
  --userns=keep-id
  -v "${WEB_ENV_VOL}:/work:U"
  -v "$REPO_ROOT:/work/repo"
  -e HOME=/work/home
  -e XDG_CACHE_HOME=/work/home/.cache
  -e PNPM_STORE_DIR=/work/pnpm-store
  -e VITE_CACHE_DIR=/work/.vite-cache
  -e VITEST_CACHE_DIR=/work/.vitest-cache
  -e "PATH=/work/node_modules/.bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
  -w /work/repo
)

case "$SUBCMD" in
  dev)
    PODMAN_ARGS+=(--init -p 127.0.0.1:5173:5173)
    if [[ -t 0 && -t 1 ]]; then
      PODMAN_ARGS+=(-it)
    fi
    ;;
  preview)
    PODMAN_ARGS+=(--init -p 127.0.0.1:4173:4173)
    if [[ -t 0 && -t 1 ]]; then
      PODMAN_ARGS+=(-it)
    fi
    ;;
esac

CONTAINER_CMD='
set -euo pipefail
subcmd="$1"
shift

mkdir -p /work/home/.cache /work/pnpm-store /work/.vite-cache /work/.vitest-cache

compute_hash() {
  sha256sum /work/repo/package.json /work/repo/pnpm-lock.yaml | awk "{print \$1}" | sha256sum | awk "{print \$1}"
}

exec 9>/work/.deps.lock
flock 9

if [[ "$subcmd" == "lock" ]]; then
  rm -f /work/pnpm-workspace.yaml
  cp /work/repo/package.json /work/package.json
  if [[ -f /work/repo/pnpm-lock.yaml ]]; then
    cp /work/repo/pnpm-lock.yaml /work/pnpm-lock.yaml
  else
    rm -f /work/pnpm-lock.yaml
  fi
  (cd /work && pnpm install --store-dir /work/pnpm-store "$@")
  cp /work/pnpm-lock.yaml /work/repo/pnpm-lock.yaml

  lockfile_only=0
  for arg in "$@"; do
    if [[ "$arg" == "--lockfile-only" || "$arg" == --lockfile-only=* ]]; then
      lockfile_only=1
      break
    fi
  done

  if [[ "$lockfile_only" -eq 1 ]]; then
    rm -f /work/.deps-hash
  else
    compute_hash > /work/.deps-hash
  fi
  exec 9>&-
  exit 0
fi

if [[ ! -f /work/repo/pnpm-lock.yaml ]]; then
  echo "ERROR: pnpm-lock.yaml not found. Run ./scripts/podman-web.sh lock first." >&2
  exit 1
fi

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
case "$subcmd" in
  tsc)
    if [[ $# -gt 0 ]]; then
      exec tsc --noEmit "$@"
    else
      tsc -p web/tsconfig.app.json --noEmit
      tsc -p web/tsconfig.worker.json --noEmit
      tsc -p web/tsconfig.sw.json --noEmit
      exec tsc -p tsconfig.node.json --noEmit
    fi
    ;;
  build)
    exec vite build --config web/vite.config.ts "$@"
    ;;
  dev)
    exec vite --config web/vite.config.ts --host 0.0.0.0 --port 5173 "$@"
    ;;
  preview)
    exec vite preview --config web/vite.config.ts --host 0.0.0.0 --port 4173 "$@"
    ;;
  test:unit)
    exec vitest run --config web/vitest.config.ts tests/unit "$@"
    ;;
  test:wasm)
    exec vitest run --config web/vitest.config.ts tests/wasm "$@"
    ;;
  *)
    exec "$subcmd" "$@"
    ;;
esac
'

podman "${PODMAN_ARGS[@]}" "$IMAGE_NAME" bash -c "$CONTAINER_CMD" -- "$SUBCMD" "$@"
