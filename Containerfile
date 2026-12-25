# syntax=docker/dockerfile:1.7

ARG WASM_BINDGEN_VERSION=0.2.131
ARG PNPM_VERSION=12.30.1

FROM docker.io/library/rust:1.100-slim-trixie AS wasm-toolchain
ARG WASM_BINDGEN_VERSION
LABEL org.scrollstitch.wasm-bindgen-version="${WASM_BINDGEN_VERSION}"
RUN rustup target add wasm32-unknown-unknown
RUN --mount=type=cache,target=/usr/local/cargo/registry,sharing=locked \
    --mount=type=cache,target=/usr/local/cargo/git,sharing=locked \
    cargo install --locked --version "${WASM_BINDGEN_VERSION}" wasm-bindgen-cli \
    && wasm-bindgen --version

FROM wasm-toolchain AS wasm-builder
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
RUN --mount=type=cache,target=/usr/local/cargo/registry,sharing=locked \
    --mount=type=cache,target=/usr/local/cargo/git,sharing=locked \
    --mount=type=cache,target=/cache/target,sharing=locked \
    set -eu; \
    expected_wb="$(awk ' \
      /^\[\[package\]\]/ { in_pkg = 0 } \
      /^name = "wasm-bindgen"$/ { in_pkg = 1; next } \
      in_pkg && /^version = "/ { gsub(/^version = "|"/, ""); print; exit } \
    ' Cargo.lock)"; \
    actual_wb="$(wasm-bindgen --version | awk '{print $2}')"; \
    if [ "${expected_wb}" != "${actual_wb}" ]; then \
      echo "ERROR: wasm-bindgen-cli (${actual_wb}) != Cargo.lock (${expected_wb})" >&2; \
      exit 1; \
    fi; \
    RUSTFLAGS="-C target-feature=+simd128" \
      CARGO_TARGET_DIR=/cache/target \
      cargo build --locked -p stitch-wasm --target wasm32-unknown-unknown --release; \
    mkdir -p /out/wasm-pkg; \
    wasm-bindgen --target web --out-dir /out/wasm-pkg \
      /cache/target/wasm32-unknown-unknown/release/stitch_wasm.wasm

FROM docker.io/library/node:22-slim AS web-builder
ARG PNPM_VERSION
ENV PNPM_STORE_DIR=/pnpm-store
RUN npm install -g "pnpm@${PNPM_VERSION}" && pnpm --version
WORKDIR /src
COPY package.json pnpm-lock.yaml ./
RUN --mount=type=cache,target=/pnpm-store,sharing=locked \
    pnpm install --frozen-lockfile --store-dir /pnpm-store
COPY tsconfig.base.json tsconfig.json ./
COPY web ./web
COPY --from=wasm-builder /out/wasm-pkg ./web/src/wasm-pkg
RUN pnpm run tsc:app && pnpm run tsc:worker && pnpm run tsc:sw && VITE_OUT_DIR=/out/dist pnpm run build

FROM scratch AS dist-export
COPY --from=web-builder /out/dist /
