# ScrollStitch PWA

A 100% local, zero-upload iOS Progressive Web App (PWA) that stitches scrolling screen recordings (`.mp4` / `.mov`) into a single long screenshot (PNG or JPEG, with optional downscaling) using hardware-accelerated WebCodecs decoding, OPFS spill-to-disk storage, and a Rust/WASM (`+simd128`) stitching and streaming encoding engine.

## Architecture

- **Main Thread (`web/src/ui/*`)**: Mobile-first Vanilla TypeScript UI with `<input type="file" accept="video/*">`, interactive pre/post-stitch crop & auto-trim controls (**Reset Auto** / **Reset Full Video**), user-selectable **Background** compositing toggle (`Crossfade`, `Mirror`, `Solid`) with static-background detection badge, `IntersectionObserver`-virtualized tiled preview (`<= 1024 px` device-pixel tiles), synchronous Web Share API Level 2 (`navigator.share({ files })`) with `<a download>` fallback, and a live Debug HUD v2.
- **Dedicated Web Worker (`web/src/worker/*`)**: Serialized command queue coordinating:
  - **Mediabunny (`BlobSource` + `VideoSampleSink`)**: Lazy `File.slice()` demuxing + WebCodecs `VideoDecoder` with denser start/end 24-sample probing and per-stage sub-timing instrumentation (`decodeDrawMs`, `getImageDataMs`, `wasmMatchMs`, `opfsWriteMs`), closing every `VideoSample` deterministically in `finally`.
  - **OPFS Job Manager (`opfs.ts`)**: Web-Lock-guarded job isolation (`scrollstitch-job-<id>`), multi-tab-safe startup orphan GC, exclusive `FileSystemSyncAccessHandle` ownership across `strips.rgb`, transient background-median files (`probe_bg.rgb`, `bg_median.rgb`, deleted in `finally` at the end of Stage 1), and immutable generation-numbered outputs (`output-<gen>.{png,jpg}`) without `.move()`.
- **Rust/WASM Engine (`crates/stitch-core`, `crates/stitch-wasm`)**:
  - Auto start/end scene-cut trimmer (leading Control Center & trailing dimmed "Stop Recording" sheets) plus 20th-percentile static-fraction & translucent frosted-bar chrome detector (`chrome.rs`)
  - Temporal-median static-background model (`StaticBgLuma`) + streaming 64-row full-res RGB median builder & `Mirror`/`Solid` foreground-matte compositor (`background.rs`)
  - Foreground-masked 1D coarse + 2D NCC fine scroll matcher with `wasm32` `simd128` kernel and `runner_up_confidence` (`matcher.rs`)
  - Large-stride deferred-tail vertical stitcher with interior minimum-difference seam selection, wide static-bg crossfade, high-water-mark tracking, deep upward re-anchoring, gap flagging, and pre-append height/OPFS safety ceilings (`stitcher.rs`)
  - Exact rational streaming downscaler (`1.0×`, `0.75×`, `0.5×`, `0.25×`) and fail-closed chunked PNG / streaming JPEG encoders (`scaler.rs`, `encoder.rs`)
- **Offline PWA & Security**: Strict production Content-Security-Policy (`'wasm-unsafe-eval'`, zero inline scripts/styles, zero external origins) and deterministic SHA-256 precaching Service Worker (`dist/sw.js`).

## Zero-Host-Node.js Development & Build Workflow

All Node.js, TypeScript, Vite, Vitest, `wasm-bindgen`, and Playwright commands run strictly inside rootless **Podman** containers. No `node`, `pnpm`, or `node_modules/` is installed on the host.

```bash
# 1. Native Rust unit + differential tests & strict clippy
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings

# 2. Build Rust/WASM (+simd128) into gitignored web/src/wasm-pkg/
./scripts/podman-wasm.sh

# 3. Type-check all 4 isolated tsconfigs (app, worker, service worker, node/tests)
./scripts/podman-web.sh tsc

# 4. Run compiled WASM runtime parity tests & Vitest unit/bundle tests
./scripts/podman-web.sh test:wasm
./scripts/podman-web.sh test:unit

# 5. Start interactive dev server on http://127.0.0.1:5173
./scripts/podman-web.sh dev

# 6. Build & atomically export static production bundle to ./dist/
./scripts/podman-build.sh

# 7. Run deterministic FFmpeg synthetic video + Playwright Chromium & WebKit E2E suite
./scripts/podman-e2e.sh
```

## Deploying `./dist/` over HTTPS for iPhone Installation

iOS Safari requires HTTPS (except `localhost`) for Service Workers, OPFS, and Home Screen PWA installation. After running `./scripts/podman-build.sh`, serve `./dist/` statically over any HTTPS host:

- **Tailscale Serve (private LAN/iPhone testing)**:
  ```bash
  # Serve ./dist/ locally and expose over your tailnet HTTPS domain
  python3 -m http.server 8443 --directory ./dist --bind 127.0.0.1
  tailscale serve --bg 8443
  ```
- **Caddy (automatic TLS)**:
  ```caddyfile
  scrollstitch.example.com {
      root * /path/to/scrollstitch-pwa/dist
      file_server
  }
  ```

## Debug Mode & Diagnostics

- Toggle **Debug** in the top-right header (persisted in `localStorage["scrollstitch.debug"]`), or override via URL query string (`?debug=1` / `?debug=0`; unrecognized values are ignored).
- When enabled: displays auto-detected red dashed crop lines, green/amber stitch seam overlays (`dy`, confidence, and `seamJumpRatio` badges) on the tiled preview, a timeline-scaled RLE per-frame $\Delta y$ / confidence SVG sparkline, auto-trim window & reasons, chrome stop rows, static-background metrics & active compositing mode, Stage 1 sub-timings (`decodeDrawMs`, `getImageDataMs`, `wasmMatchMs`, `opfsWriteMs`), OPFS byte counts, WASM heap size, and a one-tap **Download Debug JSON** (`schemaVersion: 2`, numeric telemetry only; original filename omitted by default, zero raw pixels/luma).

## Manual iPhone Verification Checklist

1. Open the HTTPS deployment URL in iOS Safari (iOS 16.4+), tap **Share → Add to Home Screen**, and launch from the Home Screen icon.
2. Verify 15s and 60s iPhone screen recordings (Safari webpage, Messages/chat app, OLED Dark Mode, and landscape recording) while monitoring Safari Web Inspector's Memory timeline (RAM stays flat while OPFS strip grows).
3. Switch between **PNG**, **JPEG** (adjust quality slider), and **0.75× / 0.5× / 0.25×** scales and confirm instant OPFS re-encoding with zero video re-decode.
4. Tap **Save / Share** and verify the iOS Share Sheet opens immediately with **Save Image** writing directly to Photos.
5. Tap **Adjust Crop / Trim**, adjust top/bottom crop and start/end trim (verifying live trim-frame preview), re-stitch, and confirm clean re-run.
6. Enable Airplane Mode, relaunch the installed PWA from the Home Screen, and verify it loads and stitches 100% offline.
