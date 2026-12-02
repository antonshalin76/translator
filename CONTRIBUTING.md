# Contributing

## Scope

Translator is split by ownership:

- Rust daemon: audio graph, routing, device selection, local API, sidecar supervision, debug privacy buffers.
- Python sidecar: Google Gemini Live Translate (`gemini-3.5-live-translate-preview`) streaming adapter and provider contracts over UDS gRPC.
- Tauri UI: tray/menu/status controls only.
- systemd user unit: logged-in user service lifecycle.

Keep changes inside the owner that already owns the behavior. Do not move provider credentials or raw audio into frontend state.

## Setup

```bash
RUST_TEST_THREADS=1 cargo test --workspace

cd sidecar
uv sync --locked --all-groups
uv run pytest -v

cd ../apps/translator-ui
bun install --frozen-lockfile
bun test src/*.test.ts
bun run build
```

## Checks Before A Pull Request

Run the smallest relevant checks for your change, then broaden if you touched shared contracts, routing, provider transport, or UI state.

```bash
cargo fmt --all -- --check
RUST_TEST_THREADS=1 cargo test --workspace
PYTHONPATH=sidecar sidecar/.venv/bin/python -m unittest \
  tests.test_task1_boundaries \
  tests.test_task8_ui_controls \
  tests.test_task9_desktop_run_mode \
  tests.test_gemini_live_contract
(cd sidecar && uv run pytest -v)
(cd apps/translator-ui && bun test src/*.test.ts && bun run build)
```

Live Zoom/Meet/Telegram checks and live Gemini speech tests are manual/live checks. Do not make CI depend on a live desktop session, physical devices, or `GEMINI_API_KEY`.

## Security Rules

- Never commit `.env`, API keys, bearer tokens, debug captures, raw PCM, transcripts, or translations.
- Keep `audio_leaves_machine: true` visible in status and UI so Google Cloud egress is always explicit.
- Keep `debug_text` and `debug_capture` disabled by default.
- Test fixtures may use synthetic marker strings, but real credentials and spoken user content do not belong in fixtures.

## Commit Style

Use concise commit messages describing the change and why it is needed.
