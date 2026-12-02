# Publication Checklist

Use this checklist before the first public GitHub push.

## Repository

- [ ] Initialize git in `/home/anton/Source/translator` if it is still not a repository.
- [ ] Create the GitHub repository under the intended account.
- [ ] Set the GitHub About description from `docs/publication/github-description.md`.
- [ ] Confirm the default branch name (`main` recommended).
- [ ] Confirm MIT license is acceptable for all first-party code.

## Files To Keep Out Of Git

- [ ] `.env` and `.env.*` (except `.env.example`) anywhere in the repository tree.
- [ ] `target/`.
- [ ] `apps/translator-ui/node_modules/`.
- [ ] `apps/translator-ui/dist/`.
- [ ] `sidecar/.venv/`.
- [ ] `.ruff_cache/`, `.pytest_cache/`, `__pycache__/`.
- [ ] `output/`, `debug-captures/`, runtime sockets, and local logs.

## Local Verification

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

## Secret Scan

```bash
test -z "$(git ls-files -- '.env' '.env.*' '**/.env' '**/.env.*' ':(exclude).env.example')"
! git grep -nI -E \
  '(sk-proj-[A-Za-z0-9_-]+|sk-[A-Za-z0-9_-]{20,}|AIza[0-9A-Za-z_-]{35}|BEGIN (RSA|OPENSSH|EC|PRIVATE) KEY)' \
  -- ':!.env.example'
```

The commands should exit 0 and print no tracked environment files or real credentials.

## First Push

```bash
git init
git add .
git status --short
git commit -m "translator: prepare public repository"
git branch -M main
git remote add origin git@github.com:<owner>/<repo>.git
git push -u origin main
```
