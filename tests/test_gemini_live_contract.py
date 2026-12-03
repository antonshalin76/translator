from __future__ import annotations

import re
import shlex
import stat
import subprocess
import sys
import tempfile
import textwrap
import tomllib
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _declared_env_keys(path: Path) -> set[str]:
    keys: set[str] = set()
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if line.startswith("#"):
            line = line[1:].strip()
        if "=" in line:
            key = line.split("=", 1)[0].strip()
            if re.fullmatch(r"[A-Z][A-Z0-9_]*", key):
                keys.add(key)
        elif re.fullmatch(r"[A-Z][A-Z0-9_]*", line):
            keys.add(line)
    return keys


def _pep508_package_name(requirement: str) -> str:
    head = re.split(r"[<>=!~;\[\s]", requirement.strip(), maxsplit=1)[0]
    return re.sub(r"[-_.]+", "-", head).lower()


def _extract_ci_steps(ci_path: Path) -> dict[str, dict[str, str]]:
    """Parse `.github/workflows/ci.yml` jobs -> step name -> `run` script body."""
    lines = ci_path.read_text(encoding="utf-8").splitlines()
    jobs: dict[str, dict[str, str]] = {}
    in_jobs = False
    current_job: str | None = None
    in_steps = False
    current_step: str | None = None
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue
        indent = len(line) - len(line.lstrip(" "))
        if indent == 0:
            in_jobs = stripped == "jobs:"
            current_job = None
            in_steps = False
            current_step = None
            i += 1
            continue
        if not in_jobs:
            i += 1
            continue
        if indent == 2 and stripped.endswith(":"):
            current_job = stripped[:-1]
            jobs[current_job] = {}
            in_steps = False
            current_step = None
            i += 1
            continue
        if current_job is not None and indent == 4:
            in_steps = stripped == "steps:"
            current_step = None
            i += 1
            continue
        if not (in_steps and current_job is not None):
            i += 1
            continue
        if stripped.startswith("- name:"):
            current_step = stripped.split(":", 1)[1].strip()
            i += 1
            continue
        if current_step is not None and stripped.startswith("run:"):
            rhs = stripped.split(":", 1)[1].strip()
            if rhs in {"|", ">"}:
                block_indent: int | None = None
                body: list[str] = []
                i += 1
                while i < len(lines):
                    nxt = lines[i]
                    if nxt.strip() == "":
                        body.append("")
                        i += 1
                        continue
                    nxt_indent = len(nxt) - len(nxt.lstrip(" "))
                    if nxt_indent <= indent:
                        break
                    if block_indent is None:
                        block_indent = nxt_indent
                    body.append(nxt[block_indent:] if len(nxt) >= block_indent else nxt.lstrip(" "))
                    i += 1
                jobs[current_job][current_step] = "\n".join(body).strip()
                continue
            jobs[current_job][current_step] = rhs
        i += 1
    return jobs


def _init_fixture_repo(repo_dir: Path, files: dict[str, str]) -> None:
    subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True)
    for rel, content in files.items():
        target = repo_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo_dir, check=True)


def _parse_systemd_section_entries(text: str, section: str) -> list[tuple[str, str]]:
    """Parse key=value directives in `[section]` while preserving repeated keys."""
    entries: list[tuple[str, str]] = []
    in_section = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("#", ";")):
            continue
        if line.startswith("[") and line.endswith("]"):
            in_section = line[1:-1].strip() == section
            continue
        if in_section and "=" in line:
            key, value = line.split("=", 1)
            entries.append((key.strip(), value.strip()))
    return entries


def _shell_commands(script: str) -> list[list[str]]:
    """Split a bash script into non-comment command argv lists."""
    joined = re.sub(r"\\\r?\n", " ", script)
    lexer = shlex.shlex(joined, posix=True)
    lexer.whitespace_split = True
    lexer.commenters = "#"
    lexer.whitespace = " \t"
    commands: list[list[str]] = []
    current: list[str] = []
    for token in lexer:
        if token in {"\n", ";", "&&", "||", "|"}:
            if current:
                commands.append(current)
                current = []
            continue
        for sep in ("&&", "||", ";"):
            if sep in token and token != sep:
                parts = token.split(sep)
                for idx, part in enumerate(parts):
                    if part:
                        current.append(part)
                    if idx < len(parts) - 1 and current:
                        commands.append(current)
                        current = []
                break
        else:
            current.append(token)
    if current:
        commands.append(current)
    return commands


class GeminiLiveContractTests(unittest.TestCase):
    def test_systemd_unit_has_no_cuda_or_local_ld_library_path(self) -> None:
        duplicate_sample = "[Service]\nEnvironment=LD_LIBRARY_PATH=/usr/local/cuda\nEnvironment=PATH=/usr/bin\n"
        sample_entries = _parse_systemd_section_entries(duplicate_sample, "Service")
        self.assertEqual(len(sample_entries), 2)
        self.assertIn("ld_library_path", sample_entries[0][1].lower())

        for rel in (
            "systemd/translator.service",
            "systemd/translator-voice-keepalive.service",
        ):
            unit_text = (ROOT / rel).read_text(encoding="utf-8")
            unit_entries = _parse_systemd_section_entries(unit_text, "Unit")
            for key, value in unit_entries:
                self.assertNotIn("network-online.target", value.lower(), f"{rel} [{key}]")
            entries = _parse_systemd_section_entries(unit_text, "Service")
            self.assertGreater(len(entries), 0)
            self.assertIn(("EnvironmentFile", "-%h/Source/translator/.env"), entries)
            for key, value in entries:
                combined = f"{key}={value}".lower()
                for forbidden in ("ld_library_path", "cuda", "ollama", "cudnn", "uncle-freud-bot"):
                    self.assertNotIn(forbidden, combined)

    def test_env_example_only_declares_gemini_and_non_secret_overrides(self) -> None:
        keys = _declared_env_keys(ROOT / ".env.example")
        self.assertIn("GEMINI_API_KEY", keys)
        self.assertIn("VOICE_ID", keys)
        self.assertIn("TRANSLATOR_DAEMON_URL", keys)
        self.assertNotIn("GEMINI_TRANSLATE_MODEL", keys)
        for forbidden_prefix in (
            "OPENAI_API_KEY",
            "TRANSLATOR_ASR_",
            "TRANSLATOR_LOCAL_",
            "TRANSLATOR_CUDA_",
            "TRANSLATOR_VAD_",
            "TRANSLATOR_CONTINUATION_",
        ):
            self.assertFalse(
                any(key.startswith(forbidden_prefix) for key in keys),
                f"legacy env key prefix {forbidden_prefix} found in {sorted(keys)}",
            )

    def test_ci_scans_git_tracked_files_and_runs_gemini_tests(self) -> None:
        jobs = _extract_ci_steps(ROOT / ".github/workflows/ci.yml")
        scan_script = jobs["hygiene"]["Secret pattern scan"]

        # 1. Scan script passes cleanly on the real translator repository
        real_res = subprocess.run(
            ["bash", "-c", scan_script],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(real_res.returncode, 0, real_res.stderr or real_res.stdout)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 2. Clean repo with .env.example passes
            clean_repo = tmp_path / "clean"
            clean_repo.mkdir()
            _init_fixture_repo(clean_repo, {".env.example": "GEMINI_API_KEY=\n"})
            self.assertEqual(
                subprocess.run(["bash", "-c", scan_script], cwd=clean_repo, capture_output=True).returncode,
                0,
            )

            # 3. Tracked root .env fails
            root_env_repo = tmp_path / "root-env"
            root_env_repo.mkdir()
            _init_fixture_repo(root_env_repo, {".env": "FOO=bar\n"})
            self.assertNotEqual(
                subprocess.run(["bash", "-c", scan_script], cwd=root_env_repo, capture_output=True).returncode,
                0,
            )

            # 4. Tracked nested .env in subdirectory also fails
            sub_env_repo = tmp_path / "sub-env"
            sub_env_repo.mkdir()
            _init_fixture_repo(sub_env_repo, {"sidecar/.env": "FOO=bar\n"})
            self.assertNotEqual(
                subprocess.run(["bash", "-c", scan_script], cwd=sub_env_repo, capture_output=True).returncode,
                0,
            )

            # 5. Tracked synthetic Gemini API key fails
            key_repo = tmp_path / "key-leak"
            key_repo.mkdir()
            _init_fixture_repo(key_repo, {"notes.txt": "GEMINI_API_KEY=AIza" + "A" * 35 + "\n"})
            self.assertNotEqual(
                subprocess.run(["bash", "-c", scan_script], cwd=key_repo, capture_output=True).returncode,
                0,
            )

        pytest_cmds = _shell_commands(jobs["python"]["Offline sidecar tests"])
        self.assertTrue(
            any(cmd[:3] == ["uv", "run", "pytest"] for cmd in pytest_cmds),
            f"missing active uv run pytest command in {pytest_cmds}",
        )
        contract_cmds = _shell_commands(jobs["contract-docs"]["Run non-live repository checks"])
        unittest_args: list[str] = []
        for cmd in contract_cmds:
            if "-m" in cmd:
                m_idx = cmd.index("-m")
                if m_idx + 1 < len(cmd) and cmd[m_idx + 1] == "unittest":
                    unittest_args.extend(cmd[m_idx + 2 :])
        self.assertIn("tests.test_gemini_live_contract", unittest_args)
        self.assertNotIn("tests.test_task11_openai_adapter_preflight", unittest_args)
        self.assertNotIn("tests.test_translator_ui_compact_layout", unittest_args)

    def test_sidecar_pyproject_uses_google_genai_without_local_ml_or_openai(self) -> None:
        pyproject = tomllib.loads((ROOT / "sidecar/pyproject.toml").read_text())
        raw_deps = pyproject["project"]["dependencies"]
        package_names = {_pep508_package_name(dep) for dep in raw_deps}
        self.assertIn("google-genai", package_names)
        self.assertTrue(any(dep.lower().startswith("google-genai>=3.6.1") for dep in raw_deps))
        for forbidden in (
            "faster-whisper",
            "ctranslate2",
            "piper-tts",
            "torch",
            "transformers",
            "openai",
        ):
            self.assertNotIn(forbidden, package_names)

    def test_live_smoke_script_cli_supports_clean_checkout_and_explicit_pcm_flags(self) -> None:
        script_path = ROOT / "scripts/translator-gemini-live-smoke"
        self.assertTrue(script_path.is_file(), "live smoke script is missing")
        self.assertTrue(script_path.stat().st_mode & stat.S_IXUSR)
        help_run = subprocess.run(
            [sys.executable, str(script_path), "--help"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("--ru-pcm", help_run.stdout)
        self.assertIn("--en-pcm", help_run.stdout)
        self.assertIn("--max-seconds", help_run.stdout)

    def test_obsolete_local_openai_and_task10_12_paths_are_removed(self) -> None:
        for removed in (
            "sidecar/translator_sidecar/local",
            "sidecar/translator_sidecar/benchmark",
            "sidecar/translator_sidecar/openai_provider.py",
            "sidecar/translator_sidecar/openai_runtime.py",
            "crates/translator-daemon/src/latency.rs",
            "scripts/translator-asr-quality-debug",
            "scripts/translator-podcast-quality-debug",
            "scripts/translator-task11-openai-preflight",
            "scripts/translator-task11-openai-synthetic-smoke",
            "scripts/translator-simulated-app-stream-smoke",
            "scripts/translator-task10-real-app-smoke",
            "scripts/translator-task12-zoom-diagnostic",
            "scripts/translator-browser-live-stream-smoke",
            "tests/test_task10_simulated_app_stream_smoke.py",
            "tests/test_task10_real_app_smoke.py",
            "tests/test_task11_openai_adapter_preflight.py",
            "tests/test_task12_zoom_acceptance.py",
            "tests/test_translator_ui_compact_layout.py",
            "models",
        ):
            self.assertFalse((ROOT / removed).exists(), f"{removed} should have been removed")


if __name__ == "__main__":
    unittest.main()
