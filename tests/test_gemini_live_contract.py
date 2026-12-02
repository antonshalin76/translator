from __future__ import annotations

import configparser
import re
import stat
import subprocess
import sys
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


class GeminiLiveContractTests(unittest.TestCase):
    def test_systemd_unit_has_no_cuda_or_local_ld_library_path(self) -> None:
        parser = configparser.ConfigParser(interpolation=None, strict=False)
        parser.optionxform = str
        parser.read(ROOT / "systemd/translator.service", encoding="utf-8")
        self.assertTrue(parser.has_section("Service"))
        service = dict(parser.items("Service"))
        self.assertEqual(service.get("EnvironmentFile"), "-%h/Source/translator/.env")
        for key, value in service.items():
            combined = f"{key}={value}".lower()
            for forbidden in ("ld_library_path", "cuda", "ollama", "cudnn", "uncle-freud-bot"):
                self.assertNotIn(forbidden, combined)

    def test_env_example_only_declares_gemini_and_non_secret_overrides(self) -> None:
        keys = _declared_env_keys(ROOT / ".env.example")
        self.assertIn("GEMINI_API_KEY", keys)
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
        ci = (ROOT / ".github/workflows/ci.yml").read_text()
        self.assertIn("git ls-files -- '.env' '.env.*' ':(exclude).env.example'", ci)
        self.assertIn("git grep -nI -E", ci)
        self.assertIn("AIza[0-9A-Za-z_-]{35}", ci)
        self.assertNotIn("--exclude='.env'", ci)
        self.assertIn("uv run pytest", ci)
        self.assertIn("tests.test_gemini_live_contract", ci)
        self.assertNotIn("test_task11_openai_adapter_preflight", ci)
        self.assertNotIn("test_translator_ui_compact_layout", ci)

        tracked_env = subprocess.run(
            ["git", "ls-files", "--", ".env", ".env.*", ":(exclude).env.example"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        self.assertEqual(tracked_env, "")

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
