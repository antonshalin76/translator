from __future__ import annotations

import stat
import tomllib
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class GeminiLiveContractTests(unittest.TestCase):
    def test_systemd_unit_has_no_cuda_or_local_ld_library_path(self) -> None:
        unit = (ROOT / "systemd/translator.service").read_text()
        lowered = unit.lower()
        for forbidden in ("ld_library_path", "cuda", "ollama", "cudnn", "uncle-freud-bot"):
            self.assertNotIn(forbidden, lowered)
        self.assertIn("EnvironmentFile=-%h/Source/translator/.env", unit)

    def test_env_example_only_declares_gemini_and_non_secret_overrides(self) -> None:
        env_example = (ROOT / ".env.example").read_text()
        self.assertIn("GEMINI_API_KEY=", env_example)
        self.assertIn("gemini-3.5-live-translate-preview", env_example)
        for forbidden in (
            "OPENAI_API_KEY",
            "TRANSLATOR_ASR_MODEL_ID",
            "TRANSLATOR_LOCAL_RUNTIME_MODE",
            "TRANSLATOR_CUDA_LIBRARY_PATH",
            "TRANSLATOR_VAD_",
            "TRANSLATOR_CONTINUATION_TAIL_RMS",
        ):
            self.assertNotIn(forbidden, env_example)

    def test_ci_scans_gemini_keys_and_runs_gemini_tests(self) -> None:
        ci = (ROOT / ".github/workflows/ci.yml").read_text()
        self.assertIn("AIza[0-9A-Za-z_-]{35}", ci)
        self.assertIn("uv run pytest", ci)
        self.assertIn("tests.test_gemini_live_contract", ci)
        self.assertNotIn("test_task11_openai_adapter_preflight", ci)
        self.assertNotIn("test_openai_provider", ci)

    def test_sidecar_pyproject_uses_google_genai_without_local_ml_or_openai(self) -> None:
        pyproject = tomllib.loads((ROOT / "sidecar/pyproject.toml").read_text())
        deps = " ".join(pyproject["project"]["dependencies"]).lower()
        self.assertIn("google-genai>=3.6.1", deps)
        for forbidden in (
            "faster-whisper",
            "ctranslate2",
            "piper-tts",
            "torch",
            "transformers",
            "openai",
        ):
            self.assertNotIn(forbidden, deps)

    def test_live_smoke_script_covers_directions_privacy_and_silence(self) -> None:
        script_path = ROOT / "scripts/translator-gemini-live-smoke"
        self.assertTrue(script_path.is_file(), "live smoke script is missing")
        self.assertTrue(script_path.stat().st_mode & stat.S_IXUSR)
        source = script_path.read_text()
        for token in (
            "ru_to_en",
            "en_to_ru",
            "silence_non_reply",
            "debug_text_enabled=False",
            "PROVIDER_ID_GEMINI",
            "24_000",
        ):
            self.assertIn(token, source)
        self.assertNotIn("print(api_key", source)
        self.assertNotIn("TRANSLATOR_SIDECAR_TEST_BACKEND", source.replace('env.pop("TRANSLATOR_SIDECAR_TEST_BACKEND", None)', ""))

    def test_obsolete_local_and_openai_paths_are_removed(self) -> None:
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
            "tests/test_task11_openai_adapter_preflight.py",
            "models",
        ):
            self.assertFalse((ROOT / removed).exists(), f"{removed} should have been removed")


if __name__ == "__main__":
    unittest.main()
