from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read(path: str) -> str:
    return (ROOT / path).read_text()


def requires_local_artifacts(*paths: str):
    return unittest.skipUnless(
        all((ROOT / path).exists() for path in paths),
        "local planning/run evidence is not published",
    )


class Task9DesktopRunModeTests(unittest.TestCase):
    def test_systemd_unit_is_user_session_owner_with_bounded_restart(self) -> None:
        unit = read("systemd/translator.service")

        self.assertIn("Type=simple", unit)
        self.assertIn("ExecStart=/usr/bin/env translator-daemon", unit)
        self.assertIn("EnvironmentFile=-%h/Source/translator/.env", unit)
        self.assertIn("Restart=on-failure", unit)
        self.assertRegex(unit, r"(?m)^RestartSec=[1-9][0-9]*s?$")
        self.assertIn("RuntimeDirectory=translator", unit)
        self.assertIn("RuntimeDirectoryMode=0700", unit)
        self.assertIn("RuntimeDirectoryPreserve=restart", unit)
        self.assertIn("KillMode=control-group", unit)
        self.assertIn("UMask=0077", unit)
        self.assertIn("NoNewPrivileges=true", unit)
        self.assertIn("ProtectSystem=strict", unit)
        self.assertRegex(unit, r"(?m)^ReadWritePaths=.*%t/translator")
        self.assertIn("WantedBy=default.target", unit)
        self.assertNotRegex(unit, r"(?m)^(User|Group|WantedBy)=root$")
        self.assertNotIn("sudo", unit)

    def test_desktop_lifecycle_script_installs_unit_and_tauri_autostart_only(self) -> None:
        script_path = ROOT / "scripts/translator-desktop"
        self.assertTrue(script_path.exists(), "Task 9 desktop lifecycle script is missing")
        mode = script_path.stat().st_mode
        self.assertTrue(mode & stat.S_IXUSR, "desktop lifecycle script must be executable")
        script = script_path.read_text()

        for action in (
            "install",
            "up",
            "start",
            "stop",
            "down",
            "restart",
            "status",
            "logs",
            "disable",
            "uninstall",
        ):
            self.assertRegex(script, rf"(?m)^\s*{action}\)")

        self.assertIn("systemctl --user daemon-reload", script)
        self.assertIn("systemctl --user enable translator.service", script)
        self.assertIn("systemctl --user start translator.service", script)
        self.assertIn("systemctl --user stop translator.service", script)
        self.assertIn("translator-daemon --audio-graph-cleanup", script)
        self.assertIn("journalctl --user-unit translator.service", script)
        self.assertIn('command_target="${user_bin_dir}/translator"', script)
        self.assertIn("install_command", script)
        self.assertIn("remove_command_if_owned", script)
        self.assertIn("install_ui_binary_if_available", script)
        self.assertIn('ui_binary_source="${project_root}/target/release/translator-ui"', script)
        self.assertIn('ui_binary_target="${user_bin_dir}/translator-ui"', script)
        self.assertIn("install_daemon_binary_if_available", script)
        self.assertIn('daemon_binary_source="${project_root}/target/release/translator-daemon"', script)
        self.assertIn('daemon_binary_target="${user_bin_dir}/translator-daemon"', script)
        self.assertIn("refusing to overwrite existing translator command", script)
        self.assertIn("start_unit_installing_if_needed", script)
        self.assertIn("print_service_summary", script)
        self.assertIn("systemctl --user disable translator.service", script)
        self.assertNotIn("sudo", script)
        self.assertNotIn("systemctl start translator.service", script)
        self.assertNotIn("systemctl enable translator.service", script)

        self.assertIn("systemd/user", script)
        self.assertIn("autostart", script)
        self.assertIn("XDG_CONFIG_HOME", script)
        self.assertIn(".local/bin", script)
        self.assertIn("translator-ui.desktop", script)
        self.assertIn("Exec=translator-ui", script)
        self.assertNotIn("Exec=translator-daemon", script)

    def test_up_starts_daemon_and_current_desktop_ui(self) -> None:
        script_path = ROOT / "scripts/translator-desktop"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_bin = tmp_path / "bin"
            fake_bin.mkdir()
            log_path = tmp_path / "calls.log"
            runtime_dir = tmp_path / "runtime"
            (runtime_dir / "translator").mkdir(parents=True)
            (runtime_dir / "translator" / "control.token").write_text("a" * 64)

            (fake_bin / "systemctl").write_text(
                "#!/usr/bin/env bash\n"
                "printf 'systemctl %s\\n' \"$*\" >>\"${TRANSLATOR_TEST_LOG}\"\n"
                "if [ \"$1\" = \"--user\" ] && [ \"${2:-}\" = \"list-unit-files\" ]; then exit 1; fi\n"
                "if [ \"$1\" = \"--user\" ] && [ \"${2:-}\" = \"show\" ]; then\n"
                "  printf '%s\\n' 'LoadState=loaded' 'ActiveState=active' 'SubState=running' 'MainPID=123' 'Result=success'\n"
                "fi\n"
            )
            (fake_bin / "pgrep").write_text(
                "#!/usr/bin/env bash\n"
                "printf 'pgrep %s\\n' \"$*\" >>\"${TRANSLATOR_TEST_LOG}\"\n"
                "exit 1\n"
            )
            (fake_bin / "setsid").write_text(
                "#!/usr/bin/env bash\n"
                "printf 'setsid %s\\n' \"$*\" >>\"${TRANSLATOR_TEST_LOG}\"\n"
                "exit 0\n"
            )
            (fake_bin / "curl").write_text(
                "#!/usr/bin/env bash\n"
                "printf 'curl %s\\n' \"$*\" >>\"${TRANSLATOR_TEST_LOG}\"\n"
                "exit 0\n"
            )
            (fake_bin / "translator-ui").write_text(
                "#!/usr/bin/env bash\n"
                "printf '%s\\n' translator-ui >>\"${TRANSLATOR_TEST_LOG}\"\n"
            )
            for helper in fake_bin.iterdir():
                helper.chmod(0o700)

            env = os.environ.copy()
            env.update(
                {
                    "HOME": str(tmp_path / "home"),
                    "XDG_CONFIG_HOME": str(tmp_path / "config"),
                    "XDG_RUNTIME_DIR": str(runtime_dir),
                    "PATH": f"{fake_bin}:{env['PATH']}",
                    "TRANSLATOR_TEST_LOG": str(log_path),
                    "WAYLAND_DISPLAY": "wayland-test",
                }
            )

            result = subprocess.run(
                [str(script_path), "up"],
                cwd="/tmp",
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            calls = log_path.read_text()
            self.assertIn("systemctl --user start translator.service", calls)
            self.assertIn("pgrep -u", calls)
            self.assertIn("translator-ui", calls)
            self.assertIn("setsid -f", calls)
            self.assertIn("curl -sS -m 0.5 -o /dev/null http://127.0.0.1:47681/v1/status", calls)
            self.assertLess(calls.index("curl "), calls.index("setsid -f"))

    def test_up_builds_and_installs_ui_without_tauri_cli_watcher(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            repo = tmp_path / "repo"
            (repo / "scripts").mkdir(parents=True)
            (repo / "systemd").mkdir(parents=True)
            (repo / "apps/translator-ui/node_modules").mkdir(parents=True)
            (repo / "target/release").mkdir(parents=True)

            script_copy = repo / "scripts/translator-desktop"
            shutil.copy2(ROOT / "scripts/translator-desktop", script_copy)
            shutil.copy2(ROOT / "systemd/translator.service", repo / "systemd/translator.service")
            shutil.copy2(
                ROOT / "apps/translator-ui/package.json",
                repo / "apps/translator-ui/package.json",
            )

            fake_bin = tmp_path / "bin"
            fake_bin.mkdir()
            log_path = tmp_path / "calls.log"
            runtime_dir = tmp_path / "runtime"
            (runtime_dir / "translator").mkdir(parents=True)

            (fake_bin / "bun").write_text(
                "#!/usr/bin/env bash\n"
                "printf 'bun %s\\n' \"$*\" >>\"${TRANSLATOR_TEST_LOG}\"\n"
                "exit 0\n"
            )
            (fake_bin / "cargo").write_text(
                "#!/usr/bin/env bash\n"
                "printf 'cargo %s\\n' \"$*\" >>\"${TRANSLATOR_TEST_LOG}\"\n"
                "if [ \"${1:-}\" = \"build\" ]; then\n"
                "  printf '#!/usr/bin/env bash\\necho fake-ui\\n' >\"${TRANSLATOR_FAKE_REPO}/target/release/translator-ui\"\n"
                "  chmod 755 \"${TRANSLATOR_FAKE_REPO}/target/release/translator-ui\"\n"
                "fi\n"
                "exit 0\n"
            )
            (fake_bin / "systemctl").write_text(
                "#!/usr/bin/env bash\n"
                "if [ \"$1\" = \"--user\" ] && [ \"${2:-}\" = \"list-unit-files\" ]; then exit 0; fi\n"
                "if [ \"$1\" = \"--user\" ] && [ \"${2:-}\" = \"show\" ]; then\n"
                "  printf '%s\\n' 'LoadState=loaded' 'ActiveState=active' 'SubState=running' 'MainPID=123' 'Result=success'\n"
                "fi\n"
            )
            (fake_bin / "pgrep").write_text("#!/usr/bin/env bash\nexit 0\n")
            (fake_bin / "curl").write_text("#!/usr/bin/env bash\nexit 0\n")
            for helper in fake_bin.iterdir():
                helper.chmod(0o700)

            env = os.environ.copy()
            env.update(
                {
                    "HOME": str(tmp_path / "home"),
                    "XDG_CONFIG_HOME": str(tmp_path / "config"),
                    "XDG_RUNTIME_DIR": str(runtime_dir),
                    "PATH": f"{fake_bin}:{env['PATH']}",
                    "TRANSLATOR_TEST_LOG": str(log_path),
                    "TRANSLATOR_FAKE_REPO": str(repo),
                    "WAYLAND_DISPLAY": "wayland-test",
                }
            )

            result = subprocess.run(
                [str(script_copy), "up"],
                cwd="/tmp",
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stderr, "")
            calls = log_path.read_text()
            self.assertIn("bun --silent run build", calls)
            self.assertIn(
                "cargo build --release -p translator-ui --features custom-protocol --quiet",
                calls,
            )
            self.assertNotIn("tauri", calls)
            installed_ui = tmp_path / "home/.local/bin/translator-ui"
            self.assertTrue(installed_ui.is_file())
            self.assertTrue(installed_ui.stat().st_mode & stat.S_IXUSR)

    def test_task9_smoke_script_checks_user_service_without_cloud_or_live_provider(self) -> None:
        smoke_path = ROOT / "scripts/translator-task9-smoke"
        self.assertTrue(smoke_path.exists(), "Task 9 smoke script is missing")
        mode = smoke_path.stat().st_mode
        self.assertTrue(mode & stat.S_IXUSR, "Task 9 smoke script must be executable")
        smoke = smoke_path.read_text()

        self.assertIn("systemctl --user start translator.service", smoke)
        self.assertIn("systemctl --user kill --signal=KILL translator.service", smoke)
        self.assertIn("systemctl --user stop translator.service", smoke)
        self.assertIn("systemctl --user show translator.service", smoke)
        self.assertRegex(smoke, r"translator-daemon\s+--audio-graph-cleanup")
        self.assertIn("pactl list short sinks", smoke)
        self.assertIn("pactl list short sources", smoke)
        self.assertNotIn("openai", smoke.lower())
        self.assertNotIn("curl https://", smoke.lower())

    def test_tauri_backend_reports_daemon_state_without_managing_systemd_unit(self) -> None:
        tauri = read("apps/translator-ui/src-tauri/src/main.rs")

        self.assertIn("control_token_path", tauri)
        self.assertIn("XDG_RUNTIME_DIR", tauri)
        self.assertNotIn('Command::new("translator-daemon"', tauri)
        self.assertNotIn('Command::new("systemctl"', tauri)
        self.assertNotRegex(tauri, r"\bsystemctl\s+--user\s+(?:start|stop|restart|enable|disable)")

    @requires_local_artifacts(
        "docs/benchmarks/task9-validation-report.json",
        "docs/benchmarks/task7-live-human-round-trip.json",
    )
    def test_task9_validation_report_carries_task7_latency_debt(self) -> None:
        report_path = ROOT / "docs/benchmarks/task9-validation-report.json"
        self.assertTrue(report_path.exists(), "Task 9 validation report is missing")
        report = json.loads(report_path.read_text())
        task7 = json.loads((ROOT / "docs/benchmarks/task7-live-human-round-trip.json").read_text())
        task7_debt = report["task7_debt_carried"]

        self.assertEqual(report["schema_version"], "translator.task9-validation.v1")
        self.assertEqual(
            task7_debt["canonical_evidence"],
            "docs/benchmarks/task7-live-human-round-trip.json",
        )
        self.assertEqual(task7_debt["local_provider_latency_classification"], task7["classification"])
        self.assertEqual(task7_debt["task7_complete"], task7["acceptance"]["task7_complete"])
        self.assertFalse(task7_debt["task7_complete"])
        self.assertTrue(task7_debt["requires_mvp_b_provider_comparison"])
        self.assertEqual(
            task7_debt["blocked_acceptance_item"],
            task7["acceptance"]["blocked_acceptance_item"],
        )

    def test_task9_files_do_not_enable_cloud_or_persist_debug_text(self) -> None:
        checked_paths = [
            ROOT / "systemd/translator.service",
            ROOT / "scripts/translator-desktop",
            ROOT / "scripts/translator-task9-smoke",
        ]
        combined = "\n".join(path.read_text() for path in checked_paths if path.exists())

        self.assertNotIn("OPENAI_API_KEY", combined)
        self.assertNotRegex(combined, re.compile(r"debug_text.*true", re.IGNORECASE))
        self.assertNotRegex(combined, re.compile(r"debug-capture.*true", re.IGNORECASE))
        self.assertFalse(
            any(
                token in combined
                for token in ("transcript", "translation_text", "raw_pcm", "pcm_bytes")
            )
        )

    def test_daemon_main_uses_runtime_route_journal_for_crash_recovery(self) -> None:
        daemon = read("crates/translator-daemon/src/main.rs")

        self.assertIn("default_route_journal_path", daemon)
        self.assertIn("PulseRoutingWatcher::new_with_route_journal", daemon)

    @requires_local_artifacts(
        "docs/planning/translator-live-duplex-design.md",
        "docs/planning/translator-live-duplex-task-prompts.md",
        "docs/planning/translator-live-duplex-tasks.md",
    )
    def test_planning_documents_record_terminal_lifecycle_command(self) -> None:
        design = read("docs/planning/translator-live-duplex-design.md")
        prompts = read("docs/planning/translator-live-duplex-task-prompts.md")
        tasks = read("docs/planning/translator-live-duplex-tasks.md")
        combined = "\n".join((design, prompts, tasks))

        self.assertIn("scripts/translator-desktop up", combined)
        self.assertIn("scripts/translator-desktop down", combined)
        self.assertIn("scripts/translator-desktop restart", combined)
        self.assertIn("scripts/translator-desktop logs", combined)
        self.assertIn("translator up", combined)
        self.assertIn("~/.local/bin/translator", combined)
        self.assertIn("audio graph cleanup", combined.lower())

    def test_video_setup_check_fails_when_missing_and_installs_under_root_override(self) -> None:
        script_path = ROOT / "scripts/translator-desktop"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            etc_root = tmp_path / "etc"
            fake_bin = tmp_path / "bin"
            fake_bin.mkdir()
            calls_log = tmp_path / "modprobe.log"
            loaded_flag = tmp_path / "v4l2_loaded"

            (fake_bin / "id").write_text("#!/usr/bin/env bash\nprintf '0\\n'\n")
            (fake_bin / "modprobe").write_text(
                "#!/usr/bin/env bash\n"
                "printf 'modprobe %s\\n' \"$*\" >>\"${TRANSLATOR_V4L2_TEST_LOG}\"\n"
                "if [ \"${1:-}\" = \"v4l2loopback\" ]; then\n"
                "  : >\"${TRANSLATOR_V4L2_LOADED_FLAG}\"\n"
                "fi\n"
                "exit 0\n"
            )
            (fake_bin / "v4l2-ctl").write_text(
                "#!/usr/bin/env bash\n"
                "if [ -f \"${TRANSLATOR_V4L2_LOADED_FLAG}\" ]; then\n"
                "  printf 'Translator_Camera (platform:v4l2loopback-000):\\n\\t/dev/video42\\n'\n"
                "fi\n"
            )
            for helper in fake_bin.iterdir():
                helper.chmod(0o700)

            env = os.environ.copy()
            env.update(
                {
                    "PATH": f"{fake_bin}:{env['PATH']}",
                    "TRANSLATOR_V4L2_ETC_ROOT": str(etc_root),
                    "TRANSLATOR_V4L2_SYSFS_MODULE": str(loaded_flag),
                    "TRANSLATOR_V4L2_TEST_LOG": str(calls_log),
                    "TRANSLATOR_V4L2_LOADED_FLAG": str(loaded_flag),
                }
            )

            missing = subprocess.run(
                [str(script_path), "video-setup", "--check"],
                cwd="/tmp",
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(missing.returncode, 0)

            apply_res = subprocess.run(
                [str(script_path), "video-setup"],
                cwd="/tmp",
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(apply_res.returncode, 0, apply_res.stderr)
            self.assertEqual(
                (etc_root / "modules-load.d/translator-v4l2loopback.conf").read_text().strip(),
                "v4l2loopback",
            )
            self.assertEqual(
                (etc_root / "modprobe.d/translator-v4l2loopback.conf").read_text().strip(),
                "options v4l2loopback video_nr=42 card_label=Translator_Camera exclusive_caps=1",
            )
            self.assertIn(
                "modprobe v4l2loopback video_nr=42 card_label=Translator_Camera exclusive_caps=1",
                calls_log.read_text(),
            )

            present = subprocess.run(
                [str(script_path), "video-setup", "--check"],
                cwd="/tmp",
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(present.returncode, 0, present.stderr)

    def test_video_setup_fails_when_busy_v4l2loopback_lacks_translator_camera(self) -> None:
        script_path = ROOT / "scripts/translator-desktop"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            etc_root = tmp_path / "etc"
            fake_bin = tmp_path / "bin"
            fake_bin.mkdir()
            loaded_flag = tmp_path / "v4l2_loaded"
            loaded_flag.write_text("loaded\n")

            (fake_bin / "id").write_text("#!/usr/bin/env bash\nprintf '0\\n'\n")
            (fake_bin / "modprobe").write_text("#!/usr/bin/env bash\nexit 0\n")
            (fake_bin / "v4l2-ctl").write_text(
                "#!/usr/bin/env bash\nprintf 'OBS Virtual Camera (platform:v4l2loopback-000):\\n\\t/dev/video10\\n'\n"
            )
            for helper in fake_bin.iterdir():
                helper.chmod(0o700)

            env = os.environ.copy()
            env.update(
                {
                    "PATH": f"{fake_bin}:{env['PATH']}",
                    "TRANSLATOR_V4L2_ETC_ROOT": str(etc_root),
                    "TRANSLATOR_V4L2_SYSFS_MODULE": str(loaded_flag),
                }
            )
            busy = subprocess.run(
                [str(script_path), "video-setup"],
                cwd="/tmp",
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(busy.returncode, 0)
            self.assertIn("Translator_Camera", busy.stderr)

    def test_video_setup_falls_back_to_sysfs_device_name_when_v4l2_ctl_is_absent(self) -> None:
        script_path = ROOT / "scripts/translator-desktop"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            etc_root = tmp_path / "etc"
            fake_bin = tmp_path / "bin"
            fake_bin.mkdir()
            loaded_flag = tmp_path / "v4l2_loaded"
            loaded_flag.write_text("loaded\n")
            sysfs_name = tmp_path / "video42_name"

            for tool in ("env", "bash", "readlink", "dirname", "grep", "install", "chmod"):
                resolved = shutil.which(tool)
                assert resolved is not None, f"missing required tool {tool}"
                (fake_bin / tool).symlink_to(resolved)

            (fake_bin / "id").write_text("#!/usr/bin/env bash\nprintf '0\\n'\n")
            (fake_bin / "modprobe").write_text("#!/usr/bin/env bash\nexit 0\n")
            (fake_bin / "id").chmod(0o700)
            (fake_bin / "modprobe").chmod(0o700)

            env = {
                "HOME": str(tmp_path / "home"),
                "PATH": str(fake_bin),
                "TRANSLATOR_V4L2_ETC_ROOT": str(etc_root),
                "TRANSLATOR_V4L2_SYSFS_MODULE": str(loaded_flag),
                "TRANSLATOR_V4L2_SYSFS_DEVICE_NAME": str(sysfs_name),
            }

            missing = subprocess.run(
                [str(script_path), "video-setup"],
                cwd="/tmp",
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("Translator_Camera", missing.stderr)

            sysfs_name.write_text("OBS Virtual Camera\n")
            wrong = subprocess.run(
                [str(script_path), "video-setup", "--check"],
                cwd="/tmp",
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(wrong.returncode, 0)

            sysfs_name.write_text("Translator_Camera\n")
            ok_apply = subprocess.run(
                [str(script_path), "video-setup"],
                cwd="/tmp",
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(ok_apply.returncode, 0, ok_apply.stderr)
            ok_check = subprocess.run(
                [str(script_path), "video-setup", "--check"],
                cwd="/tmp",
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(ok_check.returncode, 0, ok_check.stderr)

    def test_video_setup_requires_video42_index_and_falls_back_when_v4l2_ctl_errors(self) -> None:
        script_path = ROOT / "scripts/translator-desktop"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            etc_root = tmp_path / "etc"
            fake_bin = tmp_path / "bin"
            fake_bin.mkdir()
            loaded_flag = tmp_path / "v4l2_loaded"
            loaded_flag.write_text("loaded\n")
            sysfs_name = tmp_path / "video42_name"
            v4l2_ctl = fake_bin / "v4l2-ctl"

            (fake_bin / "id").write_text("#!/usr/bin/env bash\nprintf '0\\n'\n")
            (fake_bin / "modprobe").write_text("#!/usr/bin/env bash\nexit 0\n")
            v4l2_ctl.write_text(
                "#!/usr/bin/env bash\n"
                "printf 'Translator_Camera (platform:v4l2loopback-000):\\n\\t/dev/video10\\n'\n"
                "printf 'Integrated Camera (usb-0000:00:14.0-11):\\n\\t/dev/video42\\n'\n"
            )
            for helper in fake_bin.iterdir():
                helper.chmod(0o700)

            env = os.environ.copy()
            env.update(
                {
                    "HOME": str(tmp_path / "home"),
                    "PATH": f"{fake_bin}:{env['PATH']}",
                    "TRANSLATOR_V4L2_ETC_ROOT": str(etc_root),
                    "TRANSLATOR_V4L2_SYSFS_MODULE": str(loaded_flag),
                    "TRANSLATOR_V4L2_SYSFS_DEVICE_NAME": str(sysfs_name),
                }
            )

            wrong_index_apply = subprocess.run(
                [str(script_path), "video-setup"],
                cwd="/tmp",
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(wrong_index_apply.returncode, 0)
            wrong_index_check = subprocess.run(
                [str(script_path), "video-setup", "--check"],
                cwd="/tmp",
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(wrong_index_check.returncode, 0)

            v4l2_ctl.write_text("#!/usr/bin/env bash\nexit 1\n")
            v4l2_ctl.chmod(0o700)
            sysfs_name.write_text("OBS Virtual Camera\n")
            fallback_fail = subprocess.run(
                [str(script_path), "video-setup", "--check"],
                cwd="/tmp",
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(fallback_fail.returncode, 0)

            sysfs_name.write_text("Translator_Camera\n")
            fallback_ok = subprocess.run(
                [str(script_path), "video-setup", "--check"],
                cwd="/tmp",
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(fallback_ok.returncode, 0, fallback_ok.stderr)


if __name__ == "__main__":
    unittest.main()
