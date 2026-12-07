from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

VIDEO_DIR = Path(__file__).resolve().parents[1]
if str(VIDEO_DIR) not in sys.path:
    sys.path.insert(0, str(VIDEO_DIR))


class MonitorWorkerAndRegionPickerTests(unittest.TestCase):
    def test_monitor_and_region_picker_never_import_torch(self) -> None:
        probe = (
            "import sys\n"
            f"sys.path.insert(0, {str(VIDEO_DIR)!r})\n"
            "import monitor_worker, region_picker, x11grab\n"
            "assert 'torch' not in sys.modules, 'torch must not be imported'\n"
            "assert 'muse_engine' not in sys.modules, 'muse_engine must not be imported'\n"
            "assert 'mss' not in sys.modules, 'mss must not be used'\n"
        )
        res = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr or res.stdout)

    def test_parses_monitor_sources_crops_and_xwininfo(self) -> None:
        from monitor_worker import MonitorSourceSpec, parse_monitor_source
        from x11grab import WindowInfo, parse_xwininfo, parse_xwininfo_geometry

        self.assertEqual(
            parse_monitor_source("x11:0x2c00004"),
            MonitorSourceSpec(kind="x11", window_id="0x2c00004"),
        )
        self.assertEqual(
            parse_monitor_source("x11:0x2c00004@10,20,640,360"),
            MonitorSourceSpec(kind="x11", window_id="0x2c00004", crop=(10, 20, 640, 360)),
        )
        self.assertEqual(
            parse_monitor_source("region:10,20,640,480"),
            MonitorSourceSpec(kind="region", region=(10, 20, 640, 480)),
        )
        self.assertEqual(
            parse_monitor_source("v4l2:/dev/video2"),
            MonitorSourceSpec(kind="v4l2", device="/dev/video2"),
        )
        for bad in (
            "x11:0x2c00004@-1,20,640,360",
            "x11:0x2c00004@10,20,0,360",
            "x11:0x2c00004@10,20,640",
            "region:10,20,-5,480",
            "unknown:foo",
        ):
            with self.assertRaises(ValueError, msg=bad):
                parse_monitor_source(bad)

        sample = (
            "xwininfo: Window id: 0x2c00004\n"
            "  Absolute upper-left X:  1324\n"
            "  Absolute upper-left Y:  82\n"
            "  Width: 883\n"
            "  Height: 1171\n"
            "  Map State: IsViewable\n"
        )
        self.assertEqual(parse_xwininfo_geometry(sample), (1324, 82, 883, 1171))
        self.assertEqual(
            parse_xwininfo(sample, wid="0x2c00004"),
            WindowInfo(wid="0x2c00004", x=1324, y=82, width=883, height=1171, viewable=True),
        )
        hidden = sample.replace("IsViewable", "IsUnMapped")
        self.assertFalse(parse_xwininfo(hidden, wid="0x2c00004").viewable)

    def test_monitor_pipeline_delays_frames_smoothly(self) -> None:
        from monitor_worker import MonitorPipeline
        from timing import FrameRingBuffer, SlewedDelayClock

        buf = FrameRingBuffer(max_frames=32)
        clock = SlewedDelayClock(max_slew_ms_per_sec=1000.0, max_delay_ms=5000.0)
        pipeline = MonitorPipeline(frame_buffer=buf, delay_clock=clock)

        buf.push(1_000_000_000, np.full((32, 32, 3), 25, dtype=np.uint8))
        buf.push(2_000_000_000, np.full((32, 32, 3), 85, dtype=np.uint8))

        frame, delay_ms = pipeline.sample_delayed(now_ns=2_000_000_000, dt_s=1.0, target_delay_ms=1000.0)
        self.assertIsNotNone(frame)
        self.assertAlmostEqual(delay_ms, 1000.0, places=2)
        self.assertEqual(int(frame[0, 0, 0]), 25)

    def test_outage_placeholder_triggers_after_active_delay_even_when_ring_retains_last_frame(self) -> None:
        from monitor_worker import _should_show_placeholder

        # Startup without frames: triggers after 1.0s grace
        self.assertFalse(_should_show_placeholder("No video", 10.0, 10.5, 1800.0, has_frame=False))
        self.assertTrue(_should_show_placeholder("No video", 10.0, 11.2, 1800.0, has_frame=False))

        # Mid-session outage while FrameRingBuffer still returns the frozen last frame: waits active_delay + 1.0s
        self.assertFalse(_should_show_placeholder("Source unavailable: x11:0x1", 10.0, 12.0, 1800.0, has_frame=True))
        self.assertTrue(_should_show_placeholder("Source unavailable: x11:0x1", 10.0, 13.0, 1800.0, has_frame=True))
        self.assertFalse(_should_show_placeholder(None, 10.0, 20.0, 1800.0, has_frame=True))

    def test_auto_window_choice_and_region_clipping(self) -> None:
        from x11grab import choose_auto_window, clip_capture_region, clip_crop_to_window

        candidates = [
            ("0x100", "Translator Monitor", "monitor", "_NET_WM_WINDOW_TYPE_NORMAL", True),
            ("0x101", "Translator", "Translator-ui", "_NET_WM_WINDOW_TYPE_NORMAL", True),
            ("0x102", "Zoom Meeting", "zoom", "_NET_WM_WINDOW_TYPE_DOCK", True),
            ("0x103", "Telegram Desktop", "TelegramDesktop", "_NET_WM_WINDOW_TYPE_NORMAL", False),
            ("0x104", "Zoom Workplace", "zoom", "_NET_WM_WINDOW_TYPE_NORMAL", True),
        ]
        self.assertEqual(choose_auto_window(candidates), "x11:0x104")
        self.assertIsNone(
            choose_auto_window(
                [("0x200", "VS Code", "Code", "_NET_WM_WINDOW_TYPE_NORMAL", True)]
            )
        )

        bounds = {"left": -1920, "top": 0, "width": 3840, "height": 1080}
        self.assertEqual(
            clip_capture_region((-1950, -10, 640, 480), bounds),
            {"left": -1920, "top": 0, "width": 610, "height": 470},
        )
        self.assertIsNone(clip_capture_region((5000, 0, 640, 480), bounds))
        self.assertEqual(clip_crop_to_window((100, 50, 800, 600), 600, 400), (100, 50, 500, 350))
        self.assertIsNone(clip_crop_to_window((590, 50, 200, 200), 600, 400))

    def test_resolve_selection_binds_top_window_skips_excluded_and_handles_edge_cases(self) -> None:
        from x11grab import WindowInfo, resolve_selection

        monitor = (
            WindowInfo("0x10", 100, 100, 900, 600, True),
            "Translator Monitor",
            "python3",
            "_NET_WM_WINDOW_TYPE_NORMAL",
        )
        chrome = (
            WindowInfo("0x20", 100, 100, 1000, 800, True),
            "YouTube - Chrome",
            "Google-chrome",
            "_NET_WM_WINDOW_TYPE_NORMAL",
        )
        desktop = (
            WindowInfo("0x30", 0, 0, 3440, 1440, True),
            "Desktop",
            "gjs",
            "_NET_WM_WINDOW_TYPE_DESKTOP",
        )
        windows = [monitor, chrome, desktop]

        # Selection overlapping Monitor window ignores Monitor and binds to Chrome beneath it.
        self.assertEqual(resolve_selection((150, 150, 500, 300), windows), "x11:0x20@50,50,500,300")
        # Selection extending past Chrome's right edge (center 1050 < 1100) clips cleanly to Chrome bounds.
        self.assertEqual(resolve_selection((850, 200, 400, 300), windows), "x11:0x20@750,100,250,300")
        # Tiny overlap (center 1095 < 1100, clipped width 25 < 32) falls back to absolute region.
        self.assertEqual(resolve_selection((1075, 200, 40, 200), windows), "region:1075,200,40,200")
        # Selection outside any real window (only desktop shell) resolves to region:.
        self.assertEqual(resolve_selection((2000, 200, 400, 300), windows), "region:2000,200,400,300")

    def test_fit_output_size_and_build_x11grab_command(self) -> None:
        from x11grab import build_x11grab_command, fit_output_size

        self.assertEqual(fit_output_size(800, 600), (800, 600))
        self.assertEqual(fit_output_size(3374, 1400), (1280, 530))
        self.assertEqual(fit_output_size(1920, 1080), (1280, 720))

        win_cmd = build_x11grab_command(":1", window_id="0x4400004", x=10, y=20, w=800, h=600, out_w=800, out_h=600)
        self.assertIn("-window_id", win_cmd)
        self.assertIn("0x4400004", win_cmd)
        self.assertIn("-draw_mouse", win_cmd)
        self.assertIn("scale=800:600:flags=fast_bilinear", win_cmd)

        reg_cmd = build_x11grab_command(":1", window_id=None, x=0, y=0, w=800, h=450, out_w=800, out_h=450)
        self.assertNotIn("-window_id", reg_cmd)
        self.assertEqual(reg_cmd[reg_cmd.index("-video_size") + 1], "800x450")

    def test_geometry_parser_and_timeout_fail_safely(self) -> None:
        from x11grab import parse_xwininfo_geometry, query_window

        self.assertIsNone(parse_xwininfo_geometry("  Absolute upper-left X: bad\n  Width: 100\n  Height: 100\n"))
        with mock.patch("x11grab.subprocess.run", side_effect=subprocess.TimeoutExpired(cmd="xwininfo", timeout=1.5)):
            self.assertIsNone(query_window("0x2c00004"))

    def test_region_picker_binds_selection_to_window_and_rejects_cancel(self) -> None:
        import region_picker
        from x11grab import WindowInfo

        screen = np.zeros((1080, 1920, 3), dtype=np.uint8)
        win = WindowInfo(wid="0x4400004", x=100, y=80, width=1200, height=800, viewable=True)
        manager = mock.Mock()
        with (
            mock.patch.object(region_picker.x11grab, "grab_root_frame", return_value=screen),
            mock.patch.object(
                region_picker.x11grab, "stacking_windows", return_value=["0x4400004"]
            ) as stacking_windows,
            mock.patch.object(region_picker.x11grab, "query_window", return_value=win),
            mock.patch.object(
                region_picker.x11grab,
                "window_meta",
                return_value=("YouTube - Chrome", "Google-chrome", "_NET_WM_WINDOW_TYPE_NORMAL"),
            ),
            mock.patch.object(region_picker, "run_selector", return_value=(200, 180, 500, 300)) as run_selector,
        ):
            manager.attach_mock(stacking_windows, "stacking_windows")
            manager.attach_mock(run_selector, "run_selector")
            res = region_picker.select_region_json()

        call_names = [call[0] for call in manager.mock_calls]
        self.assertLess(call_names.index("stacking_windows"), call_names.index("run_selector"))
        run_selector.assert_called_once()
        self.assertEqual(run_selector.call_args.args[0].shape, (1080, 1920, 3))
        self.assertEqual(res, {"selected": True, "source": "x11:0x4400004@100,100,500,300"})

        with (
            mock.patch.object(region_picker.x11grab, "grab_root_frame", return_value=screen),
            mock.patch.object(region_picker.x11grab, "stacking_windows", return_value=[]),
            mock.patch.object(region_picker, "run_selector", return_value=None),
        ):
            self.assertEqual(region_picker.select_region_json(), {"selected": False})

        with (
            mock.patch.object(region_picker.x11grab, "grab_root_frame", return_value=screen),
            mock.patch.object(region_picker.x11grab, "stacking_windows", return_value=[]),
            mock.patch.object(region_picker, "run_selector", return_value=(0, 0, 10, 10)),
        ):
            self.assertEqual(region_picker.select_region_json(), {"selected": False})

        self.assertEqual(region_picker.normalize_drag((900, 700), (400, 380)), (400, 380, 500, 320))
        self.assertEqual(region_picker.clamp_point(-10, 1500, 1920, 1080), (0, 1080))

        with mock.patch.object(region_picker.x11grab, "grab_root_frame", return_value=None):
            with self.assertRaises(RuntimeError):
                region_picker.select_region_json()

    def test_monitor_worker_exits_cleanly_without_window_if_stopped_during_wait(self) -> None:
        import signal as signal_mod
        import monitor_worker

        handlers: dict[int, object] = {}
        fake_ipc = mock.MagicMock()
        fake_ipc.state.return_value = mock.MagicMock(monitor_enabled=False)

        def fake_signal(sig: int, fn: object) -> None:
            handlers[sig] = fn

        def trigger_sigterm(_secs: float) -> None:
            handlers[signal_mod.SIGTERM](signal_mod.SIGTERM, None)

        with (
            mock.patch("monitor_worker.signal.signal", side_effect=fake_signal),
            mock.patch("monitor_worker.VideoIpcClient", return_value=fake_ipc),
            mock.patch("monitor_worker.time.sleep", side_effect=trigger_sigterm),
            mock.patch.object(monitor_worker.cv2, "namedWindow") as named_window,
            mock.patch.object(monitor_worker.cv2, "destroyAllWindows") as destroy_windows,
        ):
            rc = monitor_worker.run_worker("/tmp/video.sock", "/tmp/control.token")

        self.assertEqual(rc, 0)
        fake_ipc.start.assert_called_once()
        fake_ipc.stop.assert_called_once()
        named_window.assert_not_called()
        destroy_windows.assert_not_called()

    def test_monitor_worker_fails_closed_on_handshake_timeout(self) -> None:
        import monitor_worker

        fake_ipc = mock.MagicMock()
        fake_ipc.state.return_value = mock.MagicMock(monitor_enabled=False)
        ticks = iter([0.0, 0.5, 4.0])

        with (
            mock.patch("monitor_worker.VideoIpcClient", return_value=fake_ipc),
            mock.patch("monitor_worker.time.monotonic", side_effect=lambda: next(ticks, 5.0)),
            mock.patch("monitor_worker.time.sleep"),
            mock.patch.object(monitor_worker.cv2, "namedWindow") as named_window,
            mock.patch.object(monitor_worker.cv2, "destroyAllWindows") as destroy_windows,
        ):
            rc = monitor_worker.run_worker("/tmp/video.sock", "/tmp/control.token")

        self.assertEqual(rc, 1)
        fake_ipc.start.assert_called_once()
        fake_ipc.stop.assert_called_once()
        named_window.assert_not_called()
        destroy_windows.assert_not_called()


if __name__ == "__main__":
    unittest.main()
