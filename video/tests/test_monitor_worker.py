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
            "import monitor_worker, region_picker\n"
            "assert 'torch' not in sys.modules, 'torch must not be imported'\n"
            "assert 'muse_engine' not in sys.modules, 'muse_engine must not be imported'\n"
        )
        res = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr or res.stdout)

    def test_parses_monitor_sources_and_xwininfo_geometry(self) -> None:
        from monitor_worker import MonitorSourceSpec, parse_monitor_source, parse_xwininfo_geometry

        self.assertEqual(
            parse_monitor_source("x11:0x2c00004"),
            MonitorSourceSpec(kind="x11", window_id="0x2c00004"),
        )
        self.assertEqual(
            parse_monitor_source("region:10,20,640,480"),
            MonitorSourceSpec(kind="region", region=(10, 20, 640, 480)),
        )
        self.assertEqual(
            parse_monitor_source("v4l2:/dev/video2"),
            MonitorSourceSpec(kind="v4l2", device="/dev/video2"),
        )
        with self.assertRaises(ValueError):
            parse_monitor_source("region:10,20,-5,480")
        with self.assertRaises(ValueError):
            parse_monitor_source("unknown:foo")

        sample = (
            "xwininfo: Window id: 0x2c00004\n"
            "  Absolute upper-left X:  1324\n"
            "  Absolute upper-left Y:  82\n"
            "  Width: 883\n"
            "  Height: 1171\n"
        )
        self.assertEqual(parse_xwininfo_geometry(sample), (1324, 82, 883, 1171))

    def test_monitor_pipeline_delays_frames_smoothly(self) -> None:
        from monitor_worker import MonitorPipeline
        from timing import FrameRingBuffer, SlewedDelayClock

        buf = FrameRingBuffer(max_frames=32)
        clock = SlewedDelayClock(max_slew_ms_per_sec=1000.0, max_delay_ms=5000.0)
        pipeline = MonitorPipeline(frame_buffer=buf, delay_clock=clock)

        buf.push(1_000_000_000, np.full((32, 32, 3), 25, dtype=np.uint8))
        buf.push(2_000_000_000, np.full((32, 32, 3), 85, dtype=np.uint8))

        # Slew toward 1000 ms over 1.0 s -> picks 1.0 s frame (value=25)
        frame, delay_ms = pipeline.sample_delayed(now_ns=2_000_000_000, dt_s=1.0, target_delay_ms=1000.0)
        self.assertIsNotNone(frame)
        self.assertAlmostEqual(delay_ms, 1000.0, places=2)
        self.assertEqual(int(frame[0, 0, 0]), 25)

    def test_auto_window_meta_filters_and_region_clipping(self) -> None:
        from monitor_worker import clip_capture_region, is_valid_auto_window_meta

        self.assertFalse(is_valid_auto_window_meta('_NET_WM_NAME = "Translator Monitor"\n'))
        self.assertFalse(is_valid_auto_window_meta('_NET_WM_WINDOW_TYPE = _NET_WM_WINDOW_TYPE_DOCK\n'))
        self.assertTrue(is_valid_auto_window_meta('_NET_WM_NAME = "Zoom"\n_NET_WM_WINDOW_TYPE = _NET_WM_WINDOW_TYPE_NORMAL\n'))

        bounds = {"left": -1920, "top": 0, "width": 3840, "height": 1080}
        self.assertEqual(
            clip_capture_region((-1950, -10, 640, 480), bounds),
            {"left": -1920, "top": 0, "width": 610, "height": 470},
        )
        self.assertIsNone(clip_capture_region((5000, 0, 640, 480), bounds))

    def test_geometry_parser_and_timeout_fail_safely(self) -> None:
        from monitor_worker import parse_xwininfo_geometry, query_x11_window_geometry

        self.assertIsNone(parse_xwininfo_geometry("  Absolute upper-left X: bad\n  Width: 100\n  Height: 100\n"))
        with mock.patch("monitor_worker.subprocess.run", side_effect=subprocess.TimeoutExpired(cmd="xwininfo", timeout=1.5)):
            self.assertIsNone(query_x11_window_geometry("0x2c00004"))


if __name__ == "__main__":
    unittest.main()
