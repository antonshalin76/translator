"""Zero-CUDA X11 window discovery, geometry queries, selection resolution, and ffmpeg x11grab streams."""

from __future__ import annotations

from dataclasses import dataclass
import os
import re
import subprocess

import numpy as np

EXCLUDED_TITLES = frozenset({"Translator Monitor", "Select Monitor Region"})
CALL_APP_PATTERNS = ("zoom", "telegram", "meet", "teams", "discord", "skype", "whatsapp", "vk")


@dataclass(frozen=True, slots=True)
class WindowInfo:
    """X11 window geometry and map visibility."""

    wid: str
    x: int
    y: int
    width: int
    height: int
    viewable: bool


def parse_xwininfo_geometry(output: str) -> tuple[int, int, int, int] | None:
    """Parse X11 xwininfo position and size fields into `(x, y, width, height)`."""
    x = y = width = height = None
    try:
        for line in output.splitlines():
            trimmed = line.strip()
            if trimmed.startswith("Absolute upper-left X:"):
                x = int(trimmed.split(":", 1)[1].strip())
            elif trimmed.startswith("Absolute upper-left Y:"):
                y = int(trimmed.split(":", 1)[1].strip())
            elif trimmed.startswith("Width:"):
                width = int(trimmed.split(":", 1)[1].strip())
            elif trimmed.startswith("Height:"):
                height = int(trimmed.split(":", 1)[1].strip())
    except ValueError:
        return None
    if None in (x, y, width, height) or width <= 0 or height <= 0:
        return None
    return int(x), int(y), int(width), int(height)


def parse_xwininfo(output: str, wid: str = "") -> WindowInfo | None:
    """Parse full xwininfo output including Map State visibility."""
    geom = parse_xwininfo_geometry(output)
    if geom is None:
        return None
    x, y, width, height = geom
    viewable = "Map State: IsViewable" in output
    return WindowInfo(wid=wid, x=x, y=y, width=width, height=height, viewable=viewable)


def query_window(wid: str) -> WindowInfo | None:
    """Query live geometry and visibility for a single X11 window id."""
    try:
        res = subprocess.run(
            ["xwininfo", "-id", wid],
            text=True,
            capture_output=True,
            timeout=1.5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    return parse_xwininfo(res.stdout, wid=wid)


def query_x11_window_geometry(window_id: str) -> tuple[int, int, int, int] | None:
    """Compatibility helper returning `(x, y, width, height)` for an X11 window id."""
    info = query_window(window_id)
    if info is None:
        return None
    return info.x, info.y, info.width, info.height


def query_root_size() -> tuple[int, int] | None:
    """Return `(width, height)` of the X11 root window."""
    try:
        res = subprocess.run(
            ["xwininfo", "-root"],
            text=True,
            capture_output=True,
            timeout=1.5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    geom = parse_xwininfo_geometry(res.stdout)
    if geom is None:
        return None
    return geom[2], geom[3]


def parse_xprop_stacking_list(output: str) -> list[str]:
    """Parse `_NET_CLIENT_LIST_STACKING` bottom-to-top output into top-first window ids."""
    if "#" not in output:
        return []
    rhs = output.split("#", 1)[1]
    wids = [w.strip() for w in rhs.split(",") if re.fullmatch(r"0x[0-9a-fA-F]+", w.strip())]
    wids.reverse()
    return wids


def stacking_windows() -> list[str]:
    """Return top-first X11 client window ids from `_NET_CLIENT_LIST_STACKING`."""
    if not os.environ.get("DISPLAY"):
        return []
    try:
        res = subprocess.run(
            ["xprop", "-root", "_NET_CLIENT_LIST_STACKING"],
            text=True,
            capture_output=True,
            timeout=1.5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if res.returncode != 0:
        return []
    return parse_xprop_stacking_list(res.stdout)


def parse_window_meta(output: str) -> tuple[str, str, str]:
    """Extract `(title, wm_class, wtype)` from `xprop -id ... _NET_WM_NAME WM_CLASS _NET_WM_WINDOW_TYPE`."""
    title = ""
    wm_class = ""
    wtype = ""
    for line in output.splitlines():
        if "_NET_WM_NAME(UTF8_STRING) = " in line:
            raw = line.split("_NET_WM_NAME(UTF8_STRING) = ", 1)[1].strip()
            title = raw.strip('"')
        elif "WM_CLASS(STRING) = " in line:
            raw = line.split("WM_CLASS(STRING) = ", 1)[1]
            parts = [part.strip().strip('"') for part in raw.split(",") if part.strip().strip('"')]
            wm_class = parts[-1] if parts else ""
        elif "_NET_WM_WINDOW_TYPE" in line:
            wtype = line.strip()
    return title, wm_class, wtype


def window_meta(wid: str) -> tuple[str, str, str]:
    """Query `(title, wm_class, wtype)` for one X11 window id."""
    try:
        res = subprocess.run(
            ["xprop", "-id", wid, "_NET_WM_NAME", "WM_CLASS", "_NET_WM_WINDOW_TYPE"],
            text=True,
            capture_output=True,
            timeout=1.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "", "", ""
    if res.returncode != 0:
        return "", "", ""
    return parse_window_meta(res.stdout)


def is_excluded_window(title: str, wm_class: str, wtype: str) -> bool:
    """Return True for Translator's own windows and desktop/dock shell surfaces."""
    if title.strip() in EXCLUDED_TITLES:
        return True
    if wm_class.strip().lower() == "translator-ui":
        return True
    if "_NET_WM_WINDOW_TYPE_DESKTOP" in wtype or "_NET_WM_WINDOW_TYPE_DOCK" in wtype:
        return True
    return False


def choose_auto_window(candidates: list[tuple[str, str, str, str, bool]]) -> str | None:
    """Pick the topmost viewable non-excluded call app window, or None if none are open."""
    for wid, title, wm_class, wtype, viewable in candidates:
        if not viewable or is_excluded_window(title, wm_class, wtype):
            continue
        haystack = f"{title} {wm_class}".lower()
        if any(pattern in haystack for pattern in CALL_APP_PATTERNS):
            return f"x11:{wid}"
    return None


def auto_detect_source() -> str | None:
    """Find a running viewable call window automatically; returns None instead of root capture."""
    if not os.environ.get("DISPLAY"):
        return None
    candidates: list[tuple[str, str, str, str, bool]] = []
    for wid in stacking_windows():
        title, wm_class, wtype = window_meta(wid)
        if is_excluded_window(title, wm_class, wtype):
            continue
        info = query_window(wid)
        viewable = bool(info is not None and info.viewable and info.width >= 240 and info.height >= 180)
        candidates.append((wid, title, wm_class, wtype, viewable))
    return choose_auto_window(candidates)


def resolve_selection(
    sel: tuple[int, int, int, int],
    windows: list[tuple[WindowInfo, str, str, str]],
) -> str:
    """Bind a screen selection `(x, y, w, h)` to the topmost viewable window containing its center."""
    sx, sy, sw, sh = sel
    cx = sx + sw / 2.0
    cy = sy + sh / 2.0
    for win, title, wm_class, wtype in windows:
        if not win.viewable or is_excluded_window(title, wm_class, wtype):
            continue
        if win.x <= cx < (win.x + win.width) and win.y <= cy < (win.y + win.height):
            rx = max(0, sx - win.x)
            ry = max(0, sy - win.y)
            rw = min(win.width, sx + sw - win.x) - rx
            rh = min(win.height, sy + sh - win.y) - ry
            if rw >= 32 and rh >= 32:
                return f"x11:{win.wid}@{rx},{ry},{rw},{rh}"
            return f"region:{sx},{sy},{sw},{sh}"
    return f"region:{sx},{sy},{sw},{sh}"


def clip_capture_region(
    region: tuple[int, int, int, int],
    bounds: dict[str, int],
) -> dict[str, int] | None:
    """Clip a screen region against display bounds."""
    x, y, w, h = region
    b_left = int(bounds.get("left", 0))
    b_top = int(bounds.get("top", 0))
    b_right = b_left + int(bounds.get("width", 0))
    b_bottom = b_top + int(bounds.get("height", 0))

    left = max(b_left, int(x))
    top = max(b_top, int(y))
    right = min(b_right, int(x) + int(w))
    bottom = min(b_bottom, int(y) + int(h))
    clipped_w = right - left
    clipped_h = bottom - top
    if clipped_w < 32 or clipped_h < 32:
        return None
    return {"left": left, "top": top, "width": clipped_w, "height": clipped_h}


def clip_crop_to_window(
    crop: tuple[int, int, int, int],
    win_w: int,
    win_h: int,
) -> tuple[int, int, int, int] | None:
    """Clip a window-relative `(x, y, w, h)` crop against the current window size."""
    cx, cy, cw, ch = crop
    left = max(0, int(cx))
    top = max(0, int(cy))
    right = min(int(win_w), int(cx) + int(cw))
    bottom = min(int(win_h), int(cy) + int(ch))
    rw = right - left
    rh = bottom - top
    if rw < 32 or rh < 32:
        return None
    return left, top, rw, rh


def fit_output_size(w: int, h: int, max_w: int = 1280, max_h: int = 720) -> tuple[int, int]:
    """Scale `(w, h)` proportionally within `(max_w, max_h)`, never upscaling, even dimensions >= 2."""
    w = max(2, int(w))
    h = max(2, int(h))
    scale = min(1.0, float(max_w) / float(w), float(max_h) / float(h))
    out_w = max(2, (int(round(w * scale)) // 2) * 2)
    out_h = max(2, (int(round(h * scale)) // 2) * 2)
    return min(out_w, max_w - (max_w % 2)), min(out_h, max_h - (max_h % 2))


def build_x11grab_command(
    display: str,
    *,
    window_id: str | None,
    x: int,
    y: int,
    w: int,
    h: int,
    out_w: int,
    out_h: int,
    fps: int = 30,
) -> list[str]:
    """Build the ffmpeg x11grab command capturing either one X11 window or a root region."""
    return [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-f",
        "x11grab",
        "-draw_mouse",
        "0",
        "-framerate",
        str(int(fps)),
        *(["-window_id", window_id] if window_id else []),
        "-grab_x",
        str(int(x)),
        "-grab_y",
        str(int(y)),
        "-video_size",
        f"{int(w)}x{int(h)}",
        "-i",
        display,
        "-vf",
        f"scale={int(out_w)}:{int(out_h)}:flags=fast_bilinear",
        "-pix_fmt",
        "bgr24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]


class X11GrabStream:
    """Streaming subprocess wrapper reading scaled BGR24 frames from ffmpeg x11grab."""

    def __init__(self) -> None:
        self._proc: subprocess.Popen[bytes] | None = None
        self._out_w = 0
        self._out_h = 0

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self, cmd: list[str], out_w: int, out_h: int) -> None:
        self.stop()
        self._out_w = int(out_w)
        self._out_h = int(out_h)
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )

    def read_frame(self) -> np.ndarray | None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return None
        frame_bytes = self._out_w * self._out_h * 3
        if frame_bytes <= 0:
            return None
        chunks = bytearray()
        while len(chunks) < frame_bytes:
            chunk = proc.stdout.read(frame_bytes - len(chunks))
            if not chunk:
                return None
            chunks.extend(chunk)
        return np.frombuffer(chunks, dtype=np.uint8).reshape((self._out_h, self._out_w, 3)).copy()

    def stop(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass


def grab_root_frame() -> np.ndarray | None:
    """Capture one 1:1 BGR24 frame of the X11 root window via ffmpeg x11grab."""
    display = os.environ.get("DISPLAY")
    root_size = query_root_size()
    if not display or root_size is None:
        return None
    w, h = root_size
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-f",
        "x11grab",
        "-draw_mouse",
        "0",
        "-grab_x",
        "0",
        "-grab_y",
        "0",
        "-video_size",
        f"{w}x{h}",
        "-i",
        display,
        "-frames:v",
        "1",
        "-pix_fmt",
        "bgr24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    try:
        res = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    expected = w * h * 3
    if res.returncode != 0 or len(res.stdout) != expected:
        return None
    return np.frombuffer(res.stdout, dtype=np.uint8).reshape((h, w, 3)).copy()
