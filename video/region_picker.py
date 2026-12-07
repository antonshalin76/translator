"""Zero-CUDA interactive X11 screen region selector returning region:x,y,w,h JSON."""

from __future__ import annotations

import json

import cv2
import numpy as np


def select_region_json() -> dict[str, object]:
    import mss

    with mss.mss() as sct:
        desktop = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
        raw = np.asarray(sct.grab(desktop), dtype=np.uint8)[:, :, :3].copy()

    orig_h, orig_w = raw.shape[:2]
    max_preview_w = 1600
    scale = min(1.0, max_preview_w / float(orig_w))
    preview = (
        cv2.resize(raw, (int(orig_w * scale), int(orig_h * scale)), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else raw
    )
    win = "Select Monitor Region (Enter=OK, Esc=Cancel)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    rx, ry, rw, rh = cv2.selectROI(win, preview, showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()

    if rw < 32 or rh < 32:
        return {"selected": False}
    x = int(desktop["left"]) + round(rx / scale)
    y = int(desktop["top"]) + round(ry / scale)
    w = round(rw / scale)
    h = round(rh / scale)
    return {"selected": True, "source": f"region:{x},{y},{w},{h}"}


def main() -> int:
    print(json.dumps(select_region_json()), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
