"""Zero-CUDA fullscreen 1:1 interactive X11 region selector binding crops to windows."""

from __future__ import annotations

import json
import time

import cv2

import x11grab


def select_region_json() -> dict[str, object]:
    screenshot = x11grab.grab_root_frame()
    if screenshot is None:
        return {"selected": False}

    preview = screenshot.copy()
    cv2.rectangle(preview, (24, 24), (min(preview.shape[1] - 24, 780), 72), (18, 22, 28), -1)
    cv2.putText(
        preview,
        "Drag to select area | Enter/Space = OK | Esc/C = cancel",
        (36, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (225, 240, 255),
        2,
        cv2.LINE_AA,
    )

    win = "Select Monitor Region"
    height, width = preview.shape[:2]
    cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
    cv2.imshow(win, preview)
    cv2.waitKey(50)
    cv2.moveWindow(win, 0, 0)
    cv2.resizeWindow(win, width, height)
    deadline = time.monotonic() + 3.0
    while True:
        # Mutter may drop a fullscreen request sent before the window is mapped; retry until applied.
        cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.waitKey(50)
        _, _, shown_w, shown_h = cv2.getWindowImageRect(win)
        if (shown_w >= width and shown_h >= height) or time.monotonic() >= deadline:
            break
    rx, ry, rw, rh = cv2.selectROI(
        win, preview, showCrosshair=True, fromCenter=False, printNotice=False
    )
    cv2.destroyAllWindows()
    cv2.waitKey(1)

    if rw < 32 or rh < 32:
        return {"selected": False}

    windows = []
    for wid in x11grab.stacking_windows():
        info = x11grab.query_window(wid)
        if info is None:
            continue
        title, wm_class, wtype = x11grab.window_meta(wid)
        windows.append((info, title, wm_class, wtype))

    source = x11grab.resolve_selection((int(rx), int(ry), int(rw), int(rh)), windows)
    return {"selected": True, "source": source}


def main() -> int:
    print(json.dumps(select_region_json()), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
