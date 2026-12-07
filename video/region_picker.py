"""Zero-CUDA fullscreen 1:1 interactive X11 region selector binding crops to windows.

Uses an override-redirect Tk window that bypasses the window manager, so the
screenshot is always shown at 0,0 with 1:1 pixels (Mutter intermittently drops
OpenCV HighGUI fullscreen requests).
"""

from __future__ import annotations

import base64
import json

import cv2
import numpy as np

import x11grab

WINDOW_TITLE = "Select Monitor Region"
MIN_SELECTION_PX = 32
HINT = "Drag to select area | Enter/Space = OK | Esc = cancel"


def normalize_drag(start: tuple[int, int], end: tuple[int, int]) -> tuple[int, int, int, int]:
    (x1, y1), (x2, y2) = start, end
    return min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1)


def run_selector(preview: np.ndarray) -> tuple[int, int, int, int] | None:
    import tkinter as tk

    height, width = preview.shape[:2]
    ok, png = cv2.imencode(".png", preview, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        return None
    root = tk.Tk()
    root.title(WINDOW_TITLE)
    root.overrideredirect(True)
    root.geometry(f"{width}x{height}+0+0")
    image = tk.PhotoImage(data=base64.b64encode(png.tobytes()))
    canvas = tk.Canvas(root, width=width, height=height, highlightthickness=0, cursor="crosshair")
    canvas.pack()
    canvas.create_image(0, 0, image=image, anchor="nw")
    state: dict[str, object] = {"start": None, "end": None, "rect": None, "result": None}

    def press(event: tk.Event) -> None:
        state["start"] = state["end"] = (event.x, event.y)
        if state["rect"] is not None:
            canvas.delete(state["rect"])
        state["rect"] = canvas.create_rectangle(
            event.x, event.y, event.x, event.y, outline="#00ff66", width=2
        )

    def drag(event: tk.Event) -> None:
        if state["start"] is None:
            return
        state["end"] = (event.x, event.y)
        canvas.coords(state["rect"], *state["start"], event.x, event.y)

    def confirm(_event: object = None) -> None:
        if state["start"] is not None:
            state["result"] = normalize_drag(state["start"], state["end"])
        root.destroy()

    def grab(attempt: int = 0) -> None:
        try:
            root.grab_set_global()
            root.focus_force()
        except tk.TclError:
            if attempt < 40:
                root.after(50, grab, attempt + 1)

    canvas.bind("<ButtonPress-1>", press)
    canvas.bind("<B1-Motion>", drag)
    for key in ("<Return>", "<KP_Enter>", "<space>"):
        root.bind(key, confirm)
    root.bind("<Escape>", lambda _event: root.destroy())
    root.lift()
    root.after(30, grab)
    root.mainloop()
    return state["result"]  # type: ignore[return-value]


def select_region_json() -> dict[str, object]:
    screenshot = x11grab.grab_root_frame()
    if screenshot is None:
        return {"selected": False}

    preview = screenshot.copy()
    cv2.rectangle(preview, (24, 24), (min(preview.shape[1] - 24, 780), 72), (18, 22, 28), -1)
    cv2.putText(preview, HINT, (36, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (225, 240, 255), 2, cv2.LINE_AA)

    rect = run_selector(preview)
    if rect is None or rect[2] < MIN_SELECTION_PX or rect[3] < MIN_SELECTION_PX:
        return {"selected": False}

    windows = []
    for wid in x11grab.stacking_windows():
        info = x11grab.query_window(wid)
        if info is None:
            continue
        title, wm_class, wtype = x11grab.window_meta(wid)
        windows.append((info, title, wm_class, wtype))

    source = x11grab.resolve_selection(tuple(int(v) for v in rect), windows)
    return {"selected": True, "source": source}


def main() -> int:
    print(json.dumps(select_region_json()), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
