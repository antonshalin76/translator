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
HINT = "Выделите область мышью · Enter = OK · Esc / ПКМ = Отмена"


def clamp_point(x: int, y: int, width: int, height: int) -> tuple[int, int]:
    return max(0, min(int(width), int(x))), max(0, min(int(height), int(y)))


def normalize_drag(start: tuple[int, int], end: tuple[int, int]) -> tuple[int, int, int, int]:
    (x1, y1), (x2, y2) = start, end
    return min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1)


def snapshot_windows() -> list[tuple[x11grab.WindowInfo, str, str, str]]:
    windows: list[tuple[x11grab.WindowInfo, str, str, str]] = []
    for wid in x11grab.stacking_windows():
        info = x11grab.query_window(wid)
        if info is None:
            continue
        title, wm_class, wtype = x11grab.window_meta(wid)
        windows.append((info, title, wm_class, wtype))
    return windows


def run_selector(preview: np.ndarray) -> tuple[int, int, int, int] | None:
    import tkinter as tk

    height, width = preview.shape[:2]
    ok, png = cv2.imencode(".png", preview, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError("failed to encode root screenshot")

    root = tk.Tk()
    root.title(WINDOW_TITLE)
    root.overrideredirect(True)
    root.geometry(f"{width}x{height}+0+0")
    image = tk.PhotoImage(data=base64.b64encode(png.tobytes()))
    canvas = tk.Canvas(root, width=width, height=height, highlightthickness=0, cursor="crosshair")
    canvas.pack()
    canvas.create_image(0, 0, image=image, anchor="nw")

    toolbar = tk.Frame(
        root,
        bg="#12161c",
        padx=12,
        pady=8,
        highlightthickness=1,
        highlightbackground="#384452",
    )
    toolbar.place(relx=0.5, y=16, anchor="n")
    tk.Label(
        toolbar,
        text=HINT,
        bg="#12161c",
        fg="#e1f0ff",
        font=("Sans", 11, "bold"),
    ).pack(side="left", padx=(0, 12))

    state: dict[str, object] = {
        "start": None,
        "end": None,
        "rect_outer": None,
        "rect_inner": None,
        "badge_bg": None,
        "badge_text": None,
        "result": None,
    }

    def current_rect() -> tuple[int, int, int, int] | None:
        if state["start"] is None or state["end"] is None:
            return None
        return normalize_drag(state["start"], state["end"])  # type: ignore[arg-type]

    def valid_rect(rect: tuple[int, int, int, int] | None) -> bool:
        return rect is not None and rect[2] >= MIN_SELECTION_PX and rect[3] >= MIN_SELECTION_PX

    def redraw() -> None:
        rect = current_rect()
        apply_btn.config(state="normal" if valid_rect(rect) else "disabled")
        if rect is None:
            return
        x1, y1 = state["start"]  # type: ignore[misc]
        x2, y2 = state["end"]  # type: ignore[misc]
        rx, ry, rw, rh = rect
        if state["rect_outer"] is None:
            state["rect_outer"] = canvas.create_rectangle(x1, y1, x2, y2, outline="#000000", width=4)
            state["rect_inner"] = canvas.create_rectangle(x1, y1, x2, y2, outline="#00ff66", width=2)
        else:
            canvas.coords(state["rect_outer"], x1, y1, x2, y2)
            canvas.coords(state["rect_inner"], x1, y1, x2, y2)

        badge_y = ry - 24 if ry >= 28 else ry + 6
        label_text = f"{rw}x{rh}"
        if state["badge_bg"] is None:
            state["badge_bg"] = canvas.create_rectangle(rx, badge_y, rx + 96, badge_y + 20, fill="#12161c", outline="#00ff66", width=1)
            state["badge_text"] = canvas.create_text(
                rx + 48,
                badge_y + 10,
                text=label_text,
                fill="#00ff66",
                font=("Sans", 10, "bold"),
            )
        else:
            canvas.coords(state["badge_bg"], rx, badge_y, rx + 96, badge_y + 20)
            canvas.coords(state["badge_text"], rx + 48, badge_y + 10)
            canvas.itemconfigure(state["badge_text"], text=label_text)

    def press(event: tk.Event) -> None:
        pt = clamp_point(event.x_root, event.y_root, width, height)
        state["start"] = pt
        state["end"] = pt
        redraw()

    def drag(event: tk.Event) -> None:
        if state["start"] is None:
            return
        state["end"] = clamp_point(event.x_root, event.y_root, width, height)
        redraw()

    def confirm(_event: object = None) -> None:
        rect = current_rect()
        if not valid_rect(rect):
            return
        state["result"] = rect
        root.destroy()

    def cancel(_event: object = None) -> None:
        state["result"] = None
        root.destroy()

    apply_btn = tk.Button(
        toolbar,
        text="Применить",
        command=confirm,
        state="disabled",
        bg="#27614a",
        fg="#ffffff",
        activebackground="#30785b",
        activeforeground="#ffffff",
        disabledforeground="#7d8b95",
        relief="flat",
        padx=10,
        pady=3,
    )
    apply_btn.pack(side="left", padx=(0, 8))

    tk.Button(
        toolbar,
        text="Отмена",
        command=cancel,
        bg="#2d3642",
        fg="#e1f0ff",
        activebackground="#3c4857",
        activeforeground="#ffffff",
        relief="flat",
        padx=10,
        pady=3,
    ).pack(side="left")

    def grab(attempt: int = 0) -> None:
        try:
            root.grab_set_global()
            root.focus_force()
        except tk.TclError:
            if attempt < 40:
                root.after(50, grab, attempt + 1)

    canvas.bind("<ButtonPress-1>", press)
    canvas.bind("<B1-Motion>", drag)
    canvas.bind("<ButtonRelease-1>", drag)
    canvas.bind("<Button-3>", cancel)
    root.bind("<Button-3>", cancel)
    for key in ("<Return>", "<KP_Enter>", "<space>"):
        root.bind(key, confirm)
    root.bind("<Escape>", cancel)
    root.lift()
    root.after(30, grab)
    root.mainloop()
    return state["result"]  # type: ignore[return-value]


def select_region_json() -> dict[str, object]:
    screenshot = x11grab.grab_root_frame()
    if screenshot is None:
        raise RuntimeError("failed to capture X11 root screenshot")

    # Snapshot window stacking alongside the frozen screenshot before opening any overlay.
    windows = snapshot_windows()

    rect = run_selector(screenshot)
    if rect is None or rect[2] < MIN_SELECTION_PX or rect[3] < MIN_SELECTION_PX:
        return {"selected": False}

    source = x11grab.resolve_selection(tuple(int(v) for v in rect), windows)
    return {"selected": True, "source": source}


def main() -> int:
    print(json.dumps(select_region_json()), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
