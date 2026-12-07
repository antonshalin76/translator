"""Single-face landmark tracking, EMA stabilization, and feathered jaw mask generation."""

from __future__ import annotations

from dataclasses import dataclass
import functools
import math
from pathlib import Path
from typing import Callable, Sequence

import cv2
import numpy as np

DEFAULT_LANDMARKER_PATH = Path.home() / ".local/share/translator/musetalk/mediapipe/face_landmarker.task"


@dataclass(frozen=True, slots=True)
class FaceObservation:
    """Single detected face bounding box (x1, y1, x2, y2), yaw angle, and confidence."""

    box: tuple[float, float, float, float]
    yaw_deg: float
    confidence: float


@dataclass(frozen=True, slots=True)
class TrackedFace:
    """Stabilized ROI box and feathered lower-face mask, or inactive bypass."""

    box: tuple[int, int, int, int] | None
    mask: np.ndarray | None
    confidence: float
    yaw_deg: float
    active: bool


@functools.lru_cache(maxsize=32)
def build_feathered_jaw_mask(height: int, width: int) -> np.ndarray:
    """Builds a cached, bounded read-only [0, 1] float32 lower-face/jaw elliptical alpha mask."""
    h = max(1, int(height))
    w = max(1, int(width))
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    cy = 0.63 * (h - 1)
    cx = 0.50 * (w - 1)
    ry = max(1.0, 0.30 * h)
    rx = max(1.0, 0.34 * w)
    dist = np.sqrt(np.square((ys - cy) / ry) + np.square((xs - cx) / rx))
    t = np.clip((dist - 0.55) / 0.45, 0.0, 1.0)
    mask = (0.5 * (1.0 + np.cos(np.pi * t))).astype(np.float32)
    mask.setflags(write=False)
    return mask


class MediaPipeFaceDetector:
    """MediaPipe Tasks FaceLandmarker detector returning tight padded face boxes and 3D yaw."""

    def __init__(
        self,
        model_path: Path | str = DEFAULT_LANDMARKER_PATH,
        max_num_faces: int = 2,
        min_confidence: float = 0.5,
    ) -> None:
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision
        import mediapipe as mp

        resolved = Path(model_path).expanduser()
        if not resolved.is_file():
            raise FileNotFoundError(f"missing MediaPipe face landmarker bundle: {resolved}")

        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(resolved)),
            num_faces=int(max_num_faces),
            min_face_detection_confidence=float(min_confidence),
            min_face_presence_confidence=float(min_confidence),
            output_facial_transformation_matrixes=True,
        )
        self._mp = mp
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def __call__(self, frame_bgr: np.ndarray) -> list[FaceObservation]:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)

        observations: list[FaceObservation] = []
        matrices = result.facial_transformation_matrixes or []
        for idx, landmarks in enumerate(result.face_landmarks or []):
            xs = [lm.x * w for lm in landmarks]
            ys = [lm.y * h for lm in landmarks]
            if not xs or not ys:
                continue
            x1, x2 = min(xs), max(xs)
            y1, y2 = min(ys), max(ys)
            face_w = x2 - x1
            face_h = y2 - y1
            side = max(face_w, face_h) * 1.18
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2) + 0.04 * face_h
            yaw_deg = 0.0
            if idx < len(matrices):
                rot = np.asarray(matrices[idx], dtype=np.float32)
                sin_yaw = max(-1.0, min(1.0, float(-rot[2, 0])))
                yaw_deg = math.degrees(math.asin(sin_yaw))
            observations.append(
                FaceObservation(
                    box=(cx - 0.5 * side, cy - 0.5 * side, cx + 0.5 * side, cy + 0.5 * side),
                    yaw_deg=yaw_deg,
                    confidence=0.95,
                )
            )
        return observations


class LandmarkFaceTracker:
    """Single-face EMA-smoothed tracker that bypasses synthesis on multi-face or extreme yaw."""

    def __init__(
        self,
        detector: Callable[[np.ndarray], Sequence[FaceObservation]] | None = None,
        model_path: Path | str = DEFAULT_LANDMARKER_PATH,
        ema_alpha: float = 0.35,
        max_yaw_deg: float = 35.0,
        detect_every: int = 1,
    ) -> None:
        self._detector = detector if detector is not None else MediaPipeFaceDetector(model_path=model_path)
        self.ema_alpha = max(0.01, min(1.0, float(ema_alpha)))
        self.max_yaw_deg = float(max_yaw_deg)
        self.detect_every = max(1, int(detect_every))
        self._ema_box: tuple[float, float, float, float] | None = None
        self._last_obs: Sequence[FaceObservation] = ()
        self._frame_count = 0
        self._last_shape: tuple[int, int] | None = None

    def reset(self) -> None:
        self._ema_box = None
        self._last_obs = ()
        self._frame_count = 0
        self._last_shape = None

    def track(self, frame_bgr: np.ndarray) -> TrackedFace:
        shape = (int(frame_bgr.shape[0]), int(frame_bgr.shape[1]))
        if self._last_shape is not None and shape != self._last_shape:
            self.reset()
        self._last_shape = shape
        if self._frame_count % self.detect_every == 0 or not self._last_obs:
            self._last_obs = self._detector(frame_bgr)
        self._frame_count += 1

        if len(self._last_obs) != 1:
            self._ema_box = None
            return TrackedFace(box=None, mask=None, confidence=0.0, yaw_deg=0.0, active=False)

        obs = self._last_obs[0]
        if abs(obs.yaw_deg) > self.max_yaw_deg:
            self._ema_box = None
            return TrackedFace(
                box=None,
                mask=None,
                confidence=obs.confidence,
                yaw_deg=obs.yaw_deg,
                active=False,
            )

        if self._ema_box is None:
            smoothed = tuple(float(v) for v in obs.box)
        else:
            a = self.ema_alpha
            smoothed = tuple((1.0 - a) * prev + a * cur for prev, cur in zip(self._ema_box, obs.box))
        self._ema_box = (smoothed[0], smoothed[1], smoothed[2], smoothed[3])

        h, w = frame_bgr.shape[:2]
        x1 = max(0, min(w - 2, round(smoothed[0])))
        y1 = max(0, min(h - 2, round(smoothed[1])))
        x2 = max(x1 + 2, min(w, round(smoothed[2])))
        y2 = max(y1 + 2, min(h, round(smoothed[3])))
        mask = build_feathered_jaw_mask(y2 - y1, x2 - x1)
        return TrackedFace(
            box=(x1, y1, x2, y2),
            mask=mask,
            confidence=obs.confidence,
            yaw_deg=obs.yaw_deg,
            active=True,
        )
