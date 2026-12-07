"""Authenticated UDS IPC client receiving control state & 24 kHz outgoing PCM from translator-daemon."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import socket
import struct
import threading
import time

import numpy as np

from timing import PcmTimelineBuffer

MSG_PCM_OUT = 1
MSG_CTRL_JSON = 2
MSG_TELEMETRY_JSON = 3


@dataclass(frozen=True, slots=True)
class ControlState:
    """Latest runtime video control snapshot received from translator-daemon."""

    camera_enabled: bool = False
    lipsync_enabled: bool = False
    camera_device: str = "/dev/video0"
    virtual_camera_device: str = "/dev/video42"
    monitor_enabled: bool = False
    monitor_source: str | None = None
    microphone_delay_ms: int = 0
    speaker_delay_ms: int = 0

    @classmethod
    def from_json_dict(cls, raw: dict) -> "ControlState":
        return cls(
            camera_enabled=bool(raw.get("camera_enabled", False)),
            lipsync_enabled=bool(raw.get("lipsync_enabled", False)),
            camera_device=str(raw.get("camera_device") or "/dev/video0"),
            virtual_camera_device=str(raw.get("virtual_camera_device") or "/dev/video42"),
            monitor_enabled=bool(raw.get("monitor_enabled", False)),
            monitor_source=raw.get("monitor_source"),
            microphone_delay_ms=int(raw.get("microphone_delay_ms", 0)),
            speaker_delay_ms=int(raw.get("speaker_delay_ms", 0)),
        )


def _recv_exact(sock: socket.socket, size: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < size:
        part = sock.recv(size - len(chunks))
        if not part:
            raise EOFError("UDS connection closed")
        chunks.extend(part)
    return bytes(chunks)


class VideoIpcClient:
    """Background UDS client maintaining authenticated stream with translator-daemon."""

    def __init__(
        self,
        socket_path: Path | str,
        token_path: Path | str,
        pcm_buffer: PcmTimelineBuffer | None = None,
        reconnect_delay_s: float = 0.25,
    ) -> None:
        self.socket_path = Path(socket_path)
        self.token_path = Path(token_path)
        self.pcm_buffer = pcm_buffer
        self.reconnect_delay_s = float(reconnect_delay_s)

        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._state = ControlState()
        self._sock: socket.socket | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def state(self) -> ControlState:
        with self._lock:
            return self._state

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="video-ipc-client", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._write_lock:
            if self._sock is not None:
                try:
                    self._sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    self._sock.close()
                except OSError:
                    pass
                self._sock = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def send_telemetry(
        self,
        worker: str,
        state: str,
        active_fps: int | None = None,
        active_resolution: str | None = None,
        error_code: str | None = None,
    ) -> bool:
        payload = json.dumps(
            {
                "worker": worker,
                "state": state,
                "active_fps": active_fps,
                "active_resolution": active_resolution,
                "error_code": error_code,
            }
        ).encode("utf-8")
        frame = struct.pack("<IB", 1 + len(payload), MSG_TELEMETRY_JSON) + payload
        with self._write_lock:
            if self._sock is None:
                return False
            try:
                self._sock.sendall(frame)
                return True
            except OSError:
                return False

    def _connect_and_handshake(self) -> socket.socket:
        token = self.token_path.read_text(encoding="utf-8").strip()
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.connect(str(self.socket_path))
        sock.sendall(f"AUTH {token}\n".encode("ascii"))

        line = bytearray()
        while not line.endswith(b"\n"):
            ch = sock.recv(1)
            if not ch:
                sock.close()
                raise EOFError("handshake closed before OK")
            line.extend(ch)
            if len(line) > 64:
                sock.close()
                raise ValueError("oversized handshake response")
        if line != b"OK\n":
            sock.close()
            raise PermissionError(f"rejected UDS handshake: {bytes(line)!r}")
        return sock

    def _run(self) -> None:
        while not self._stop.is_set():
            sock: socket.socket | None = None
            try:
                sock = self._connect_and_handshake()
                with self._write_lock:
                    self._sock = sock
                while not self._stop.is_set():
                    hdr = _recv_exact(sock, 5)
                    total_len, msg_type = struct.unpack("<IB", hdr)
                    if total_len < 1 or total_len > 2 * 1024 * 1024:
                        raise ValueError(f"invalid IPC frame length: {total_len}")
                    payload = _recv_exact(sock, total_len - 1)
                    self._handle_message(msg_type, payload)
            except (OSError, EOFError, ValueError, PermissionError):
                pass
            finally:
                with self._write_lock:
                    if self._sock is sock:
                        self._sock = None
                    if sock is not None:
                        try:
                            sock.close()
                        except OSError:
                            pass
            if not self._stop.is_set():
                self._stop.wait(self.reconnect_delay_s)

    def _handle_message(self, msg_type: int, payload: bytes) -> None:
        if msg_type == MSG_CTRL_JSON:
            raw = json.loads(payload.decode("utf-8"))
            next_state = ControlState.from_json_dict(raw)
            with self._lock:
                self._state = next_state
        elif msg_type == MSG_PCM_OUT and len(payload) >= 16:
            playout_end_ns, _sample_rate_hz, mic_delay_ms = struct.unpack("<QII", payload[:16])
            with self._lock:
                self._state = ControlState(
                    camera_enabled=self._state.camera_enabled,
                    lipsync_enabled=self._state.lipsync_enabled,
                    camera_device=self._state.camera_device,
                    virtual_camera_device=self._state.virtual_camera_device,
                    monitor_enabled=self._state.monitor_enabled,
                    monitor_source=self._state.monitor_source,
                    microphone_delay_ms=int(mic_delay_ms),
                    speaker_delay_ms=self._state.speaker_delay_ms,
                )
            if self.pcm_buffer is not None and len(payload) > 16:
                pcm_i16 = np.frombuffer(payload[16:], dtype="<i2")
                self.pcm_buffer.push_chunk(pcm_i16, playout_end_ns=playout_end_ns)
