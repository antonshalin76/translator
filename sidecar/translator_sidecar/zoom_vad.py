"""Minimal stdin-line shim forwarding Zoom voice events to VadObserver."""

from __future__ import annotations

import base64
import binascii
import sys
from collections.abc import Callable
from typing import Any, BinaryIO

ALLOWED_DIRECTIONS = frozenset({"zoom-1", "zoom-2", "zoom-3"})
MAX_LINE_BYTES = 256 * 1024
JOIN_TIMEOUT_SECONDS = 2.0


def _default_observer_factory(direction: str) -> Any:
    from translator_sidecar.vad import VadObserver

    return VadObserver(direction)


def run(
    direction: str,
    stdin: BinaryIO | None = None,
    observer_factory: Callable[[str], Any] | None = None,
    join_timeout: float = JOIN_TIMEOUT_SECONDS,
) -> int:
    if direction not in ALLOWED_DIRECTIONS:
        return 2
    stream = sys.stdin.buffer if stdin is None else stdin
    factory = _default_observer_factory if observer_factory is None else observer_factory
    try:
        observer = factory(direction)
    except Exception:
        return 1

    status = 0
    incomplete = None
    try:
        while True:
            raw = stream.readline(MAX_LINE_BYTES)
            if not raw:
                break
            if len(raw) >= MAX_LINE_BYTES and not raw.endswith(b"\n"):
                status = 1
                break
            line = raw.rstrip(b"\r\n")
            if not line:
                continue
            if line == b"t":
                observer.transcript()
            elif line.startswith(b"u "):
                count = line[2:]
                if len(count) > 16 or not count.isdigit() or not 0 < int(count) < 2**53:
                    status = 1
                    break
                observer.unclassified_transcripts(int(count))
            elif line == b"r":
                observer.reset()
            elif line.startswith(b"a "):
                try:
                    pcm = base64.b64decode(line[2:], validate=True)
                except (binascii.Error, ValueError):
                    status = 1
                    break
                if pcm and len(pcm) % 2 == 0:
                    observer.audio(pcm)
            elif line.startswith(b"x "):
                _, samples, markers = line.split()
                if not samples.isdigit() or not markers.isdigit() or int(markers) > 17:
                    status = 1
                else:
                    incomplete = int(samples), int(markers)
                break
            else:
                status = 1
                break
    except Exception:
        status = 1
    finally:
        try:
            if incomplete is None:
                observer.close()
            else:
                observer.close(incomplete=incomplete)
        except Exception:
            status = 1
        try:
            observer.join(join_timeout)
        except Exception:
            status = 1
    return status


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        return 2
    return run(args[0])


if __name__ == "__main__":
    raise SystemExit(main())
