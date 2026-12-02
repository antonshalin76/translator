from uuid import UUID, uuid4

import pytest

from translator_sidecar.provider_contract import (
    DEFAULT_GEMINI_MODEL_ID,
    AudioDirection,
    CancelReason,
    CancelUtterance,
    CloseProviderSession,
    CloseRequestReason,
    OpenProviderSession,
    PcmFormat,
    PrivacySafeProviderError,
    ProviderId,
    ProviderInputFrame,
    SafeErrorCode,
    SampleFormat,
    UpdateDebugText,
    UtteranceOutcome,
)
from translator_sidecar.provider_engine import (
    MockInjection,
    ProviderEngine,
    ProviderProtocolError,
)


def open_request(
    direction: AudioDirection,
    *,
    debug_text_enabled: bool = False,
    frame_duration_ms: int = 100,
) -> OpenProviderSession:
    target = "en" if direction is AudioDirection.MICROPHONE else "ru"
    return OpenProviderSession(
        session_id=uuid4(),
        provider_id=ProviderId.GEMINI,
        model_id=DEFAULT_GEMINI_MODEL_ID,
        direction_id=direction,
        target_language_code=target,
        echo_target_language=False,
        requested_input_format=PcmFormat(
            sample_rate_hz=16_000,
            channels=1,
            sample_format=SampleFormat.S16LE,
            frame_duration_ms=frame_duration_ms,
        ),
        requested_output_format=PcmFormat(
            sample_rate_hz=24_000,
            channels=1,
            sample_format=SampleFormat.S16LE,
            frame_duration_ms=frame_duration_ms,
        ),
        debug_text_enabled=debug_text_enabled,
    )


def frame(
    session: OpenProviderSession,
    *,
    sequence: int,
    capture_monotonic_ns: int,
    utterance_id: UUID | None = None,
    end_of_utterance: bool = True,
) -> ProviderInputFrame:
    pcm_format = session.requested_input_format
    sample_count = (
        pcm_format.sample_rate_hz
        * pcm_format.channels
        * pcm_format.frame_duration_ms
        // 1000
    )
    return ProviderInputFrame(
        session_id=session.session_id,
        direction_id=session.direction_id,
        stream_id=UUID(int=1 if session.direction_id is AudioDirection.MICROPHONE else 2),
        utterance_id=utterance_id or uuid4(),
        sequence=sequence,
        capture_monotonic_ns=capture_monotonic_ns,
        sample_rate_hz=pcm_format.sample_rate_hz,
        channels=pcm_format.channels,
        sample_format=pcm_format.sample_format,
        frame_duration_ms=pcm_format.frame_duration_ms,
        target_language_code=session.target_language_code,
        end_of_utterance=end_of_utterance,
        pcm=b"\x01\x02" * sample_count,
    )


def test_two_sessions_keep_direction_queues_and_asymmetric_rates_independent() -> None:
    engine = ProviderEngine()
    microphone = open_request(AudioDirection.MICROPHONE)
    speaker = open_request(AudioDirection.SPEAKER)

    microphone_opened = engine.open_session(microphone)
    speaker_opened = engine.open_session(speaker)

    assert microphone_opened.negotiated_input_format.sample_rate_hz == 16_000
    assert microphone_opened.negotiated_output_format.sample_rate_hz == 24_000
    assert microphone_opened.capabilities.cloud_egress is True
    assert speaker_opened.event_sequence == 1

    assert (
        engine.enqueue_frame(
            frame(microphone, sequence=0, capture_monotonic_ns=0), now_ns=0
        )
        is None
    )
    assert engine.queue_state(microphone.session_id).provider_input_buffered_ms == 100
    assert engine.queue_state(speaker.session_id).provider_input_buffered_ms == 0

    engine.process_next(microphone.session_id, now_ns=0)
    microphone_events = engine.drain_output(microphone.session_id, now_ns=0)
    audio = microphone_events[0]
    assert audio.sample_rate_hz == 24_000
    assert len(audio.pcm) == 24_000 * 2 * 100 // 1000


def test_input_and_output_queues_are_bounded_by_buffered_duration() -> None:
    engine = ProviderEngine()
    request = open_request(AudioDirection.MICROPHONE)
    opened = engine.open_session(request)

    for sequence in range(8):
        assert (
            engine.enqueue_frame(
                frame(request, sequence=sequence, capture_monotonic_ns=0),
                now_ns=0,
            )
            is None
        )
    overflow_events = engine.enqueue_frame(
        frame(request, sequence=8, capture_monotonic_ns=0),
        now_ns=0,
    )
    assert isinstance(overflow_events, tuple)
    overflow, overflow_final = overflow_events
    assert isinstance(overflow, PrivacySafeProviderError)
    assert overflow.code is SafeErrorCode.QUEUE_OVERFLOW
    assert overflow_final.outcome is UtteranceOutcome.DROPPED
    assert overflow.event_sequence > opened.event_sequence


def test_cancel_and_debug_toggle() -> None:
    engine = ProviderEngine(injection=MockInjection(transcript="src", translation="dst"))
    request = open_request(AudioDirection.MICROPHONE, debug_text_enabled=False)
    engine.open_session(request)
    uid = uuid4()
    engine.enqueue_frame(
        frame(request, sequence=0, capture_monotonic_ns=0, utterance_id=uid),
        now_ns=0,
    )
    assert engine.process_next(request.session_id, now_ns=0) == ()

    engine.update_debug_text(UpdateDebugText(session_id=request.session_id, enabled=True))
    uid2 = uuid4()
    engine.enqueue_frame(
        frame(request, sequence=1, capture_monotonic_ns=0, utterance_id=uid2),
        now_ns=0,
    )
    events = engine.process_next(request.session_id, now_ns=0)
    assert len(events) == 2

    uid3 = uuid4()
    engine.enqueue_frame(
        frame(request, sequence=2, capture_monotonic_ns=0, utterance_id=uid3),
        now_ns=0,
    )
    cancelled = engine.cancel_utterance(
        CancelUtterance(
            session_id=request.session_id,
            direction_id=request.direction_id,
            utterance_id=uid3,
            reason=CancelReason.USER_INTERRUPT,
        )
    )
    assert cancelled.outcome is UtteranceOutcome.CANCELLED

    closed = engine.close_session(
        CloseProviderSession(
            session_id=request.session_id,
            reason=CloseRequestReason.USER_STOP,
        )
    )
    assert closed.session_id == request.session_id
    with pytest.raises(ProviderProtocolError, match="session_terminal"):
        engine.queue_state(request.session_id)
