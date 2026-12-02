use translator_core::{DEFAULT_GEMINI_MODEL_ID, TargetLanguageCode};
use translator_daemon::{
    CANCEL_FINAL_TIMEOUT, CLOSE_ACK_TIMEOUT, MAX_RECEIVE_BUFFERED_MS, ProviderAudioWatchdog,
    ProviderStreamCoordinator, WatchdogAction, WatchdogError,
};
use translator_ipc::{
    ProviderSessionContract, ProviderValidationError,
    provider::{
        AudioDirection, PcmFormat, ProviderAudioDelta, ProviderCapabilities, ProviderEvent,
        ProviderId, ProviderLatency, ProviderSessionClosed, ProviderSessionOpened,
        ProviderTranscriptDelta, ProviderUtteranceFinal, SampleFormat, SessionCloseReason,
        UtteranceOutcome, provider_event,
    },
};
use uuid::Uuid;

const NS_PER_MS: u64 = 1_000_000;

fn pcm_format(sample_rate_hz: u32) -> PcmFormat {
    PcmFormat {
        sample_rate_hz,
        channels: 1,
        sample_format: SampleFormat::S16le.into(),
        frame_duration_ms: 20,
    }
}

fn provider_contract(session_id: Uuid, stream_id: Uuid) -> ProviderSessionContract {
    ProviderSessionContract {
        session_id,
        stream_id,
        provider_id: ProviderId::Gemini,
        direction_id: AudioDirection::Microphone,
        target_language_code: TargetLanguageCode::try_new("en").unwrap(),
        echo_target_language: false,
        model_id: Some(DEFAULT_GEMINI_MODEL_ID.to_owned()),
        input_format: pcm_format(16_000),
        output_format: pcm_format(24_000),
        debug_text_enabled: false,
    }
}

fn opened(session_id: Uuid) -> ProviderEvent {
    ProviderEvent {
        event: Some(provider_event::Event::SessionOpened(
            ProviderSessionOpened {
                schema_version: "translator.provider.session_opened.v1".into(),
                session_id: session_id.to_string(),
                direction_id: AudioDirection::Microphone.into(),
                negotiated_input_format: Some(pcm_format(16_000)),
                negotiated_output_format: Some(pcm_format(24_000)),
                capabilities: Some(ProviderCapabilities {
                    audio_output: true,
                    transcript_delta: true,
                    translation_delta: true,
                    cancellation: true,
                    cloud_egress: true,
                }),
                event_sequence: 1,
            },
        )),
    }
}

fn audio_delta(
    session_id: Uuid,
    stream_id: Uuid,
    utterance_id: Uuid,
    sequence: u64,
    event_sequence: u64,
    now_ns: u64,
) -> ProviderEvent {
    ProviderEvent {
        event: Some(provider_event::Event::AudioDelta(ProviderAudioDelta {
            schema_version: "translator.provider.audio_delta.v1".into(),
            session_id: session_id.to_string(),
            direction_id: AudioDirection::Microphone.into(),
            stream_id: stream_id.to_string(),
            utterance_id: utterance_id.to_string(),
            sequence,
            event_sequence,
            provider_monotonic_ns: now_ns,
            sample_rate_hz: 24_000,
            channels: 1,
            sample_format: SampleFormat::S16le.into(),
            frame_duration_ms: 20,
            pcm: vec![(sequence % 250) as u8; 960],
        })),
    }
}

fn transcript_delta(
    session_id: Uuid,
    stream_id: Uuid,
    utterance_id: Uuid,
    event_sequence: u64,
    text: &str,
) -> ProviderEvent {
    ProviderEvent {
        event: Some(provider_event::Event::TranscriptDelta(
            ProviderTranscriptDelta {
                schema_version: "translator.provider.transcript_delta.v1".into(),
                session_id: session_id.to_string(),
                direction_id: AudioDirection::Microphone.into(),
                stream_id: stream_id.to_string(),
                utterance_id: utterance_id.to_string(),
                event_sequence,
                text: text.into(),
                is_final: false,
            },
        )),
    }
}

fn cancelled_final(
    session_id: Uuid,
    stream_id: Uuid,
    utterance_id: Uuid,
    event_sequence: u64,
    final_audio_sequence: Option<u64>,
) -> ProviderEvent {
    ProviderEvent {
        event: Some(provider_event::Event::UtteranceFinal(
            ProviderUtteranceFinal {
                schema_version: "translator.provider.utterance_final.v1".into(),
                session_id: session_id.to_string(),
                direction_id: AudioDirection::Microphone.into(),
                stream_id: stream_id.to_string(),
                utterance_id: utterance_id.to_string(),
                event_sequence,
                final_audio_sequence,
                outcome: UtteranceOutcome::Cancelled.into(),
            },
        )),
    }
}

fn completed_final(
    session_id: Uuid,
    stream_id: Uuid,
    utterance_id: Uuid,
    event_sequence: u64,
    final_audio_sequence: Option<u64>,
) -> ProviderEvent {
    ProviderEvent {
        event: Some(provider_event::Event::UtteranceFinal(
            ProviderUtteranceFinal {
                schema_version: "translator.provider.utterance_final.v1".into(),
                session_id: session_id.to_string(),
                direction_id: AudioDirection::Microphone.into(),
                stream_id: stream_id.to_string(),
                utterance_id: utterance_id.to_string(),
                event_sequence,
                final_audio_sequence,
                outcome: UtteranceOutcome::Completed.into(),
            },
        )),
    }
}

fn session_closed(session_id: Uuid, event_sequence: u64) -> ProviderEvent {
    ProviderEvent {
        event: Some(provider_event::Event::SessionClosed(
            ProviderSessionClosed {
                schema_version: "translator.provider.session_closed.v1".into(),
                session_id: session_id.to_string(),
                direction_id: AudioDirection::Microphone.into(),
                event_sequence,
                reason: SessionCloseReason::CloseTimeout.into(),
            },
        )),
    }
}

#[test]
fn continuous_streaming_allows_arbitrarily_long_silence_between_utterances() {
    let session_id = Uuid::new_v4();
    let stream_id = Uuid::new_v4();
    let utterance_id = Uuid::new_v4();
    let mut watchdog = ProviderAudioWatchdog::new(session_id);
    watchdog
        .start_utterance(stream_id, utterance_id, 0)
        .unwrap();

    // 10 minutes of silence without any audio delta must never trigger cancellation.
    assert!(watchdog.poll(600_000 * NS_PER_MS).is_empty());
    assert_eq!(watchdog.active_utterance_count(), 1);
}

#[test]
fn coordinator_buffers_ten_second_burst_and_evicts_oldest_frames_beyond_capacity() {
    assert_eq!(MAX_RECEIVE_BUFFERED_MS, 10_000);
    let session_id = Uuid::new_v4();
    let stream_id = Uuid::new_v4();
    let utterance_id = Uuid::new_v4();
    let mut coordinator = ProviderStreamCoordinator::new(provider_contract(session_id, stream_id));
    coordinator.validate_event(&opened(session_id), 0).unwrap();
    coordinator
        .start_utterance(stream_id, utterance_id, 0)
        .unwrap();

    // 500 x 20ms = 10_000 ms fits cleanly without eviction
    for sequence in 0..500_u64 {
        let now_ns = sequence * 20 * NS_PER_MS;
        coordinator
            .validate_event(
                &audio_delta(
                    session_id,
                    stream_id,
                    utterance_id,
                    sequence,
                    sequence + 2,
                    now_ns,
                ),
                now_ns,
            )
            .unwrap();
    }
    assert_eq!(
        coordinator.receive_buffered_frames(stream_id, utterance_id),
        500
    );
    assert_eq!(coordinator.dropped_receive_frames(), 0);

    // 501st frame evicts the oldest frame instead of failing the call
    coordinator
        .validate_event(
            &audio_delta(
                session_id,
                stream_id,
                utterance_id,
                500,
                502,
                500 * 20 * NS_PER_MS,
            ),
            500 * 20 * NS_PER_MS,
        )
        .unwrap();
    assert_eq!(
        coordinator.receive_buffered_frames(stream_id, utterance_id),
        500
    );
    assert_eq!(coordinator.dropped_receive_frames(), 1);
    let first_remaining = coordinator
        .consume_receive_audio(stream_id, utterance_id)
        .unwrap();
    // sequence=1 had byte value 1
    assert_eq!(first_remaining[0], 1);
}

#[test]
fn missing_cancel_final_closes_session_then_missing_close_ack_restarts_sidecar() {
    let session_id = Uuid::new_v4();
    let stream_id = Uuid::new_v4();
    let utterance_id = Uuid::new_v4();
    let mut watchdog = ProviderAudioWatchdog::new(session_id);
    watchdog
        .start_utterance(stream_id, utterance_id, 0)
        .unwrap();
    watchdog
        .cancel_utterance(stream_id, utterance_id, 100 * NS_PER_MS)
        .unwrap();

    assert!(
        watchdog
            .poll(100 * NS_PER_MS + CANCEL_FINAL_TIMEOUT.as_nanos() as u64)
            .is_empty()
    );
    let close_at = 100 * NS_PER_MS + CANCEL_FINAL_TIMEOUT.as_nanos() as u64 + 1;
    assert_eq!(
        watchdog.poll(close_at),
        vec![WatchdogAction::CloseProviderSession { session_id }]
    );
    assert!(
        watchdog
            .poll(close_at + CLOSE_ACK_TIMEOUT.as_nanos() as u64 - 1)
            .is_empty()
    );
    assert_eq!(
        watchdog.poll(close_at + CLOSE_ACK_TIMEOUT.as_nanos() as u64),
        vec![WatchdogAction::RestartSidecar { session_id }]
    );
}

#[test]
fn close_ack_disarms_close_watchdog_and_blocks_subsequent_events() {
    let session_id = Uuid::new_v4();
    let stream_id = Uuid::new_v4();
    let utterance_id = Uuid::new_v4();
    let mut coordinator = ProviderStreamCoordinator::new(provider_contract(session_id, stream_id));
    coordinator.validate_event(&opened(session_id), 0).unwrap();
    coordinator
        .start_utterance(stream_id, utterance_id, 0)
        .unwrap();
    coordinator.begin_close(1_000 * NS_PER_MS).unwrap();
    assert_eq!(
        coordinator.validate_event(
            &ProviderEvent {
                event: Some(provider_event::Event::Latency(ProviderLatency {
                    schema_version: "translator.provider.latency.v1".into(),
                    session_id: session_id.to_string(),
                    direction_id: AudioDirection::Microphone.into(),
                    stream_id: stream_id.to_string(),
                    event_sequence: 2,
                    utterance_id: Some(utterance_id.to_string()),
                    asr_first_text_ms: None,
                    asr_final_text_ms: None,
                    mt_first_text_ms: None,
                    tts_first_audio_ms: Some(10),
                    provider_total_ms: Some(20),
                })),
            },
            1_000 * NS_PER_MS,
        ),
        Err(WatchdogError::SessionTerminal.into())
    );
    coordinator
        .validate_event(&session_closed(session_id, 2), 1_001 * NS_PER_MS)
        .unwrap();
    assert!(coordinator.poll(10_000 * NS_PER_MS).unwrap().is_empty());
}

#[test]
fn coordinator_debug_text_toggle_updates_validator_and_preserves_audio() {
    let session_id = Uuid::new_v4();
    let stream_id = Uuid::new_v4();
    let utterance_id = Uuid::new_v4();
    let mut coordinator = ProviderStreamCoordinator::new(provider_contract(session_id, stream_id));
    coordinator.validate_event(&opened(session_id), 0).unwrap();
    coordinator
        .start_utterance(stream_id, utterance_id, 0)
        .unwrap();

    assert_eq!(
        coordinator.validate_event(
            &transcript_delta(session_id, stream_id, utterance_id, 2, "hidden"),
            0,
        ),
        Err(ProviderValidationError::DebugTextDisabled.into())
    );

    coordinator.set_debug_text_enabled(true);
    coordinator
        .validate_event(
            &transcript_delta(session_id, stream_id, utterance_id, 2, "visible"),
            0,
        )
        .unwrap();

    coordinator
        .validate_event(
            &completed_final(session_id, stream_id, utterance_id, 3, None),
            0,
        )
        .unwrap();
}

#[test]
fn cancel_utterance_purges_receive_buffer_and_awaits_cancelled_final() {
    let session_id = Uuid::new_v4();
    let stream_id = Uuid::new_v4();
    let utterance_id = Uuid::new_v4();
    let mut coordinator = ProviderStreamCoordinator::new(provider_contract(session_id, stream_id));
    coordinator.validate_event(&opened(session_id), 0).unwrap();
    coordinator
        .start_utterance(stream_id, utterance_id, 0)
        .unwrap();
    coordinator
        .validate_event(
            &audio_delta(session_id, stream_id, utterance_id, 0, 2, 100),
            100,
        )
        .unwrap();
    assert_eq!(
        coordinator.receive_buffered_frames(stream_id, utterance_id),
        1
    );

    let action = coordinator
        .cancel_utterance(stream_id, utterance_id, 200)
        .unwrap();
    assert_eq!(
        action,
        WatchdogAction::CancelUtterance {
            session_id,
            stream_id,
            utterance_id,
            purge_receive_buffer: true,
        }
    );
    assert_eq!(
        coordinator.receive_buffered_frames(stream_id, utterance_id),
        0
    );
    assert!(coordinator.validator_cancel_pending(utterance_id));

    coordinator
        .validate_event(
            &cancelled_final(session_id, stream_id, utterance_id, 3, Some(0)),
            200,
        )
        .unwrap();
    assert!(!coordinator.validator_cancel_pending(utterance_id));
    assert_eq!(coordinator.watchdog().active_utterance_count(), 0);
}
