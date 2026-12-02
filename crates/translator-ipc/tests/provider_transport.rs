use translator_core::{DEFAULT_GEMINI_MODEL_ID, TargetLanguageCode};
use translator_ipc::{
    MAX_ACTIVE_UTTERANCES, MAX_TERMINAL_UTTERANCES, ProviderEventValidator,
    ProviderSessionContract, ProviderValidationError, authenticated_request,
    provider::{
        AudioDirection, PcmFormat, ProviderAudioDelta, ProviderCapabilities, ProviderError,
        ProviderEvent, ProviderHealth, ProviderId, ProviderLatency, ProviderQueues,
        ProviderSessionClosed, ProviderSessionOpened, ProviderTranscriptDelta,
        ProviderTranslationDelta, ProviderUtteranceFinal, SafeErrorCode, SafeErrorSummary,
        SampleFormat, SessionCloseReason, UtteranceOutcome, provider_event,
    },
};
use uuid::Uuid;

const TOKEN: &str = "abababababababababababababababababababababababababababababababab";

fn input_pcm_format() -> PcmFormat {
    PcmFormat {
        sample_rate_hz: 16_000,
        channels: 1,
        sample_format: SampleFormat::S16le.into(),
        frame_duration_ms: 20,
    }
}

fn output_pcm_format() -> PcmFormat {
    PcmFormat {
        sample_rate_hz: 24_000,
        channels: 1,
        sample_format: SampleFormat::S16le.into(),
        frame_duration_ms: 20,
    }
}

fn contract(session_id: Uuid, debug_text_enabled: bool) -> ProviderSessionContract {
    ProviderSessionContract {
        session_id,
        stream_id: Uuid::nil(),
        provider_id: ProviderId::Gemini,
        direction_id: AudioDirection::Microphone,
        target_language_code: TargetLanguageCode::try_new("en").unwrap(),
        echo_target_language: false,
        model_id: Some(DEFAULT_GEMINI_MODEL_ID.to_owned()),
        input_format: input_pcm_format(),
        output_format: output_pcm_format(),
        debug_text_enabled,
    }
}

fn opened(session_id: Uuid, event_sequence: u64) -> ProviderEvent {
    ProviderEvent {
        event: Some(provider_event::Event::SessionOpened(
            ProviderSessionOpened {
                schema_version: "translator.provider.session_opened.v1".into(),
                session_id: session_id.to_string(),
                direction_id: AudioDirection::Microphone.into(),
                negotiated_input_format: Some(input_pcm_format()),
                negotiated_output_format: Some(output_pcm_format()),
                capabilities: Some(ProviderCapabilities {
                    audio_output: true,
                    transcript_delta: true,
                    translation_delta: true,
                    cancellation: true,
                    cloud_egress: true,
                }),
                event_sequence,
            },
        )),
    }
}

fn audio(
    session_id: Uuid,
    utterance_id: Uuid,
    event_sequence: u64,
    audio_sequence: u64,
) -> ProviderEvent {
    ProviderEvent {
        event: Some(provider_event::Event::AudioDelta(ProviderAudioDelta {
            schema_version: "translator.provider.audio_delta.v1".into(),
            session_id: session_id.to_string(),
            direction_id: AudioDirection::Microphone.into(),
            stream_id: Uuid::nil().to_string(),
            utterance_id: utterance_id.to_string(),
            sequence: audio_sequence,
            event_sequence,
            provider_monotonic_ns: 0,
            sample_rate_hz: 24_000,
            channels: 1,
            sample_format: SampleFormat::S16le.into(),
            frame_duration_ms: 20,
            pcm: vec![0; 960],
        })),
    }
}

fn transcript(
    session_id: Uuid,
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
                stream_id: Uuid::nil().to_string(),
                utterance_id: utterance_id.to_string(),
                event_sequence,
                text: text.into(),
                is_final: true,
            },
        )),
    }
}

fn translation(
    session_id: Uuid,
    utterance_id: Uuid,
    event_sequence: u64,
    text: &str,
) -> ProviderEvent {
    ProviderEvent {
        event: Some(provider_event::Event::TranslationDelta(
            ProviderTranslationDelta {
                schema_version: "translator.provider.translation_delta.v1".into(),
                session_id: session_id.to_string(),
                direction_id: AudioDirection::Microphone.into(),
                stream_id: Uuid::nil().to_string(),
                utterance_id: utterance_id.to_string(),
                event_sequence,
                text: text.into(),
                stable_prefix: false,
                is_final: true,
            },
        )),
    }
}

fn latency(session_id: Uuid, utterance_id: Uuid, event_sequence: u64) -> ProviderEvent {
    ProviderEvent {
        event: Some(provider_event::Event::Latency(ProviderLatency {
            schema_version: "translator.provider.latency.v1".into(),
            session_id: session_id.to_string(),
            direction_id: AudioDirection::Microphone.into(),
            stream_id: Uuid::nil().to_string(),
            event_sequence,
            utterance_id: Some(utterance_id.to_string()),
            asr_first_text_ms: None,
            asr_final_text_ms: None,
            mt_first_text_ms: None,
            tts_first_audio_ms: Some(50),
            provider_total_ms: Some(90),
        })),
    }
}

fn health(session_id: Uuid, event_sequence: u64) -> ProviderEvent {
    ProviderEvent {
        event: Some(provider_event::Event::Health(ProviderHealth {
            schema_version: "translator.provider.health.v1".into(),
            session_id: session_id.to_string(),
            direction_id: AudioDirection::Microphone.into(),
            event_sequence,
            provider_id: ProviderId::Gemini as i32,
            provider_name: "gemini-live-translate".into(),
            state: 2,
            models: vec![],
            queues: Some(ProviderQueues {
                provider_input_buffered_ms: 0,
                provider_output_buffered_ms: 0,
                queue_lag_ms: 0,
            }),
            retry: None,
            safe_error: None,
        })),
    }
}

fn provider_error(session_id: Uuid, event_sequence: u64, safe_message: &str) -> ProviderEvent {
    ProviderEvent {
        event: Some(provider_event::Event::Error(ProviderError {
            schema_version: "translator.provider.error.v1".into(),
            session_id: session_id.to_string(),
            direction_id: AudioDirection::Microphone.into(),
            stream_id: None,
            event_sequence,
            code: SafeErrorCode::ProviderUnavailable.into(),
            retryable: true,
            safe_message: safe_message.into(),
            utterance_id: None,
        })),
    }
}

fn queue_overflow_error(
    session_id: Uuid,
    utterance_id: Uuid,
    event_sequence: u64,
) -> ProviderEvent {
    ProviderEvent {
        event: Some(provider_event::Event::Error(ProviderError {
            schema_version: "translator.provider.error.v1".into(),
            session_id: session_id.to_string(),
            direction_id: AudioDirection::Microphone.into(),
            stream_id: Some(Uuid::nil().to_string()),
            event_sequence,
            code: SafeErrorCode::QueueOverflow.into(),
            retryable: true,
            safe_message: "Provider queue limit was reached".into(),
            utterance_id: Some(utterance_id.to_string()),
        })),
    }
}

fn final_event(
    session_id: Uuid,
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
                stream_id: Uuid::nil().to_string(),
                utterance_id: utterance_id.to_string(),
                event_sequence,
                final_audio_sequence,
                outcome: UtteranceOutcome::Completed.into(),
            },
        )),
    }
}

#[test]
fn authenticated_request_accepts_only_exact_lowercase_token() {
    let request = authenticated_request((), TOKEN).expect("valid token");
    assert_eq!(
        request
            .metadata()
            .get("authorization")
            .expect("authorization metadata")
            .to_str()
            .unwrap(),
        format!("Bearer {TOKEN}")
    );

    for invalid in [
        "short".to_owned(),
        "a".repeat(63),
        "a".repeat(65),
        "A".repeat(64),
        "g".repeat(64),
    ] {
        assert!(authenticated_request((), &invalid).is_err());
    }
}

#[test]
fn validator_accepts_every_typed_event_with_strict_ordering() {
    let session_id = Uuid::new_v4();
    let utterance_id = Uuid::new_v4();
    let next_utterance_id = Uuid::new_v4();
    let mut validator = ProviderEventValidator::new(contract(session_id, true));
    validator.validate(&opened(session_id, 1), 0).unwrap();
    validator.record_input(utterance_id, 0).unwrap();
    validator.record_input(next_utterance_id, 0).unwrap();

    let events = [
        transcript(session_id, utterance_id, 2, "debug transcript"),
        translation(session_id, utterance_id, 3, "debug translation"),
        audio(session_id, utterance_id, 4, 0),
        latency(session_id, utterance_id, 5),
        health(session_id, 6),
        provider_error(session_id, 7, "Provider is unavailable"),
        final_event(session_id, utterance_id, 8, Some(0)),
        audio(session_id, next_utterance_id, 9, 0),
    ];
    for event in events {
        validator.validate(&event, 10_000_000_000).unwrap();
    }

    // Disabling debug text mid-session allows in-flight text to validate for safe discard.
    validator.set_debug_text_enabled(false);
    validator
        .validate(
            &transcript(session_id, next_utterance_id, 10, "late delta"),
            10_000_000_000,
        )
        .unwrap();
}

#[test]
fn validator_enforces_cloud_egress_true_and_distinct_16k_24k_formats() {
    let session_id = Uuid::new_v4();
    let mut no_cloud = opened(session_id, 1);
    if let Some(provider_event::Event::SessionOpened(value)) = no_cloud.event.as_mut() {
        value.capabilities.as_mut().unwrap().cloud_egress = false;
    }
    let mut validator = ProviderEventValidator::new(contract(session_id, false));
    assert_eq!(
        validator.validate(&no_cloud, 0).unwrap_err(),
        ProviderValidationError::NegotiatedFormatMismatch
    );

    let mut wrong_rate = opened(session_id, 1);
    if let Some(provider_event::Event::SessionOpened(value)) = wrong_rate.event.as_mut() {
        value
            .negotiated_output_format
            .as_mut()
            .unwrap()
            .sample_rate_hz = 16_000;
    }
    assert_eq!(
        validator.validate(&wrong_rate, 0).unwrap_err(),
        ProviderValidationError::NegotiatedFormatMismatch
    );

    validator.validate(&opened(session_id, 1), 0).unwrap();
}

#[test]
fn validator_rejects_provider_identity_mismatch_in_health() {
    let session_id = Uuid::new_v4();
    let mut validator = ProviderEventValidator::new(contract(session_id, false));
    validator.validate(&opened(session_id, 1), 0).unwrap();
    let mut event = health(session_id, 2);
    if let Some(provider_event::Event::Health(value)) = event.event.as_mut() {
        value.provider_id = 0;
    }

    assert_eq!(
        validator.validate(&event, 0).unwrap_err(),
        ProviderValidationError::ProviderMismatch
    );
}

#[test]
fn validator_enforces_debug_privacy_and_static_error_messages() {
    let session_id = Uuid::new_v4();
    let utterance_id = Uuid::new_v4();
    let marker = "private-rust-validator-marker";
    let mut validator = ProviderEventValidator::new(contract(session_id, false));
    validator.validate(&opened(session_id, 1), 0).unwrap();
    validator.record_input(utterance_id, 0).unwrap();

    assert_eq!(
        validator
            .validate(&transcript(session_id, utterance_id, 2, marker), 0)
            .unwrap_err(),
        ProviderValidationError::DebugTextDisabled
    );
    assert_eq!(
        validator
            .validate(&provider_error(session_id, 2, marker), 0)
            .unwrap_err(),
        ProviderValidationError::UnsafeErrorMessage
    );
    validator.set_debug_text_enabled(true);
    validator
        .validate(
            &transcript(session_id, utterance_id, 2, "visible only in debug"),
            0,
        )
        .unwrap();
    validator.set_debug_text_enabled(false);
    validator
        .validate(&translation(session_id, utterance_id, 3, marker), 0)
        .unwrap();
    validator
        .validate(&provider_error(session_id, 4, "Provider is unavailable"), 0)
        .unwrap();

    let mut rate_limit = provider_error(session_id, 5, "Provider rate limit was reached");
    if let Some(provider_event::Event::Error(value)) = rate_limit.event.as_mut() {
        value.code = SafeErrorCode::RateLimited.into();
    }
    validator.validate(&rate_limit, 0).unwrap();

    let mut unsupported = provider_error(session_id, 6, "Target language is not supported");
    if let Some(provider_event::Event::Error(value)) = unsupported.event.as_mut() {
        value.code = SafeErrorCode::UnsupportedLanguage.into();
    }
    validator.validate(&unsupported, 0).unwrap();
}

#[test]
fn validator_rejects_output_format_and_pcm_length_mismatches() {
    let session_id = Uuid::new_v4();
    let utterance_id = Uuid::new_v4();
    let mut validator = ProviderEventValidator::new(contract(session_id, false));
    validator.validate(&opened(session_id, 1), 0).unwrap();
    validator.record_input(utterance_id, 0).unwrap();

    let mut wrong_rate = audio(session_id, utterance_id, 2, 0);
    if let Some(provider_event::Event::AudioDelta(value)) = wrong_rate.event.as_mut() {
        value.sample_rate_hz = 16_000;
    }
    assert_eq!(
        validator.validate(&wrong_rate, 0).unwrap_err(),
        ProviderValidationError::OutputFormatMismatch
    );

    let mut wrong_len = audio(session_id, utterance_id, 2, 0);
    if let Some(provider_event::Event::AudioDelta(value)) = wrong_len.event.as_mut() {
        value.pcm.pop();
    }
    assert_eq!(
        validator.validate(&wrong_len, 0).unwrap_err(),
        ProviderValidationError::PcmLengthMismatch
    );

    validator
        .validate(&audio(session_id, utterance_id, 2, 0), 0)
        .unwrap();
}

#[test]
fn queue_overflow_error_requires_immediate_matching_terminal() {
    let session_id = Uuid::new_v4();
    let utterance_id = Uuid::new_v4();
    let mut validator = ProviderEventValidator::new(contract(session_id, false));
    validator.validate(&opened(session_id, 1), 0).unwrap();
    validator.record_input(utterance_id, 0).unwrap();
    validator
        .validate(&queue_overflow_error(session_id, utterance_id, 2), 0)
        .unwrap();
    assert_eq!(
        validator
            .validate(&final_event(session_id, utterance_id, 3, None), 0)
            .unwrap_err(),
        ProviderValidationError::ExpectedOverflowTerminal
    );
    let mut terminal = final_event(session_id, utterance_id, 3, None);
    if let Some(provider_event::Event::UtteranceFinal(value)) = terminal.event.as_mut() {
        value.outcome = UtteranceOutcome::Dropped.into();
    }
    validator.validate(&terminal, 0).unwrap();
}

#[test]
fn validator_cancel_pending_accepts_only_matching_cancelled_final() {
    let session_id = Uuid::new_v4();
    let cancelled_id = Uuid::new_v4();
    let mut validator = ProviderEventValidator::new(contract(session_id, true));
    validator.validate(&opened(session_id, 1), 0).unwrap();
    validator.record_input(cancelled_id, 0).unwrap();
    validator.record_cancel_requested(cancelled_id).unwrap();

    assert_eq!(
        validator
            .validate(&audio(session_id, cancelled_id, 2, 0), 0)
            .unwrap_err(),
        ProviderValidationError::CancelledAudio
    );

    let mut cancelled = final_event(session_id, cancelled_id, 3, Some(0));
    if let Some(provider_event::Event::UtteranceFinal(value)) = cancelled.event.as_mut() {
        value.outcome = UtteranceOutcome::Cancelled.into();
    }
    validator.validate(&cancelled, 0).unwrap();
    assert_eq!(validator.validate(&health(session_id, 4), 0).err(), None);
}

#[test]
fn validator_bounds_active_and_terminal_utterance_state() {
    let session_id = Uuid::new_v4();
    let mut active = ProviderEventValidator::new(contract(session_id, false));
    active.validate(&opened(session_id, 1), 0).unwrap();
    for _ in 0..MAX_ACTIVE_UTTERANCES {
        active.record_input(Uuid::new_v4(), 0).unwrap();
    }
    assert_eq!(
        active.record_input(Uuid::new_v4(), 0).unwrap_err(),
        ProviderValidationError::UtteranceCapacityExceeded
    );

    let mut terminal = ProviderEventValidator::new(contract(session_id, false));
    terminal.validate(&opened(session_id, 1), 0).unwrap();
    for index in 0..MAX_TERMINAL_UTTERANCES {
        let uid = Uuid::new_v4();
        terminal.record_input(uid, 0).unwrap();
        let mut dropped = final_event(session_id, uid, index as u64 + 2, None);
        if let Some(provider_event::Event::UtteranceFinal(value)) = dropped.event.as_mut() {
            value.outcome = UtteranceOutcome::Dropped.into();
        }
        terminal.validate(&dropped, 0).unwrap();
    }
    let extra = Uuid::new_v4();
    terminal.record_input(extra, 0).unwrap();
    let mut dropped = final_event(session_id, extra, MAX_TERMINAL_UTTERANCES as u64 + 2, None);
    if let Some(provider_event::Event::UtteranceFinal(value)) = dropped.event.as_mut() {
        value.outcome = UtteranceOutcome::Dropped.into();
    }
    assert_eq!(
        terminal.validate(&dropped, 0).unwrap_err(),
        ProviderValidationError::TerminalCapacityExceeded
    );
}

#[test]
fn validator_rejects_events_after_session_close_and_unsafe_health_messages() {
    let session_id = Uuid::new_v4();
    let mut validator = ProviderEventValidator::new(contract(session_id, false));
    validator.validate(&opened(session_id, 1), 0).unwrap();

    let mut bad_health = health(session_id, 2);
    if let Some(provider_event::Event::Health(value)) = bad_health.event.as_mut() {
        value.safe_error = Some(SafeErrorSummary {
            code: "provider_unavailable".into(),
            message: "leaked secret detail".into(),
            retryable: true,
        });
    }
    assert_eq!(
        validator.validate(&bad_health, 0).unwrap_err(),
        ProviderValidationError::UnsafeErrorMessage
    );

    validator
        .validate(
            &ProviderEvent {
                event: Some(provider_event::Event::SessionClosed(
                    ProviderSessionClosed {
                        schema_version: "translator.provider.session_closed.v1".into(),
                        session_id: session_id.to_string(),
                        direction_id: AudioDirection::Microphone.into(),
                        event_sequence: 2,
                        reason: SessionCloseReason::UserStop.into(),
                    },
                )),
            },
            0,
        )
        .unwrap();

    assert_eq!(
        validator.validate(&health(session_id, 3), 0).unwrap_err(),
        ProviderValidationError::SessionTerminal
    );
}
