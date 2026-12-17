use translator_audio::{PcmFrame, StreamPcmFormat};
use translator_core::{
    AudioDirection, DEFAULT_GEMINI_MODEL_ID, DEFAULT_VOICE_CLONE_TTS_MODEL, TargetLanguageCode,
    VoiceCloneTtsModel,
};
use translator_daemon::{
    DirectionEffect, DirectionRuntimeConfig, DirectionSession, DirectionSessionError,
    SafeProviderErrorCode,
};
use translator_ipc::provider::{
    AudioDirection as ProviderDirection, ProviderAudioDelta, ProviderCapabilities, ProviderError,
    ProviderEvent, ProviderId as ProviderProviderId, ProviderSessionOpened,
    ProviderTranscriptDelta, ProviderTranslationDelta, SafeErrorCode, SampleFormat, provider_event,
    provider_request,
};

fn config() -> DirectionRuntimeConfig {
    DirectionRuntimeConfig {
        direction: AudioDirection::Microphone,
        target_language: TargetLanguageCode::try_new("en").unwrap(),
        echo_target_language: false,
        debug_text_enabled: false,
        model_id: DEFAULT_GEMINI_MODEL_ID.to_owned(),
        voice_clone_enabled: false,
        voice_clone_tts_model: VoiceCloneTtsModel::default(),
    }
}

fn input_frame(sequence: u64) -> PcmFrame {
    PcmFrame::try_new(
        sequence,
        1_000_000_000 + sequence * 20_000_000,
        StreamPcmFormat::provider_input_default(),
        vec![0; 640],
    )
    .unwrap()
}

fn opened(session: &DirectionSession) -> ProviderEvent {
    ProviderEvent {
        event: Some(provider_event::Event::SessionOpened(
            ProviderSessionOpened {
                schema_version: "translator.provider.session_opened.v1".into(),
                session_id: session.session_id().to_string(),
                direction_id: ProviderDirection::Microphone.into(),
                negotiated_input_format: Some(session.provider_contract().input_format),
                negotiated_output_format: Some(session.provider_contract().output_format),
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

#[test]
fn open_request_carries_gemini_identity_model_bcp47_and_asymmetric_formats() {
    let session = DirectionSession::new(config());
    let request = session.open_request();
    let Some(provider_request::Request::OpenSession(open)) = request.request else {
        panic!("expected open session request");
    };

    assert_eq!(
        session.provider_contract().provider_id,
        ProviderProviderId::Gemini
    );
    assert_eq!(open.provider_id, ProviderProviderId::Gemini as i32);
    assert_eq!(open.model_id, DEFAULT_GEMINI_MODEL_ID);
    assert_eq!(open.target_language_code, "en");
    assert!(!open.echo_target_language);
    assert!(!open.voice_clone_enabled);
    assert_eq!(open.voice_clone_tts_model, DEFAULT_VOICE_CLONE_TTS_MODEL);
    assert_eq!(open.requested_input_format.unwrap().sample_rate_hz, 16_000);
    assert_eq!(open.requested_output_format.unwrap().sample_rate_hz, 24_000);

    let mut mic_cloned = config();
    mic_cloned.voice_clone_enabled = true;
    mic_cloned.voice_clone_tts_model = VoiceCloneTtsModel::try_new("gemini-3.8-flash-tts").unwrap();
    let cloned_req = DirectionSession::new(mic_cloned).open_request();
    let Some(provider_request::Request::OpenSession(cloned_open)) = cloned_req.request else {
        panic!("expected open session request");
    };
    assert!(cloned_open.voice_clone_enabled);
    assert_eq!(cloned_open.voice_clone_tts_model, "gemini-3.8-flash-tts");
}

#[test]
fn provider_health_updates_and_clears_language_without_debug_text() {
    use translator_ipc::provider::{ProviderHealth, ProviderQueues};

    let mut session = DirectionSession::new(config());
    session.handle_provider_event(&opened(&session), 0).unwrap();
    for (event_sequence, language) in [(2, Some("fr")), (3, None)] {
        let health = ProviderHealth {
            schema_version: "translator.provider.health.v1".into(),
            session_id: session.session_id().to_string(),
            direction_id: ProviderDirection::Microphone.into(),
            provider_id: ProviderProviderId::Gemini.into(),
            queues: Some(ProviderQueues::default()),
            event_sequence,
            source_language: language.map(str::to_owned),
            ..Default::default()
        };
        let event = ProviderEvent {
            event: Some(provider_event::Event::Health(health)),
        };
        let effects = session
            .handle_provider_event(&event, event_sequence)
            .unwrap();
        assert!(matches!(
            effects.as_slice(),
            [DirectionEffect::SourceLanguage(code)] if code.as_deref() == language
        ));
    }
}

#[test]
fn continuous_capture_frames_stream_with_monotonic_sequence_without_eou() {
    let mut session = DirectionSession::new(config());
    let stream_id = session.stream_id();
    let utterance_id = session.utterance_id();
    session.handle_provider_event(&opened(&session), 0).unwrap();

    let first = session.handle_capture_frame(input_frame(10)).unwrap();
    let second = session.handle_capture_frame(input_frame(11)).unwrap();

    for (expected_seq, request) in [(0_u64, first), (1_u64, second)] {
        let Some(provider_request::Request::InputFrame(frame)) = request.request else {
            panic!("expected input frame");
        };
        assert_eq!(frame.stream_id, stream_id.to_string());
        assert_eq!(frame.utterance_id, utterance_id.to_string());
        assert_eq!(frame.sequence, expected_seq);
        assert_eq!(frame.sample_rate_hz, 16_000);
        assert_eq!(frame.target_language_code, "en");
        assert!(!frame.end_of_utterance);
    }
}

#[test]
fn capture_rejects_wrong_input_pcm_format() {
    let mut session = DirectionSession::new(config());
    let wrong = PcmFrame::try_new(
        0,
        0,
        StreamPcmFormat::provider_output_default(),
        vec![0; 960],
    )
    .unwrap();
    assert_eq!(
        session.handle_capture_frame(wrong).unwrap_err(),
        DirectionSessionError::InvalidInputFormat
    );
}

#[test]
fn direction_session_validates_and_exposes_24khz_provider_audio_for_playback() {
    let mut session = DirectionSession::new(config());
    let stream_id = session.stream_id();
    let utterance_id = session.utterance_id();
    session.handle_provider_event(&opened(&session), 0).unwrap();

    let event = ProviderEvent {
        event: Some(provider_event::Event::AudioDelta(ProviderAudioDelta {
            schema_version: "translator.provider.audio_delta.v1".into(),
            session_id: session.session_id().to_string(),
            direction_id: ProviderDirection::Microphone.into(),
            stream_id: stream_id.to_string(),
            utterance_id: utterance_id.to_string(),
            sequence: 0,
            event_sequence: 2,
            provider_monotonic_ns: 1_100_000_000,
            sample_rate_hz: 24_000,
            channels: 1,
            sample_format: SampleFormat::S16le.into(),
            frame_duration_ms: 20,
            pcm: vec![7; 960],
        })),
    };

    let effects = session
        .handle_provider_event(&event, 1_100_000_000)
        .unwrap();
    assert!(matches!(
        effects.as_slice(),
        [DirectionEffect::Playback {
            stream_id: observed_stream,
            utterance_id: observed_utterance,
            frame,
        }] if *observed_stream == stream_id
            && *observed_utterance == utterance_id
            && frame.format() == StreamPcmFormat::provider_output_default()
            && frame.pcm() == vec![7; 960]
    ));
}

#[test]
fn debug_text_update_gates_live_transcript_and_translation_effects() {
    let mut session = DirectionSession::new(config());
    session.handle_provider_event(&opened(&session), 0).unwrap();
    let stream_id = session.stream_id().to_string();
    let utterance_id = session.utterance_id().to_string();

    let hidden_transcript = ProviderEvent {
        event: Some(provider_event::Event::TranscriptDelta(
            ProviderTranscriptDelta {
                schema_version: "translator.provider.transcript_delta.v1".into(),
                session_id: session.session_id().to_string(),
                direction_id: ProviderDirection::Microphone.into(),
                stream_id: stream_id.clone(),
                utterance_id: utterance_id.clone(),
                event_sequence: 2,
                text: "secret".into(),
                is_final: false,
            },
        )),
    };
    assert!(
        session
            .handle_provider_event(&hidden_transcript, 1)
            .is_err()
    );

    let request = session.update_debug_text_request(true);
    let Some(provider_request::Request::UpdateDebugText(update)) = request.request else {
        panic!("expected update debug text request");
    };
    assert!(update.enabled);

    let visible_transcript = session
        .handle_provider_event(&hidden_transcript, 2)
        .unwrap();
    assert!(matches!(
        visible_transcript.as_slice(),
        [DirectionEffect::DebugTranscript { text, .. }] if text == "secret"
    ));

    let visible_translation = session
        .handle_provider_event(
            &ProviderEvent {
                event: Some(provider_event::Event::TranslationDelta(
                    ProviderTranslationDelta {
                        schema_version: "translator.provider.translation_delta.v1".into(),
                        session_id: session.session_id().to_string(),
                        direction_id: ProviderDirection::Microphone.into(),
                        stream_id,
                        utterance_id,
                        event_sequence: 3,
                        text: "hello".into(),
                        stable_prefix: false,
                        is_final: true,
                    },
                )),
            },
            3,
        )
        .unwrap();
    assert!(matches!(
        visible_translation.as_slice(),
        [DirectionEffect::DebugTranslation { text, is_final: true, .. }] if text == "hello"
    ));

    // Disabling debug text discards in-flight text without failing or restarting.
    let disable = session.update_debug_text_request(false);
    assert!(matches!(
        disable.request,
        Some(provider_request::Request::UpdateDebugText(u)) if !u.enabled
    ));
    let discarded = session
        .handle_provider_event(
            &ProviderEvent {
                event: Some(provider_event::Event::TranscriptDelta(
                    ProviderTranscriptDelta {
                        schema_version: "translator.provider.transcript_delta.v1".into(),
                        session_id: session.session_id().to_string(),
                        direction_id: ProviderDirection::Microphone.into(),
                        stream_id: session.stream_id().to_string(),
                        utterance_id: session.utterance_id().to_string(),
                        event_sequence: 4,
                        text: "in-flight secret".into(),
                        is_final: false,
                    },
                )),
            },
            4,
        )
        .unwrap();
    assert!(discarded.is_empty());
}

#[test]
fn direction_session_maps_safe_provider_errors_and_rejects_unsafe_text() {
    let mut session = DirectionSession::new(config());
    session.handle_provider_event(&opened(&session), 0).unwrap();

    let rate_limit = ProviderEvent {
        event: Some(provider_event::Event::Error(ProviderError {
            schema_version: "translator.provider.error.v1".into(),
            session_id: session.session_id().to_string(),
            direction_id: ProviderDirection::Microphone.into(),
            stream_id: None,
            event_sequence: 2,
            code: SafeErrorCode::RateLimited.into(),
            retryable: true,
            safe_message: "Provider rate limit was reached".into(),
            utterance_id: None,
        })),
    };
    assert_eq!(
        session.handle_provider_event(&rate_limit, 1).unwrap(),
        vec![DirectionEffect::ProviderError {
            utterance_id: None,
            code: SafeProviderErrorCode::RateLimited,
            retryable: true,
        }]
    );

    let unsafe_error = ProviderEvent {
        event: Some(provider_event::Event::Error(ProviderError {
            schema_version: "translator.provider.error.v1".into(),
            session_id: session.session_id().to_string(),
            direction_id: ProviderDirection::Microphone.into(),
            stream_id: None,
            event_sequence: 3,
            code: SafeErrorCode::ProviderUnavailable.into(),
            retryable: true,
            safe_message: "private-spoken-marker".into(),
            utterance_id: None,
        })),
    };
    assert!(session.handle_provider_event(&unsafe_error, 2).is_err());
}
