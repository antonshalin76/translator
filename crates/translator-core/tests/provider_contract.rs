use translator_core::{
    AudioDirection, CloseProviderSession, CloseRequestReason, CloseSessionVersion, ComputeDevice,
    DEFAULT_VOICE_CLONE_TTS_MODEL, ModelHealth, ModelKind, ModelState, OpenProviderSession,
    OpenSessionVersion, PcmFormat, PrivacySafeLogEvent, PrivacySafeProviderError,
    ProviderAudioDelta, ProviderAudioDeltaVersion, ProviderCapabilities, ProviderHealth,
    ProviderHealthVersion, ProviderId, ProviderInputFrame, ProviderInputVersion, ProviderLatency,
    ProviderLatencyVersion, ProviderProbeRequest, ProviderProbeRequestVersion,
    ProviderProbeResponse, ProviderProbeResponseVersion, ProviderQueues, ProviderSessionClosed,
    ProviderSessionOpened, ProviderState, RequiredTrue, SafeErrorCode, SampleFormat,
    SessionCloseReason, SessionClosedVersion, SessionOpenedVersion, TargetLanguageCode,
    UpdateDebugText, UpdateDebugTextVersion, VoiceCloneTtsModel,
};
use uuid::Uuid;

fn input_pcm_format() -> PcmFormat {
    PcmFormat::try_new(16_000, 1, SampleFormat::S16Le, 20).expect("valid 16kHz PCM format")
}

fn output_pcm_format() -> PcmFormat {
    PcmFormat::try_new(24_000, 1, SampleFormat::S16Le, 20).expect("valid 24kHz PCM format")
}

#[test]
fn target_language_code_validates_bcp47_and_rejects_invalid() {
    assert_eq!(TargetLanguageCode::try_new("en").unwrap().as_str(), "en");
    assert_eq!(TargetLanguageCode::try_new("ru").unwrap().as_str(), "ru");
    assert_eq!(
        TargetLanguageCode::try_new("pt-BR").unwrap().as_str(),
        "pt-BR"
    );
    assert_eq!(
        TargetLanguageCode::try_new("zh-Hans").unwrap().as_str(),
        "zh-Hans"
    );
    assert!(TargetLanguageCode::try_new("zh-hans").is_err());
    assert!(TargetLanguageCode::try_new("EN").is_err());
    assert!(TargetLanguageCode::try_new(" en ").is_err());
    assert!(TargetLanguageCode::try_new("pt-br").is_err());
    assert!(TargetLanguageCode::try_new("").is_err());
    assert!(TargetLanguageCode::try_new("zz").is_err());
    assert!(TargetLanguageCode::try_new("zh").is_err());
    assert!(TargetLanguageCode::try_new("pt").is_err());
    assert!(TargetLanguageCode::try_new("english").is_err());
    assert!(TargetLanguageCode::try_new("en-us").is_err());
    assert!(TargetLanguageCode::try_new("en_US").is_err());
}

#[test]
fn provider_health_matches_the_versioned_wire_shape() {
    let health = ProviderHealth {
        schema_version: ProviderHealthVersion::V1,
        session_id: Uuid::new_v4(),
        direction_id: AudioDirection::Microphone,
        event_sequence: 7,
        provider_id: ProviderId::Gemini,
        provider_name: "gemini-live-translate".to_owned(),
        state: ProviderState::Ready,
        models: vec![ModelHealth {
            kind: ModelKind::SpeechToSpeech,
            id: "gemini-4-live-translate".to_owned(),
            state: ModelState::Ready,
            device: Some(ComputeDevice::Cloud),
            safe_error_code: None,
        }],
        queues: ProviderQueues {
            provider_input_buffered_ms: 40,
            provider_output_buffered_ms: 0,
            queue_lag_ms: 12,
        },
        retry: None,
        safe_error: None,
        source_language: Some("en".into()),
    };

    let value = serde_json::to_value(health).expect("health must serialize");

    assert_eq!(value["schema_version"], "translator.provider.health.v1");
    assert_eq!(value["source_language"], "en");
    assert_eq!(value["provider_id"], "gemini");
    assert_eq!(value["direction_id"], "microphone");
    assert_eq!(value["event_sequence"], 7);
    assert_eq!(value["state"], "ready");
    assert_eq!(value["models"][0]["kind"], "speech_to_speech");
    assert_eq!(value["models"][0]["device"], "cloud");
    assert!(value.get("pcm").is_none());
    assert!(value.get("transcript").is_none());
}

#[test]
fn lifecycle_messages_use_distinct_versions_and_stable_identity() {
    let session_id = Uuid::parse_str("8ec8cb30-6881-4896-b413-7649b58cdfb2").expect("fixture UUID");
    let open = OpenProviderSession {
        schema_version: OpenSessionVersion::V1,
        session_id,
        provider_id: ProviderId::Gemini,
        model_id: "gemini-4-live-translate".to_owned(),
        direction_id: AudioDirection::Microphone,
        target_language_code: TargetLanguageCode::try_new("en").unwrap(),
        echo_target_language: false,
        requested_input_format: input_pcm_format(),
        requested_output_format: output_pcm_format(),
        debug_text_enabled: false,
        voice_clone_enabled: false,
        voice_clone_tts_model: VoiceCloneTtsModel::default(),
    };
    let opened = ProviderSessionOpened {
        schema_version: SessionOpenedVersion::V1,
        session_id,
        direction_id: AudioDirection::Microphone,
        event_sequence: 1,
        negotiated_input_format: input_pcm_format(),
        negotiated_output_format: output_pcm_format(),
        capabilities: ProviderCapabilities {
            audio_output: RequiredTrue,
            transcript_delta: false,
            translation_delta: false,
            cancellation: true,
            cloud_egress: true,
        },
    };
    let close = CloseProviderSession {
        schema_version: CloseSessionVersion::V1,
        session_id,
        reason: CloseRequestReason::UserStop,
    };
    let closed = ProviderSessionClosed {
        schema_version: SessionClosedVersion::V1,
        session_id,
        direction_id: AudioDirection::Microphone,
        event_sequence: 9,
        reason: SessionCloseReason::UserStop,
    };

    assert_eq!(open.session_id, opened.session_id);
    assert_eq!(open.session_id, close.session_id);
    assert_eq!(open.provider_id, ProviderId::Gemini);
    assert_eq!(close.session_id, closed.session_id);
    assert_eq!(opened.capabilities.audio_output, RequiredTrue);
    assert!(opened.capabilities.cloud_egress);

    let expected: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/contract-fixtures/open_session.json"
    ))
    .expect("golden open-session payload");
    assert_eq!(serde_json::to_value(open).unwrap(), expected);

    let mut legacy_with_voice = expected.clone();
    legacy_with_voice["voice_profile"] = serde_json::json!({"gender": "male"});
    assert!(serde_json::from_value::<OpenProviderSession>(legacy_with_voice).is_err());

    let mut wrong_model = expected.clone();
    wrong_model["model_id"] = "gemini-2.0-flash".into();
    assert!(serde_json::from_value::<OpenProviderSession>(wrong_model).is_err());

    let mut legacy_gemini_model = expected.clone();
    legacy_gemini_model["model_id"] = "gemini-3.5-live-translate-preview".into();
    assert!(serde_json::from_value::<OpenProviderSession>(legacy_gemini_model).is_err());

    let mut wrong_version = expected.clone();
    wrong_version["schema_version"] = "translator.provider.health.v1".into();
    assert!(serde_json::from_value::<OpenProviderSession>(wrong_version).is_err());

    let mut legacy_defaults = expected.clone();
    legacy_defaults
        .as_object_mut()
        .unwrap()
        .remove("voice_clone_enabled");
    legacy_defaults
        .as_object_mut()
        .unwrap()
        .remove("voice_clone_tts_model");
    let decoded_default: OpenProviderSession =
        serde_json::from_value(legacy_defaults).expect("defaults should apply");
    assert!(!decoded_default.voice_clone_enabled);
    assert_eq!(
        decoded_default.voice_clone_tts_model.as_str(),
        DEFAULT_VOICE_CLONE_TTS_MODEL
    );

    let mut mic_cloned = expected.clone();
    mic_cloned["voice_clone_enabled"] = serde_json::json!(true);
    mic_cloned["voice_clone_tts_model"] = serde_json::json!("gemini-3.8-flash-tts");
    let decoded_cloned: OpenProviderSession =
        serde_json::from_value(mic_cloned).expect("microphone voice clone should deserialize");
    assert!(decoded_cloned.voice_clone_enabled);
    assert_eq!(
        decoded_cloned.voice_clone_tts_model.as_str(),
        "gemini-3.8-flash-tts"
    );

    let mut bad_tts_model = expected.clone();
    bad_tts_model["voice_clone_tts_model"] = serde_json::json!("gemini-unknown-tts");
    assert!(serde_json::from_value::<OpenProviderSession>(bad_tts_model).is_err());

    let mut speaker_cloned = expected;
    speaker_cloned["direction_id"] = serde_json::json!("speaker");
    speaker_cloned["voice_clone_enabled"] = serde_json::json!(true);
    assert!(serde_json::from_value::<OpenProviderSession>(speaker_cloned).is_err());
    assert!(
        serde_json::from_value::<CloseProviderSession>(serde_json::json!({
            "schema_version": "translator.provider.close_session.v1",
            "session_id": session_id,
            "reason": "provider_failure"
        }))
        .is_err()
    );
}

#[test]
fn runtime_debug_update_and_probe_have_distinct_versioned_contracts() {
    let session_id = Uuid::new_v4();
    let generation_id = Uuid::new_v4();
    let update = UpdateDebugText {
        schema_version: UpdateDebugTextVersion::V1,
        session_id,
        enabled: false,
    };
    let _probe = ProviderProbeRequest {
        schema_version: ProviderProbeRequestVersion::V1,
    };
    let response = ProviderProbeResponse {
        schema_version: ProviderProbeResponseVersion::V1,
        generation_id,
    };

    assert_eq!(update.session_id, session_id);
    assert!(!update.enabled);
    assert_eq!(response.generation_id, generation_id);
    assert!(
        serde_json::from_value::<UpdateDebugText>(serde_json::json!({
            "schema_version": "translator.provider.close_session.v1",
            "session_id": session_id,
            "enabled": false
        }))
        .is_err()
    );
    assert!(
        serde_json::from_value::<ProviderProbeRequest>(serde_json::json!({
            "schema_version": "translator.provider.probe_response.v1"
        }))
        .is_err()
    );
    assert!(
        serde_json::from_value::<ProviderProbeResponse>(serde_json::json!({
            "schema_version": "translator.provider.probe_request.v1",
            "generation_id": generation_id
        }))
        .is_err()
    );
}

#[test]
fn streaming_contracts_preserve_asymmetric_pcm_rates() {
    let session_id = Uuid::new_v4();
    let stream_id = Uuid::new_v4();
    let utterance_id = Uuid::new_v4();
    let input = ProviderInputFrame {
        schema_version: ProviderInputVersion::V1,
        session_id,
        direction_id: AudioDirection::Microphone,
        stream_id,
        utterance_id,
        sequence: 3,
        capture_monotonic_ns: 1_000_000,
        format: input_pcm_format(),
        target_language_code: TargetLanguageCode::try_new("es").unwrap(),
        end_of_utterance: false,
        pcm: vec![0, 1, 2, 3],
    };
    let audio = ProviderAudioDelta {
        schema_version: ProviderAudioDeltaVersion::V1,
        session_id,
        direction_id: AudioDirection::Microphone,
        stream_id,
        utterance_id,
        sequence: 0,
        event_sequence: 4,
        provider_monotonic_ns: 1_100_000,
        format: output_pcm_format(),
        pcm: vec![4, 5, 6, 7],
    };
    let latency = ProviderLatency {
        schema_version: ProviderLatencyVersion::V1,
        session_id,
        direction_id: AudioDirection::Microphone,
        stream_id,
        event_sequence: 5,
        utterance_id: Some(utterance_id),
        asr_first_text_ms: None,
        asr_final_text_ms: None,
        mt_first_text_ms: None,
        tts_first_audio_ms: Some(220),
        provider_total_ms: Some(475),
    };

    assert_eq!(input.sequence, 3);
    assert!(!input.end_of_utterance);
    assert_eq!(audio.event_sequence, 4);
    assert_eq!(latency.event_sequence, 5);

    let input_json = serde_json::to_value(input).unwrap();
    let audio_json = serde_json::to_value(audio).unwrap();
    assert_eq!(input_json["sample_rate_hz"], 16_000);
    assert_eq!(audio_json["sample_rate_hz"], 24_000);
    assert_eq!(audio_json["frame_duration_ms"], 20);
    assert!(input_json.get("format").is_none());
    assert!(audio_json.get("format").is_none());

    assert!(
        serde_json::from_value::<ProviderCapabilities>(serde_json::json!({
            "audio_output": false,
            "transcript_delta": false,
            "translation_delta": false,
            "cancellation": true,
            "cloud_egress": true
        }))
        .is_err()
    );
}

#[test]
fn pcm_format_rejects_values_outside_the_negotiated_contract() {
    assert!(PcmFormat::try_new(44_100, 1, SampleFormat::S16Le, 20).is_err());
    assert!(PcmFormat::try_new(16_000, 3, SampleFormat::S16Le, 20).is_err());
    assert!(PcmFormat::try_new(16_000, 1, SampleFormat::S16Le, 30).is_err());
    assert!(
        serde_json::from_str::<PcmFormat>(
            r#"{"sample_rate_hz":44100,"channels":1,"sample_format":"s16le","frame_duration_ms":20}"#
        )
        .is_err()
    );
}

#[test]
fn provider_error_rejects_unknown_or_content_derived_messages() {
    let marker = "private-spoken-marker";
    let unknown_field = format!(
        r#"{{"schema_version":"translator.provider.error.v1","session_id":"{}","direction_id":"speaker","event_sequence":1,"code":"provider_unavailable","retryable":true,"safe_message":"Provider is unavailable","transcript":"{}"}}"#,
        Uuid::new_v4(),
        marker
    );
    let content_derived_message = format!(
        r#"{{"schema_version":"translator.provider.error.v1","session_id":"{}","direction_id":"speaker","event_sequence":1,"code":"provider_unavailable","retryable":true,"safe_message":"{}"}}"#,
        Uuid::new_v4(),
        marker
    );
    let mismatched_static_message = format!(
        r#"{{"schema_version":"translator.provider.error.v1","session_id":"{}","direction_id":"speaker","event_sequence":1,"code":"provider_unavailable","retryable":true,"safe_message":"Provider authentication failed"}}"#,
        Uuid::new_v4()
    );

    assert!(serde_json::from_str::<PrivacySafeProviderError>(&unknown_field).is_err());
    assert!(serde_json::from_str::<PrivacySafeProviderError>(&content_derived_message).is_err());
    assert!(serde_json::from_str::<PrivacySafeProviderError>(&mismatched_static_message).is_err());
}

#[test]
fn privacy_safe_logging_projects_only_operational_error_fields() {
    let error = PrivacySafeProviderError::new(
        Uuid::new_v4(),
        AudioDirection::Speaker,
        11,
        SafeErrorCode::RateLimited,
        true,
    );

    let json = serde_json::to_string(&PrivacySafeLogEvent::from(&error)).expect("log event");

    assert!(json.contains("rate_limited"));
    assert!(json.contains("\"retryable\":true"));
    assert!(!json.contains("safe_message"));
    assert!(!json.contains("transcript"));
    assert!(!json.contains("pcm"));
}

#[test]
fn safe_error_codes_have_stable_messages() {
    assert_eq!(
        SafeErrorCode::UnsupportedLanguage.message(),
        "Target language is not supported"
    );
    assert_eq!(
        SafeErrorCode::RateLimited.message(),
        "Provider rate limit was reached"
    );
}
