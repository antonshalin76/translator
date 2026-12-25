use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

use axum::http::StatusCode;
use translator_audio::{
    AEC_SINK, AEC_SOURCE, AcousticSafety, AecCapability, DeviceHealth, DeviceSelectionState,
    DeviceState, OutputMode, PhysicalDevice,
};
use translator_daemon::{
    ActiveDuplexRuntime, AudioOperationGate, AudioOperationLease, DuplexRunner, DuplexRuntimeError,
    DuplexRuntimeHandle, InPlaceReconfigure, RuntimeSnapshot, RuntimeStore, TranslationController,
    resolve_duplex_audio_targets,
};
use uuid::Uuid;

#[derive(Default)]
struct FakeRunner {
    starts: AtomicUsize,
    stops: Arc<AtomicUsize>,
    snapshots: Mutex<Vec<RuntimeSnapshot>>,
}

impl DuplexRunner for FakeRunner {
    fn start(
        &self,
        snapshot: RuntimeSnapshot,
    ) -> Result<Box<dyn ActiveDuplexRuntime>, DuplexRuntimeError> {
        self.starts.fetch_add(1, Ordering::SeqCst);
        self.snapshots.lock().unwrap().push(snapshot);
        Ok(Box::new(FakeActive {
            stops: self.stops.clone(),
        }))
    }
}

struct FakeActive {
    stops: Arc<AtomicUsize>,
}

fn audio_snapshot(mode: OutputMode, aec_capability: AecCapability) -> RuntimeSnapshot {
    audio_snapshot_with_safety(mode, aec_capability, true)
}

fn audio_snapshot_with_safety(
    mode: OutputMode,
    aec_capability: AecCapability,
    full_duplex_allowed: bool,
) -> RuntimeSnapshot {
    let selection = |id, name: &str| DeviceSelectionState {
        health: DeviceHealth::Available,
        selected: Some(PhysicalDevice {
            id,
            name: name.to_owned(),
            description: name.to_owned(),
            active_port: None,
            active_port_type: None,
            available: true,
        }),
        pinned_name: Some(name.to_owned()),
        current_default: Some(name.to_owned()),
        pending_default: None,
    };
    RuntimeSnapshot {
        devices: Some(DeviceState {
            source: selection(1, "alsa_input.physical"),
            sink: selection(2, "alsa_output.physical"),
            acoustic: AcousticSafety {
                mode,
                aec_capability,
                full_duplex_allowed,
                warning: None,
            },
        }),
        ..RuntimeSnapshot::default()
    }
}

impl ActiveDuplexRuntime for FakeActive {
    fn stop(&mut self) -> Result<(), DuplexRuntimeError> {
        self.stops.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

#[test]
fn incoming_live_session_follows_the_source_until_stop() {
    use std::{
        env, fs, os::unix::fs::PermissionsExt, path::PathBuf, process::Command, thread,
        time::Duration,
    };
    use translator_audio::{
        AllowedApplication, AudioGraphState, GraphHealth, IncomingRoute, REMOTE_IN_SINK,
        RouteResolution, RoutingState,
    };
    use translator_daemon::{ProcessDuplexConfig, ProcessDuplexRunner};

    // Only the child test process sees the fake audio tools.
    let Ok(dir) = env::var("TRANSLATOR_FAKE_PULSE") else {
        let dir = tempfile::tempdir().unwrap();
        fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o700)).unwrap();
        let script = |file: &str, body: &str| {
            let path = dir.path().join(file);
            fs::write(&path, format!("#!/bin/sh\nset -eu\n{body}\n")).unwrap();
            fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
        };
        script("mock", "exec .venv/bin/python tests/mock_sidecar_entry.py");
        script("pacat", "exec /bin/cat >/dev/null");
        script(
            "parec",
            r#"printf x >> "$TRANSLATOR_FAKE_PULSE/${2#--device=}.starts"
exec /bin/sleep 60"#,
        );
        let result = Command::new(env::current_exe().unwrap())
            .args([
                "--exact",
                "incoming_live_session_follows_the_source_until_stop",
            ])
            .env("TRANSLATOR_FAKE_PULSE", dir.path())
            .env("PATH", dir.path())
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
        assert!(dir.path().join("speaker.sessions").exists());
        return;
    };
    let dir = PathBuf::from(dir);
    let config = ProcessDuplexConfig::from_runtime(
        dir.join("mock"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../sidecar"),
        dir.join("sidecar.sock"),
    )
    .unwrap();
    let store = RuntimeStore::default();
    let runner = ProcessDuplexRunner::with_store(config, store.clone());
    let mut snapshot = audio_snapshot(OutputMode::Headphones, AecCapability::Unavailable);
    snapshot.audio_graph = Some(AudioGraphState {
        health: GraphHealth::Ready,
        endpoints: vec![],
        owned_module_ids: vec![],
        safe_error: None,
    });
    snapshot.directions[0].enabled = false;
    snapshot.directions[1].enabled = true;
    let routed = RoutingState {
        candidates: vec![],
        source_outputs: vec![],
        conflicting_stream_ids: vec![],
        active_route: Some(IncomingRoute {
            stream_id: 1,
            application: AllowedApplication::Chrome,
            stable_app_key: "chrome".into(),
            original_sink_id: 2,
            original_sink_name: "alsa_output.physical".into(),
            target_sink_name: REMOTE_IN_SINK.into(),
            route_method: Default::default(),
            pipewire_node_name: None,
        }),
        resolution: RouteResolution::Routed,
    };
    let read = |name: &str| fs::read_to_string(dir.join(name)).unwrap_or_default();
    let wait = |name: &str, count| {
        let start = std::time::Instant::now();
        while read(name)
            .matches(if name.ends_with(".starts") { "x" } else { "\n" })
            .count()
            < count
        {
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "waiting for {name} #{count}"
            );
            thread::sleep(Duration::from_millis(10));
        }
    };
    let mut runtime = runner.start(snapshot.clone()).unwrap();
    assert!(read("speaker.sessions").is_empty());
    snapshot.directions[0].enabled = true;
    assert_eq!(
        runtime.reconfigure(snapshot.clone()).unwrap(),
        Ok(InPlaceReconfigure::Applied)
    );
    wait("alsa_input.physical.starts", 1);
    assert!(read("speaker.sessions").is_empty());
    let capture = format!("{REMOTE_IN_SINK}.monitor.starts");
    // Every loss of a valid route closes exactly one incoming session.
    let losses = [
        Some(RouteResolution::RouteRemoved),
        Some(RouteResolution::NoCandidate),
        Some(RouteResolution::AwaitingSelection),
        Some(RouteResolution::RouteConflict),
        None,
    ];
    for (i, loss) in losses.into_iter().enumerate() {
        store.set_routes(routed.clone());
        wait("speaker.sessions", 2 * i + 1);
        wait(&capture, i + 1);
        store.set_routes(routed.clone());
        if let Some(resolution) = loss {
            let mut state = routed.clone();
            state.resolution = resolution;
            if resolution == RouteResolution::RouteConflict {
                state.conflicting_stream_ids.push(2);
            } else {
                state.active_route = None;
            }
            store.set_routes(state);
        } else {
            store.clear_routes("discovery_failed");
            // A fast restoration must not hide the intervening disconnect.
            store.set_routes(routed.clone());
        }
        wait("speaker.sessions", 2 * (i + 1));
    }
    let sessions = losses.len() + 1;
    wait(&capture, sessions);
    store.clear_routes("removed");
    wait("speaker.sessions", 2 * sessions);
    assert_eq!(read("mic.sessions").lines().count(), 1);
    assert_eq!(read("alsa_input.physical.starts"), "x");
    runtime.stop().unwrap();
    store.set_routes(routed.clone());
    let log = read("speaker.sessions");
    let entries = log.lines().collect::<Vec<_>>();
    assert_eq!(entries.len(), 2 * sessions);
    assert_eq!(
        entries
            .iter()
            .step_by(2)
            .collect::<std::collections::HashSet<_>>()
            .len(),
        sessions
    );
    for pair in entries.chunks_exact(2) {
        assert_eq!(
            pair[0].strip_prefix('+').unwrap(),
            pair[1].strip_prefix('-').unwrap()
        );
    }

    // An isolated mic failure before the first route must not disarm the speaker.
    store.clear_routes("no_source");
    store
        .set_direction(translator_daemon::DirectionPatch {
            direction_id: translator_core::AudioDirection::Microphone,
            enabled: Some(true),
            target_language: None,
            echo_target_language: None,
            voice_clone_enabled: None,
            voice_clone_tts_model: None,
        })
        .unwrap();
    fs::write(dir.join("mic.reject"), []).unwrap();
    let mut runtime = runner.start(snapshot).unwrap();
    let start = std::time::Instant::now();
    while store.snapshot().directions[0].last_error_code.as_deref() != Some("direction_unavailable")
    {
        assert!(start.elapsed() < Duration::from_secs(5));
        thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(read("speaker.sessions"), log);
    store.set_routes(routed);
    wait(&capture, sessions + 1);
    runtime.stop().unwrap();
}

#[test]
fn translation_controller_is_single_flight_and_can_restart_after_stop() {
    let runner = Arc::new(FakeRunner::default());
    let controller = DuplexRuntimeHandle::with_runner(runner.clone());

    controller.start(RuntimeSnapshot::default()).unwrap();
    let duplicate = controller.start(RuntimeSnapshot::default()).unwrap_err();
    assert_eq!(duplicate.status, StatusCode::CONFLICT);
    assert_eq!(duplicate.code, "translation_already_running");

    controller.stop().unwrap();
    assert_eq!(runner.stops.load(Ordering::SeqCst), 1);
    controller.start(RuntimeSnapshot::default()).unwrap();
    controller.stop().unwrap();
    assert_eq!(runner.starts.load(Ordering::SeqCst), 2);
    assert_eq!(runner.stops.load(Ordering::SeqCst), 2);
}

#[test]
fn translation_controller_rejects_stop_when_idle() {
    let controller = DuplexRuntimeHandle::with_runner(Arc::new(FakeRunner::default()));
    let error = controller.stop().unwrap_err();
    assert_eq!(error.status, StatusCode::CONFLICT);
    assert_eq!(error.code, "translation_not_running");
}

#[test]
fn shared_gate_blocks_production_while_human_round_trip_owns_audio() {
    let gate = AudioOperationGate::new();
    let self_test = gate.acquire_human_round_trip(Uuid::new_v4()).unwrap();
    let runner = Arc::new(FakeRunner::default());
    let controller = DuplexRuntimeHandle::with_runner_and_gate(runner.clone(), gate);

    let error = controller.start(RuntimeSnapshot::default()).unwrap_err();

    assert_eq!(error.status, StatusCode::CONFLICT);
    assert_eq!(error.code, "audio_operation_busy");
    assert_eq!(runner.starts.load(Ordering::SeqCst), 0);
    drop(self_test);
    controller.start(RuntimeSnapshot::default()).unwrap();
    controller.stop().unwrap();
}

#[test]
fn audio_targets_use_aec_when_valid_and_physical_fallback_otherwise() {
    let headphones = resolve_duplex_audio_targets(&audio_snapshot(
        OutputMode::Headphones,
        AecCapability::Unavailable,
    ))
    .unwrap();
    assert_eq!(headphones.microphone_capture, "alsa_input.physical");
    assert_eq!(headphones.speaker_playback, "alsa_output.physical");

    let aec_headphones = resolve_duplex_audio_targets(&audio_snapshot(
        OutputMode::Headphones,
        AecCapability::ValidatedFor {
            source_name: "alsa_input.physical".to_owned(),
            sink_name: "alsa_output.physical".to_owned(),
        },
    ))
    .unwrap();
    assert_eq!(aec_headphones.microphone_capture, AEC_SOURCE);
    assert_eq!(aec_headphones.speaker_playback, AEC_SINK);

    let open_speaker = resolve_duplex_audio_targets(&audio_snapshot(
        OutputMode::OpenSpeaker,
        AecCapability::AvailableUnvalidated,
    ))
    .unwrap();
    assert_eq!(open_speaker.microphone_capture, "alsa_input.physical");
    assert_eq!(open_speaker.speaker_playback, "alsa_output.physical");

    let stale_aec = resolve_duplex_audio_targets(&audio_snapshot(
        OutputMode::OpenSpeaker,
        AecCapability::ValidatedFor {
            source_name: "alsa_input.other".to_owned(),
            sink_name: "alsa_output.physical".to_owned(),
        },
    ))
    .unwrap();
    assert_eq!(stale_aec.microphone_capture, "alsa_input.physical");
    assert_eq!(stale_aec.speaker_playback, "alsa_output.physical");

    let validated = resolve_duplex_audio_targets(&audio_snapshot(
        OutputMode::OpenSpeaker,
        AecCapability::ValidatedFor {
            source_name: "alsa_input.physical".to_owned(),
            sink_name: "alsa_output.physical".to_owned(),
        },
    ))
    .unwrap();
    assert_eq!(validated.microphone_capture, AEC_SOURCE);
    assert_eq!(validated.speaker_playback, AEC_SINK);
}

#[test]
fn audio_targets_fall_back_to_physical_devices_when_acoustic_safety_is_not_validated() {
    for mode in [OutputMode::OpenSpeaker, OutputMode::UnknownUnsafe] {
        let targets = resolve_duplex_audio_targets(&audio_snapshot_with_safety(
            mode,
            AecCapability::Unavailable,
            false,
        ))
        .unwrap();

        assert_eq!(targets.microphone_capture, "alsa_input.physical");
        assert_eq!(targets.speaker_playback, "alsa_output.physical");
        assert_eq!(targets.microphone_playback, "translator_mic_out");
        assert_eq!(targets.speaker_capture, "translator_remote_in.monitor");
    }
}

#[test]
fn live_debug_text_privacy_gate_clears_on_disable_or_stop() {
    let store = RuntimeStore::default();
    let mut sub = store.subscribe_debug_text();
    assert!(!*sub.borrow());

    assert!(!store.record_live_debug_text(
        translator_core::AudioDirection::Microphone,
        Some(("secret".to_owned(), true)),
        Some(("secret translation".to_owned(), true)),
    ));
    assert_eq!(store.debug_text_snapshot(), (false, Vec::new()));

    store.set_debug_text_enabled(true);
    assert!(sub.has_changed().unwrap());
    assert!(*sub.borrow_and_update());
    // 1. Streaming deltas accumulate and empty finished=True closes turn cleanly.
    assert!(store.record_live_debug_text(
        translator_core::AudioDirection::Microphone,
        Some(("При".to_owned(), false)),
        None,
    ));
    assert!(store.record_live_debug_text(
        translator_core::AudioDirection::Microphone,
        Some(("вет".to_owned(), true)),
        Some(("Hello".to_owned(), false)),
    ));
    assert!(store.record_live_debug_text(
        translator_core::AudioDirection::Microphone,
        Some((String::new(), true)),
        Some((" world".to_owned(), true)),
    ));
    // 2. Simultaneous turn: finalized transcript followed by Turn 2 opens a new row when
    //    Turn 1 has already finished translation, OR preserves Turn 1 row on new turn.
    assert!(store.record_live_debug_text(
        translator_core::AudioDirection::Speaker,
        Some(("First".to_owned(), true)),
        Some(("Первый".to_owned(), false)),
    ));
    assert!(store.record_live_debug_text(
        translator_core::AudioDirection::Speaker,
        Some(("Second".to_owned(), false)),
        None,
    ));
    let (enabled, events) = store.debug_text_snapshot();
    assert!(enabled);
    assert_eq!(events.len(), 3);
    assert_eq!(
        events[0],
        translator_daemon::DebugTextEvent::for_direction(
            translator_core::AudioDirection::Microphone,
            "Привет",
            "Hello world",
        )
    );
    assert_eq!(
        events[1],
        translator_daemon::DebugTextEvent::for_direction(
            translator_core::AudioDirection::Speaker,
            "First",
            "Первый",
        )
    );
    assert_eq!(
        events[2],
        translator_daemon::DebugTextEvent::for_direction(
            translator_core::AudioDirection::Speaker,
            "Second",
            "",
        )
    );
    // 3. Partial chunks exceeding 1 MiB roll over cleanly instead of stalling forever.
    let big_chunk = "x".repeat(700 * 1024);
    assert!(store.record_live_debug_text(
        translator_core::AudioDirection::Microphone,
        Some((big_chunk.clone(), false)),
        None,
    ));
    assert!(store.record_live_debug_text(
        translator_core::AudioDirection::Microphone,
        Some((big_chunk, false)),
        None,
    ));

    let serialized_status = serde_json::to_value(store.snapshot()).unwrap();
    assert!(serialized_status.get("latest_debug_text").is_none());

    store.set_debug_text_enabled(false);
    assert_eq!(store.debug_text_snapshot(), (false, Vec::new()));
}

#[test]
fn fatal_background_exit_releases_gate_and_allows_restart_without_stop() {
    struct CrashableRunner {
        starts: AtomicUsize,
        finished: Arc<AtomicBool>,
        held_lease: Arc<Mutex<Option<AudioOperationLease>>>,
    }

    impl DuplexRunner for CrashableRunner {
        fn start(
            &self,
            _snapshot: RuntimeSnapshot,
        ) -> Result<Box<dyn ActiveDuplexRuntime>, DuplexRuntimeError> {
            unreachable!("controller calls start_with_lease");
        }

        fn start_with_lease(
            &self,
            _snapshot: RuntimeSnapshot,
            lease: AudioOperationLease,
        ) -> Result<(Box<dyn ActiveDuplexRuntime>, Option<AudioOperationLease>), DuplexRuntimeError>
        {
            self.starts.fetch_add(1, Ordering::SeqCst);
            *self.held_lease.lock().unwrap() = Some(lease);
            self.finished.store(false, Ordering::Release);
            struct CrashableActive {
                finished: Arc<AtomicBool>,
            }
            impl ActiveDuplexRuntime for CrashableActive {
                fn stop(&mut self) -> Result<(), DuplexRuntimeError> {
                    Ok(())
                }

                fn is_finished(&self) -> bool {
                    self.finished.load(Ordering::Acquire)
                }
            }
            Ok((
                Box::new(CrashableActive {
                    finished: Arc::clone(&self.finished),
                }),
                None,
            ))
        }
    }

    let gate = AudioOperationGate::new();
    let finished = Arc::new(AtomicBool::new(false));
    let held_lease = Arc::new(Mutex::new(None));
    let runner = Arc::new(CrashableRunner {
        starts: AtomicUsize::new(0),
        finished: Arc::clone(&finished),
        held_lease: Arc::clone(&held_lease),
    });
    let controller = DuplexRuntimeHandle::with_runner_and_gate(runner.clone(), gate.clone());

    controller.start(RuntimeSnapshot::default()).unwrap();
    assert!(controller.is_running());

    // Simulate background thread fatal crash: lease is released and finished flips true without stop().
    if let Some(mut lease) = held_lease.lock().unwrap().take() {
        assert!(lease.release());
    }
    finished.store(true, Ordering::Release);

    assert!(!controller.is_running());
    // Stop after fatal exit must report not-running after reaping the finished handle.
    assert_eq!(
        controller.stop().unwrap_err().code,
        "translation_not_running"
    );
    // Round-trip self-test can acquire the shared gate immediately.
    let round_trip_lease = gate.acquire_human_round_trip(Uuid::new_v4()).unwrap();
    drop(round_trip_lease);
    // Starting production again reaps any finished handle cleanly without returning 409.
    controller.start(RuntimeSnapshot::default()).unwrap();
    assert_eq!(runner.starts.load(Ordering::SeqCst), 2);
    controller.stop().unwrap();
}

#[test]
fn reconfigure_holds_audio_operation_gate_lease_across_stop_and_start() {
    struct LeaseObservingRunner {
        gate: AudioOperationGate,
        starts: AtomicUsize,
        snapshots: Mutex<Vec<RuntimeSnapshot>>,
        gate_busy_during_second_start: AtomicBool,
    }

    impl DuplexRunner for LeaseObservingRunner {
        fn start(
            &self,
            _snapshot: RuntimeSnapshot,
        ) -> Result<Box<dyn ActiveDuplexRuntime>, DuplexRuntimeError> {
            unreachable!("controller calls start_with_lease");
        }

        fn start_with_lease(
            &self,
            snapshot: RuntimeSnapshot,
            lease: AudioOperationLease,
        ) -> Result<(Box<dyn ActiveDuplexRuntime>, Option<AudioOperationLease>), DuplexRuntimeError>
        {
            let count = self.starts.fetch_add(1, Ordering::SeqCst);
            self.snapshots.lock().unwrap().push(snapshot);
            if count == 1 {
                self.gate_busy_during_second_start.store(
                    self.gate.acquire_human_round_trip(Uuid::new_v4()).is_err(),
                    Ordering::SeqCst,
                );
            }
            struct LeaseHoldingActive {
                lease: Mutex<Option<AudioOperationLease>>,
            }
            impl ActiveDuplexRuntime for LeaseHoldingActive {
                fn stop(&mut self) -> Result<(), DuplexRuntimeError> {
                    if let Some(mut lease) = self.lease.lock().unwrap().take() {
                        let _ = lease.release();
                    }
                    Ok(())
                }

                fn stop_for_reconfigure(
                    &mut self,
                ) -> Result<Option<AudioOperationLease>, DuplexRuntimeError> {
                    Ok(self.lease.lock().unwrap().take())
                }
            }
            Ok((
                Box::new(LeaseHoldingActive {
                    lease: Mutex::new(Some(lease)),
                }),
                None,
            ))
        }
    }

    let gate = AudioOperationGate::new();
    let runner = Arc::new(LeaseObservingRunner {
        gate: gate.clone(),
        starts: AtomicUsize::new(0),
        snapshots: Mutex::new(Vec::new()),
        gate_busy_during_second_start: AtomicBool::new(false),
    });
    let controller = DuplexRuntimeHandle::with_runner_and_gate(runner.clone(), gate.clone());

    controller.start(RuntimeSnapshot::default()).unwrap();
    let mut updated = RuntimeSnapshot::default();
    updated.directions[0].enabled = true;
    controller.reconfigure(updated).unwrap();

    assert!(runner.gate_busy_during_second_start.load(Ordering::SeqCst));
    assert_eq!(runner.starts.load(Ordering::SeqCst), 2);
    assert!(runner.snapshots.lock().unwrap()[1].directions[0].enabled);

    controller.stop().unwrap();
    let round_trip = gate.acquire_human_round_trip(Uuid::new_v4()).unwrap();
    drop(round_trip);
}

#[test]
fn reconfigure_returns_ok_without_restarting_after_background_fatal_exit() {
    struct FatalStoppingRunner {
        starts: AtomicUsize,
        finished: Arc<AtomicBool>,
        held_lease: Arc<Mutex<Option<AudioOperationLease>>>,
    }

    impl DuplexRunner for FatalStoppingRunner {
        fn start(
            &self,
            _snapshot: RuntimeSnapshot,
        ) -> Result<Box<dyn ActiveDuplexRuntime>, DuplexRuntimeError> {
            unreachable!("controller calls start_with_lease");
        }

        fn start_with_lease(
            &self,
            _snapshot: RuntimeSnapshot,
            lease: AudioOperationLease,
        ) -> Result<(Box<dyn ActiveDuplexRuntime>, Option<AudioOperationLease>), DuplexRuntimeError>
        {
            self.starts.fetch_add(1, Ordering::SeqCst);
            *self.held_lease.lock().unwrap() = Some(lease);
            struct FatalStoppingActive {
                finished: Arc<AtomicBool>,
                held_lease: Arc<Mutex<Option<AudioOperationLease>>>,
            }
            impl ActiveDuplexRuntime for FatalStoppingActive {
                fn stop(&mut self) -> Result<(), DuplexRuntimeError> {
                    if let Some(mut lease) = self.held_lease.lock().unwrap().take() {
                        let _ = lease.release();
                    }
                    Ok(())
                }

                fn stop_for_reconfigure(
                    &mut self,
                ) -> Result<Option<AudioOperationLease>, DuplexRuntimeError> {
                    if let Some(mut lease) = self.held_lease.lock().unwrap().take() {
                        let _ = lease.release();
                    }
                    Ok(None)
                }

                fn is_finished(&self) -> bool {
                    self.finished.load(Ordering::Acquire)
                }
            }
            Ok((
                Box::new(FatalStoppingActive {
                    finished: Arc::clone(&self.finished),
                    held_lease: Arc::clone(&self.held_lease),
                }),
                None,
            ))
        }
    }

    let gate = AudioOperationGate::new();
    let finished = Arc::new(AtomicBool::new(false));
    let held_lease = Arc::new(Mutex::new(None));
    let runner = Arc::new(FatalStoppingRunner {
        starts: AtomicUsize::new(0),
        finished: Arc::clone(&finished),
        held_lease: Arc::clone(&held_lease),
    });
    let controller = DuplexRuntimeHandle::with_runner_and_gate(runner.clone(), gate.clone());

    // Case 1: stop_for_reconfigure raced background fatal exit (is_finished == false, reclaimed == None).
    controller.start(RuntimeSnapshot::default()).unwrap();
    controller.reconfigure(RuntimeSnapshot::default()).unwrap();
    assert_eq!(runner.starts.load(Ordering::SeqCst), 1);
    assert!(!controller.is_running());

    // Case 2: reap_finished already sees finished == true before reconfigure runs.
    controller.start(RuntimeSnapshot::default()).unwrap();
    if let Some(mut lease) = held_lease.lock().unwrap().take() {
        assert!(lease.release());
    }
    finished.store(true, Ordering::Release);
    controller.reconfigure(RuntimeSnapshot::default()).unwrap();
    assert_eq!(runner.starts.load(Ordering::SeqCst), 2);
    assert!(!controller.is_running());

    let round_trip = gate.acquire_human_round_trip(Uuid::new_v4()).unwrap();
    drop(round_trip);
}

#[test]
fn reconfigure_prefers_in_place_updates_and_preserves_gate_lease() {
    #[derive(Clone, Copy)]
    enum Mode {
        Applied,
        RuntimeExited,
        InvalidConfig,
    }

    struct InPlaceRunner {
        gate: AudioOperationGate,
        starts: AtomicUsize,
        stops: Arc<AtomicUsize>,
        reconfigure_calls: Arc<AtomicUsize>,
        mode: Arc<Mutex<Mode>>,
    }

    impl DuplexRunner for InPlaceRunner {
        fn start(
            &self,
            _snapshot: RuntimeSnapshot,
        ) -> Result<Box<dyn ActiveDuplexRuntime>, DuplexRuntimeError> {
            unreachable!("controller calls start_with_lease");
        }

        fn start_with_lease(
            &self,
            _snapshot: RuntimeSnapshot,
            lease: AudioOperationLease,
        ) -> Result<(Box<dyn ActiveDuplexRuntime>, Option<AudioOperationLease>), DuplexRuntimeError>
        {
            self.starts.fetch_add(1, Ordering::SeqCst);
            struct InPlaceActive {
                stops: Arc<AtomicUsize>,
                reconfigure_calls: Arc<AtomicUsize>,
                mode: Arc<Mutex<Mode>>,
                lease: Option<AudioOperationLease>,
            }
            impl ActiveDuplexRuntime for InPlaceActive {
                fn stop(&mut self) -> Result<(), DuplexRuntimeError> {
                    self.stops.fetch_add(1, Ordering::SeqCst);
                    if let Some(mut lease) = self.lease.take() {
                        let _ = lease.release();
                    }
                    Ok(())
                }

                fn reconfigure(
                    &mut self,
                    _snapshot: RuntimeSnapshot,
                ) -> Option<Result<InPlaceReconfigure, DuplexRuntimeError>> {
                    self.reconfigure_calls.fetch_add(1, Ordering::SeqCst);
                    match *self.mode.lock().unwrap() {
                        Mode::Applied => Some(Ok(InPlaceReconfigure::Applied)),
                        Mode::RuntimeExited => Some(Ok(InPlaceReconfigure::RuntimeExited)),
                        Mode::InvalidConfig => Some(Err(DuplexRuntimeError::InvalidConfiguration)),
                    }
                }
            }
            Ok((
                Box::new(InPlaceActive {
                    stops: Arc::clone(&self.stops),
                    reconfigure_calls: Arc::clone(&self.reconfigure_calls),
                    mode: Arc::clone(&self.mode),
                    lease: Some(lease),
                }),
                None,
            ))
        }
    }

    let gate = AudioOperationGate::new();
    let mode = Arc::new(Mutex::new(Mode::Applied));
    let runner = Arc::new(InPlaceRunner {
        gate: gate.clone(),
        starts: AtomicUsize::new(0),
        stops: Arc::new(AtomicUsize::new(0)),
        reconfigure_calls: Arc::new(AtomicUsize::new(0)),
        mode: Arc::clone(&mode),
    });
    let controller = DuplexRuntimeHandle::with_runner_and_gate(runner.clone(), gate.clone());

    // 1. InPlaceReconfigure::Applied preserves the single active runtime & gate lease (no restart).
    controller.start(RuntimeSnapshot::default()).unwrap();
    let mut updated = RuntimeSnapshot::default();
    updated.directions[0].enabled = true;
    controller.reconfigure(updated.clone()).unwrap();
    assert_eq!(runner.starts.load(Ordering::SeqCst), 1);
    assert_eq!(runner.stops.load(Ordering::SeqCst), 0);
    assert_eq!(runner.reconfigure_calls.load(Ordering::SeqCst), 1);
    assert!(controller.is_running());
    assert!(gate.acquire_human_round_trip(Uuid::new_v4()).is_err());

    // 2. InPlaceReconfigure::RuntimeExited reaps active runtime & releases gate without restart.
    *mode.lock().unwrap() = Mode::RuntimeExited;
    controller.reconfigure(updated.clone()).unwrap();
    assert_eq!(runner.starts.load(Ordering::SeqCst), 1);
    assert_eq!(runner.stops.load(Ordering::SeqCst), 1);
    assert!(!controller.is_running());
    let rt_lease = gate.acquire_human_round_trip(Uuid::new_v4()).unwrap();
    drop(rt_lease);

    // 3. InvalidConfiguration error stops active runtime, releases gate, and returns CONFLICT.
    *mode.lock().unwrap() = Mode::InvalidConfig;
    controller.start(RuntimeSnapshot::default()).unwrap();
    let err = controller.reconfigure(updated).unwrap_err();
    assert_eq!(err.status, StatusCode::CONFLICT);
    assert_eq!(err.code, "translation_precondition_failed");
    assert!(!controller.is_running());
    assert!(runner.gate.acquire_human_round_trip(Uuid::new_v4()).is_ok());
}
