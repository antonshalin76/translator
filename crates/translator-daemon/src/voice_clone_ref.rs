use std::ffi::CString;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Component, Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use axum::http::StatusCode;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use rustix::fs::{
    AtFlags, CWD, Dir, FileType, FlockOperation, Mode, OFlags, flock, linkat, mkdirat, openat,
    renameat, statat, unlinkat,
};
use rustix::io::Errno;
use uuid::Uuid;

use crate::{AudioOperationGate, ControlFailure, RuntimeStore, VoiceCloneReferenceController};

pub const VOICE_CLONE_SUBDIR: &str = "voice-clone";
pub const REFERENCE_WAV_FILENAME: &str = "reference.wav";
pub const REFERENCE_TXT_FILENAME: &str = "reference.txt";

pub const MAX_UPLOAD_WAV_BYTES: usize = 5 * 1024 * 1024;
pub const MAX_UPLOAD_BODY_BYTES: usize = 8 * 1024 * 1024;
pub const MIN_SAMPLE_RATE_HZ: u32 = 8_000;
pub const MAX_SAMPLE_RATE_HZ: u32 = 48_000;
pub const MIN_DURATION_MS: u32 = 2_000;
pub const MAX_DURATION_MS: u32 = 30_000;
pub const UPLOAD_MIN_RMS: f64 = 50.0;
pub const RECORD_MIN_RMS: f64 = 100.0;
pub const MAX_REF_TEXT_CHARS: usize = 500;

pub const RECORD_SAMPLE_RATE_HZ: u32 = 24_000;
pub const RECORD_DURATION_SECS: usize = 6;
pub const RECORD_PCM_BYTES: usize = RECORD_SAMPLE_RATE_HZ as usize * 2 * RECORD_DURATION_SECS;
pub const RECORD_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VoiceCloneReferenceInfo {
    pub present: bool,
    pub deletable: bool,
    pub duration_ms: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoiceCloneReferenceError {
    AudioOperationBusy,
    MicrophoneUnavailable,
    ReferenceTooQuiet,
    InvalidReferenceAudio,
    InvalidReferenceText,
    ReferencePayloadTooLarge,
    RecordingFailed,
    StorageFailed,
}

impl VoiceCloneReferenceError {
    pub const fn as_control_failure(self) -> ControlFailure {
        match self {
            Self::AudioOperationBusy => ControlFailure {
                status: StatusCode::CONFLICT,
                code: "audio_operation_busy",
            },
            Self::MicrophoneUnavailable => ControlFailure {
                status: StatusCode::SERVICE_UNAVAILABLE,
                code: "microphone_unavailable",
            },
            Self::ReferenceTooQuiet => ControlFailure {
                status: StatusCode::UNPROCESSABLE_ENTITY,
                code: "reference_too_quiet",
            },
            Self::InvalidReferenceAudio => ControlFailure {
                status: StatusCode::BAD_REQUEST,
                code: "invalid_reference_audio",
            },
            Self::InvalidReferenceText => ControlFailure {
                status: StatusCode::BAD_REQUEST,
                code: "invalid_reference_text",
            },
            Self::ReferencePayloadTooLarge => ControlFailure {
                status: StatusCode::PAYLOAD_TOO_LARGE,
                code: "body_too_large",
            },
            Self::RecordingFailed => ControlFailure {
                status: StatusCode::SERVICE_UNAVAILABLE,
                code: "voice_clone_record_failed",
            },
            Self::StorageFailed => ControlFailure {
                status: StatusCode::INTERNAL_SERVER_ERROR,
                code: "voice_clone_storage_failed",
            },
        }
    }
}

pub trait ReferenceRecorder: Send + Sync {
    fn record_24k_mono_6s(&self, source_name: &str) -> Result<Vec<u8>, VoiceCloneReferenceError>;
}

#[derive(Debug, Default)]
pub struct ParecReferenceRecorder;

impl ReferenceRecorder for ParecReferenceRecorder {
    fn record_24k_mono_6s(&self, source_name: &str) -> Result<Vec<u8>, VoiceCloneReferenceError> {
        let mut child = Command::new("parec")
            .args([
                "--raw",
                "--format=s16le",
                "--channels=1",
                "--rate=24000",
                "--latency-msec=40",
                "-d",
                source_name,
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|_| VoiceCloneReferenceError::RecordingFailed)?;

        let mut stdout = child
            .stdout
            .take()
            .ok_or(VoiceCloneReferenceError::RecordingFailed)?;

        struct ChildKillGuard(Option<Child>);
        impl Drop for ChildKillGuard {
            fn drop(&mut self) {
                if let Some(mut child) = self.0.take() {
                    let _ = child.kill();
                    let _ = child.wait();
                }
            }
        }
        let mut guard = ChildKillGuard(Some(child));

        let (tx, rx) = mpsc::channel::<Result<Vec<u8>, ()>>();
        let reader = thread::spawn(move || {
            let mut buf = vec![0u8; RECORD_PCM_BYTES];
            let mut filled = 0usize;
            while filled < buf.len() {
                match stdout.read(&mut buf[filled..]) {
                    Ok(0) => {
                        let _ = tx.send(Err(()));
                        return;
                    }
                    Ok(n) => filled += n,
                    Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => {
                        let _ = tx.send(Err(()));
                        return;
                    }
                }
            }
            let _ = tx.send(Ok(buf));
        });

        let deadline = Instant::now() + RECORD_TIMEOUT;
        let received = match rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
            Ok(Ok(pcm)) => Ok(pcm),
            _ => Err(VoiceCloneReferenceError::RecordingFailed),
        };
        // Stop parec before joining the reader thread so it cannot block on stdout.
        if let Some(mut child) = guard.0.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        let _ = reader.join();
        received
    }
}

#[derive(Debug, Clone)]
pub struct VoiceCloneReferenceStore {
    dir: PathBuf,
}

impl VoiceCloneReferenceStore {
    pub fn new(dir: PathBuf) -> Self {
        Self { dir }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn wav_path(&self) -> PathBuf {
        self.dir.join(REFERENCE_WAV_FILENAME)
    }

    pub fn txt_path(&self) -> PathBuf {
        self.dir.join(REFERENCE_TXT_FILENAME)
    }

    pub fn inspect(&self) -> VoiceCloneReferenceInfo {
        self.inspect_status().0
    }

    pub fn inspect_status(&self) -> (VoiceCloneReferenceInfo, Option<&'static str>) {
        let dir_fd = match open_verified_dir(&self.dir, false) {
            Ok(Some(fd)) => fd,
            Ok(None) => {
                return (
                    VoiceCloneReferenceInfo {
                        present: false,
                        deletable: false,
                        duration_ms: None,
                    },
                    None,
                );
            }
            Err(_) => {
                return (
                    VoiceCloneReferenceInfo {
                        present: false,
                        deletable: false,
                        duration_ms: None,
                    },
                    Some(
                        VoiceCloneReferenceError::StorageFailed
                            .as_control_failure()
                            .code,
                    ),
                );
            }
        };
        // Share managed-entry validation with commit/delete so inspect() never advertises
        // a usable or deletable state when an invalid companion or auxiliary entry (e.g. a
        // directory at `reference.txt` or `.tmp-stale`) would cause delete/replace to fail.
        let Ok(has_deletable_entries) = validate_managed_entries_at(&dir_fd) else {
            return (
                VoiceCloneReferenceInfo {
                    present: false,
                    deletable: false,
                    duration_ms: None,
                },
                Some(
                    VoiceCloneReferenceError::StorageFailed
                        .as_control_failure()
                        .code,
                ),
            );
        };
        // If a prior commit left an unrecovered `.bak-wav-*` or `.commit-pending-*` marker,
        // the WAV+TXT pair may be incomplete or mismatched — mark reference unavailable until
        // replaced or deleted, while keeping `deletable` accurate so the UI still exposes Delete.
        if !matches!(has_incomplete_commit_marker_at(&dir_fd), Ok(false)) {
            return (
                VoiceCloneReferenceInfo {
                    present: false,
                    deletable: has_deletable_entries,
                    duration_ms: None,
                },
                None,
            );
        }
        let Ok(Some(file)) = open_regular_readonly_at(&dir_fd, REFERENCE_WAV_FILENAME) else {
            return (
                VoiceCloneReferenceInfo {
                    present: false,
                    deletable: has_deletable_entries,
                    duration_ms: None,
                },
                None,
            );
        };
        let Ok(meta) = file.metadata() else {
            return (
                VoiceCloneReferenceInfo {
                    present: false,
                    deletable: has_deletable_entries,
                    duration_ms: None,
                },
                None,
            );
        };
        if meta.len() == 0 || meta.len() > MAX_UPLOAD_WAV_BYTES as u64 {
            return (
                VoiceCloneReferenceInfo {
                    present: false,
                    deletable: has_deletable_entries,
                    duration_ms: None,
                },
                None,
            );
        }
        let mut bytes = Vec::with_capacity(meta.len() as usize);
        if file
            .take(MAX_UPLOAD_WAV_BYTES as u64 + 1)
            .read_to_end(&mut bytes)
            .is_err()
            || bytes.len() > MAX_UPLOAD_WAV_BYTES
        {
            return (
                VoiceCloneReferenceInfo {
                    present: false,
                    deletable: has_deletable_entries,
                    duration_ms: None,
                },
                None,
            );
        }
        match parse_and_normalize_wav(&bytes, 0.0) {
            Ok((_, duration_ms)) => (
                VoiceCloneReferenceInfo {
                    present: true,
                    deletable: has_deletable_entries,
                    duration_ms: Some(duration_ms),
                },
                None,
            ),
            Err(_) => (
                VoiceCloneReferenceInfo {
                    present: false,
                    deletable: has_deletable_entries,
                    duration_ms: None,
                },
                None,
            ),
        }
    }

    pub fn save_uploaded_wav(
        &self,
        wav_bytes: &[u8],
        ref_text: Option<&str>,
    ) -> Result<VoiceCloneReferenceInfo, VoiceCloneReferenceError> {
        if wav_bytes.len() > MAX_UPLOAD_WAV_BYTES {
            return Err(VoiceCloneReferenceError::ReferencePayloadTooLarge);
        }
        let normalized_text = validate_ref_text(ref_text)?;
        let (canonical_wav, duration_ms) = parse_and_normalize_wav(wav_bytes, UPLOAD_MIN_RMS)?;
        self.commit_pair(&canonical_wav, normalized_text.as_deref())?;
        Ok(VoiceCloneReferenceInfo {
            present: true,
            deletable: true,
            duration_ms: Some(duration_ms),
        })
    }

    pub fn save_recorded_pcm_24k(
        &self,
        pcm_bytes: &[u8],
    ) -> Result<VoiceCloneReferenceInfo, VoiceCloneReferenceError> {
        if pcm_bytes.is_empty() || !pcm_bytes.len().is_multiple_of(2) {
            return Err(VoiceCloneReferenceError::RecordingFailed);
        }
        let wav = encode_mono_s16le_wav(RECORD_SAMPLE_RATE_HZ, pcm_bytes);
        let (canonical_wav, duration_ms) = parse_and_normalize_wav(&wav, RECORD_MIN_RMS)?;
        self.commit_pair(&canonical_wav, None)?;
        Ok(VoiceCloneReferenceInfo {
            present: true,
            deletable: true,
            duration_ms: Some(duration_ms),
        })
    }

    fn commit_pair(
        &self,
        canonical_wav: &[u8],
        normalized_text: Option<&str>,
    ) -> Result<(), VoiceCloneReferenceError> {
        self.commit_pair_with_hooks(
            canonical_wav,
            normalized_text,
            |dir_fd, txt_tmp| match txt_tmp {
                Some(tmp) => renameat(dir_fd, tmp, dir_fd, REFERENCE_TXT_FILENAME)
                    .map_err(|_| VoiceCloneReferenceError::StorageFailed),
                None => unlink_if_exists_at(dir_fd, REFERENCE_TXT_FILENAME),
            },
            |dir_fd, wav_bak| {
                renameat(dir_fd, wav_bak, dir_fd, REFERENCE_WAV_FILENAME)
                    .map_err(|_| VoiceCloneReferenceError::StorageFailed)
            },
        )
    }

    fn commit_pair_with_hooks<FCommitTxt, FRollbackWav>(
        &self,
        canonical_wav: &[u8],
        normalized_text: Option<&str>,
        commit_txt: FCommitTxt,
        rollback_wav: FRollbackWav,
    ) -> Result<(), VoiceCloneReferenceError>
    where
        FCommitTxt: FnOnce(&File, Option<&str>) -> Result<(), VoiceCloneReferenceError>,
        FRollbackWav: FnOnce(&File, &str) -> Result<(), VoiceCloneReferenceError>,
    {
        self.commit_pair_with_sync_hooks(
            canonical_wav,
            normalized_text,
            commit_txt,
            rollback_wav,
            sync_dir_fd_retry_eintr,
        )
    }

    fn commit_pair_with_sync_hooks<FCommitTxt, FRollbackWav, FSync>(
        &self,
        canonical_wav: &[u8],
        normalized_text: Option<&str>,
        commit_txt: FCommitTxt,
        rollback_wav: FRollbackWav,
        mut sync_dir: FSync,
    ) -> Result<(), VoiceCloneReferenceError>
    where
        FCommitTxt: FnOnce(&File, Option<&str>) -> Result<(), VoiceCloneReferenceError>,
        FRollbackWav: FnOnce(&File, &str) -> Result<(), VoiceCloneReferenceError>,
        FSync: FnMut(&File) -> Result<(), VoiceCloneReferenceError>,
    {
        let dir_fd =
            open_verified_dir(&self.dir, true)?.ok_or(VoiceCloneReferenceError::StorageFailed)?;
        lock_dir_exclusive(&dir_fd)?;
        validate_managed_entries_at(&dir_fd)?;
        let wav_existed = ensure_regular_or_absent_at(&dir_fd, REFERENCE_WAV_FILENAME)?;

        // Stage and fsync BOTH temp files anchored to dir_fd BEFORE mutating live entries.
        let wav_tmp = stage_temp_file_0600_at(&dir_fd, canonical_wav)?;
        let txt_tmp = match normalized_text {
            Some(text) => match stage_temp_file_0600_at(&dir_fd, text.as_bytes()) {
                Ok(name) => Some(name),
                Err(err) => {
                    let _ = unlink_if_exists_at(&dir_fd, &wav_tmp);
                    return Err(err);
                }
            },
            None => None,
        };

        // Preserve existing WAV inode via zero-copy same-dir hard link, or persist an
        // incomplete-commit marker on first upload so a crash between WAV and TXT commit
        // cannot expose a half-committed reference on restart.
        let (wav_bak, commit_pending) = if wav_existed {
            let bak = format!(".bak-wav-{}.part", Uuid::new_v4());
            if linkat(
                &dir_fd,
                REFERENCE_WAV_FILENAME,
                &dir_fd,
                &bak,
                AtFlags::empty(),
            )
            .is_err()
            {
                let _ = unlink_if_exists_at(&dir_fd, &wav_tmp);
                if let Some(tmp) = &txt_tmp {
                    let _ = unlink_if_exists_at(&dir_fd, tmp);
                }
                return Err(VoiceCloneReferenceError::StorageFailed);
            }
            (Some(bak), None)
        } else {
            let marker = match stage_marker_file_0600_at(&dir_fd, ".commit-pending-") {
                Ok(name) => name,
                Err(err) => {
                    let _ = unlink_if_exists_at(&dir_fd, &wav_tmp);
                    if let Some(tmp) = &txt_tmp {
                        let _ = unlink_if_exists_at(&dir_fd, tmp);
                    }
                    return Err(err);
                }
            };
            (None, Some(marker))
        };

        // Barrier 1: persist marker durability before touching live entries.
        if sync_dir(&dir_fd).is_err() {
            let _ = unlink_if_exists_at(&dir_fd, &wav_tmp);
            if let Some(tmp) = &txt_tmp {
                let _ = unlink_if_exists_at(&dir_fd, tmp);
            }
            if let Some(bak) = &wav_bak {
                let _ = unlink_if_exists_at(&dir_fd, bak);
            }
            if let Some(marker) = &commit_pending {
                let _ = unlink_if_exists_at(&dir_fd, marker);
            }
            return Err(VoiceCloneReferenceError::StorageFailed);
        }

        // Commit WAV first; on failure nothing live was modified.
        if renameat(&dir_fd, &wav_tmp, &dir_fd, REFERENCE_WAV_FILENAME).is_err() {
            let _ = unlink_if_exists_at(&dir_fd, &wav_tmp);
            if let Some(tmp) = &txt_tmp {
                let _ = unlink_if_exists_at(&dir_fd, tmp);
            }
            if let Some(bak) = &wav_bak {
                let _ = unlink_if_exists_at(&dir_fd, bak);
            }
            if let Some(marker) = &commit_pending {
                let _ = unlink_if_exists_at(&dir_fd, marker);
            }
            return Err(VoiceCloneReferenceError::StorageFailed);
        }

        // Commit TXT second; on failure atomically restore the prior WAV inode via rename,
        // or unlink the newly created first WAV. If rollback itself fails, RETAIN the
        // recovery/pending marker on disk so startup inspect() quarantines the incomplete pair.
        if let Err(err) = commit_txt(&dir_fd, txt_tmp.as_deref()) {
            if let Some(tmp) = &txt_tmp {
                let _ = unlink_if_exists_at(&dir_fd, tmp);
            }
            match (&wav_bak, &commit_pending) {
                (Some(bak), _) => {
                    let _ = rollback_wav(&dir_fd, bak);
                    let _ = sync_dir(&dir_fd);
                }
                (None, Some(marker)) => {
                    // Keep `.commit-pending-*` on disk until the WAV removal is durably synced,
                    // then remove the marker and sync cleanup so power loss can never expose a
                    // surviving transcript-less WAV without its incomplete-commit marker.
                    if unlink_if_exists_at(&dir_fd, REFERENCE_WAV_FILENAME).is_ok()
                        && sync_dir(&dir_fd).is_ok()
                    {
                        let _ = unlink_if_exists_at(&dir_fd, marker);
                        let _ = sync_dir(&dir_fd);
                    }
                }
                (None, None) => {
                    let _ = unlink_if_exists_at(&dir_fd, REFERENCE_WAV_FILENAME);
                    let _ = sync_dir(&dir_fd);
                }
            }
            return Err(err);
        }

        // Barrier 2: sync the completed live WAV+TXT directory entries WHILE the recovery/pending
        // marker is still present so a power loss cannot observe marker removal ahead of the pair.
        sync_dir(&dir_fd)?;

        if let Some(bak) = &wav_bak {
            unlink_if_exists_at(&dir_fd, bak)?;
        }
        if let Some(marker) = &commit_pending {
            unlink_if_exists_at(&dir_fd, marker)?;
        }
        // Clear any stale recovery backups or markers from an earlier incomplete rollback now
        // that a complete new WAV+TXT pair has been durably synced — propagate cleanup errors so
        // a quarantined directory never reports replacement success.
        cleanup_auxiliary_files_at(&dir_fd)?;
        // Barrier 3: persist marker & auxiliary cleanup.
        sync_dir(&dir_fd)?;
        Ok(())
    }

    pub fn delete(&self) -> Result<(), VoiceCloneReferenceError> {
        self.delete_with_hooks(
            |dir_fd| unlink_if_exists_at(dir_fd, REFERENCE_WAV_FILENAME),
            sync_dir_fd_retry_eintr,
        )
    }

    fn delete_with_hooks<FUnlinkWav, FSync>(
        &self,
        unlink_wav: FUnlinkWav,
        mut sync_dir: FSync,
    ) -> Result<(), VoiceCloneReferenceError>
    where
        FUnlinkWav: FnOnce(&File) -> Result<(), VoiceCloneReferenceError>,
        FSync: FnMut(&File) -> Result<(), VoiceCloneReferenceError>,
    {
        let Some(dir_fd) = open_verified_dir(&self.dir, false)? else {
            return Ok(());
        };
        lock_dir_exclusive(&dir_fd)?;
        validate_managed_entries_at(&dir_fd)?;
        ensure_regular_or_absent_at(&dir_fd, REFERENCE_WAV_FILENAME)?;
        // Unlink `reference.wav` FIRST and persist its removal BEFORE removing `reference.txt`
        // or any recovery/pending markers. This allocates zero inodes (works on ENOSPC full
        // disks), leaves both live files intact if WAV unlink fails, and prevents a surviving
        // transcript-less WAV on crash since missing `reference.wav` is never accepted as ready.
        unlink_wav(&dir_fd)?;
        sync_dir(&dir_fd)?;
        unlink_if_exists_at(&dir_fd, REFERENCE_TXT_FILENAME)?;
        cleanup_auxiliary_files_at(&dir_fd)?;
        sync_dir(&dir_fd)?;
        Ok(())
    }
}

pub struct VoiceCloneReferenceManager {
    store: RuntimeStore,
    ref_store: VoiceCloneReferenceStore,
    operation_gate: AudioOperationGate,
    recorder: Arc<dyn ReferenceRecorder>,
}

impl VoiceCloneReferenceManager {
    pub fn new(
        store: RuntimeStore,
        ref_store: VoiceCloneReferenceStore,
        operation_gate: AudioOperationGate,
    ) -> Self {
        Self::with_recorder(
            store,
            ref_store,
            operation_gate,
            Arc::new(ParecReferenceRecorder),
        )
    }

    pub fn with_recorder(
        store: RuntimeStore,
        ref_store: VoiceCloneReferenceStore,
        operation_gate: AudioOperationGate,
        recorder: Arc<dyn ReferenceRecorder>,
    ) -> Self {
        Self {
            store,
            ref_store,
            operation_gate,
            recorder,
        }
    }

    fn selected_microphone_source(&self) -> Result<String, VoiceCloneReferenceError> {
        self.store
            .snapshot()
            .devices
            .and_then(|devices| devices.source.selected)
            .filter(|source| source.available && !source.name.trim().is_empty())
            .map(|source| source.name)
            .ok_or(VoiceCloneReferenceError::MicrophoneUnavailable)
    }

    fn reconcile_store_on_error(&self, failure: ControlFailure) {
        let actual = self.ref_store.inspect();
        self.store.set_local_reference_state(
            actual.present,
            actual.deletable,
            actual.duration_ms,
            Some(failure.code.to_owned()),
        );
    }

    fn reconcile_store_on_success(&self) -> Result<(), ControlFailure> {
        let actual = self.ref_store.inspect();
        if !actual.present {
            let failure = VoiceCloneReferenceError::StorageFailed.as_control_failure();
            self.store.set_local_reference_state(
                actual.present,
                actual.deletable,
                actual.duration_ms,
                Some(failure.code.to_owned()),
            );
            return Err(failure);
        }
        self.store.set_local_reference_state(
            actual.present,
            actual.deletable,
            actual.duration_ms,
            None,
        );
        Ok(())
    }
}

impl VoiceCloneReferenceController for VoiceCloneReferenceManager {
    fn record(&self) -> Result<(), ControlFailure> {
        let _lease = self
            .operation_gate
            .acquire_voice_clone_reference()
            .map_err(|_| VoiceCloneReferenceError::AudioOperationBusy.as_control_failure())?;
        let source_name = match self.selected_microphone_source() {
            Ok(name) => name,
            Err(error) => {
                let failure = error.as_control_failure();
                self.reconcile_store_on_error(failure);
                return Err(failure);
            }
        };

        struct RecordingGuard(RuntimeStore);
        impl Drop for RecordingGuard {
            fn drop(&mut self) {
                self.0.set_voice_clone_recording_active(false);
            }
        }
        self.store.set_voice_clone_recording_active(true);
        let _recording_guard = RecordingGuard(self.store.clone());

        let pcm = match self.recorder.record_24k_mono_6s(&source_name) {
            Ok(pcm) => pcm,
            Err(error) => {
                let failure = error.as_control_failure();
                self.reconcile_store_on_error(failure);
                return Err(failure);
            }
        };
        if let Err(error) = self.ref_store.save_recorded_pcm_24k(&pcm) {
            let failure = error.as_control_failure();
            self.reconcile_store_on_error(failure);
            return Err(failure);
        }
        self.reconcile_store_on_success()
    }

    fn upload(&self, wav_base64: &str, ref_text: Option<&str>) -> Result<(), ControlFailure> {
        let _lease = self
            .operation_gate
            .acquire_voice_clone_reference()
            .map_err(|_| VoiceCloneReferenceError::AudioOperationBusy.as_control_failure())?;
        let trimmed = wav_base64.trim();
        if trimmed.is_empty() {
            let failure = VoiceCloneReferenceError::InvalidReferenceAudio.as_control_failure();
            self.reconcile_store_on_error(failure);
            return Err(failure);
        }
        // Quick upper-bound check before allocating decoded buffer.
        let approx_decoded = (trimmed.len() / 4).saturating_mul(3);
        if approx_decoded > MAX_UPLOAD_WAV_BYTES + 3 {
            let failure = VoiceCloneReferenceError::ReferencePayloadTooLarge.as_control_failure();
            self.reconcile_store_on_error(failure);
            return Err(failure);
        }
        let wav_bytes = match BASE64_STANDARD.decode(trimmed) {
            Ok(bytes) => bytes,
            Err(_) => {
                let failure = VoiceCloneReferenceError::InvalidReferenceAudio.as_control_failure();
                self.reconcile_store_on_error(failure);
                return Err(failure);
            }
        };
        if let Err(error) = self.ref_store.save_uploaded_wav(&wav_bytes, ref_text) {
            let failure = error.as_control_failure();
            self.reconcile_store_on_error(failure);
            return Err(failure);
        }
        self.reconcile_store_on_success()
    }

    fn delete(&self) -> Result<(), ControlFailure> {
        let _lease = self
            .operation_gate
            .acquire_voice_clone_reference()
            .map_err(|_| VoiceCloneReferenceError::AudioOperationBusy.as_control_failure())?;
        if let Err(error) = self.ref_store.delete() {
            let failure = error.as_control_failure();
            self.reconcile_store_on_error(failure);
            return Err(failure);
        }
        let actual = self.ref_store.inspect();
        self.store.set_local_reference_state(
            actual.present,
            actual.deletable,
            actual.duration_ms,
            None,
        );
        Ok(())
    }
}

fn validate_ref_text(ref_text: Option<&str>) -> Result<Option<String>, VoiceCloneReferenceError> {
    let Some(raw) = ref_text else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.chars().count() > MAX_REF_TEXT_CHARS {
        return Err(VoiceCloneReferenceError::InvalidReferenceText);
    }
    Ok(Some(trimmed.to_owned()))
}

pub fn parse_and_normalize_wav(
    bytes: &[u8],
    min_rms: f64,
) -> Result<(Vec<u8>, u32), VoiceCloneReferenceError> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(VoiceCloneReferenceError::InvalidReferenceAudio);
    }
    let mut offset = 12usize;
    let mut fmt_channels: Option<u16> = None;
    let mut fmt_sample_rate: Option<u32> = None;
    let mut data_slice: Option<&[u8]> = None;

    while offset + 8 <= bytes.len() {
        let chunk_id = &bytes[offset..offset + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        let data_start = offset + 8;
        let data_end = data_start
            .checked_add(chunk_size)
            .ok_or(VoiceCloneReferenceError::InvalidReferenceAudio)?;
        if data_end > bytes.len() {
            return Err(VoiceCloneReferenceError::InvalidReferenceAudio);
        }
        if chunk_id == b"fmt " {
            if chunk_size < 16 {
                return Err(VoiceCloneReferenceError::InvalidReferenceAudio);
            }
            let audio_format = u16::from_le_bytes([bytes[data_start], bytes[data_start + 1]]);
            let channels = u16::from_le_bytes([bytes[data_start + 2], bytes[data_start + 3]]);
            let sample_rate = u32::from_le_bytes([
                bytes[data_start + 4],
                bytes[data_start + 5],
                bytes[data_start + 6],
                bytes[data_start + 7],
            ]);
            let bits_per_sample =
                u16::from_le_bytes([bytes[data_start + 14], bytes[data_start + 15]]);
            if audio_format != 1
                || !matches!(channels, 1 | 2)
                || !(MIN_SAMPLE_RATE_HZ..=MAX_SAMPLE_RATE_HZ).contains(&sample_rate)
                || bits_per_sample != 16
            {
                return Err(VoiceCloneReferenceError::InvalidReferenceAudio);
            }
            fmt_channels = Some(channels);
            fmt_sample_rate = Some(sample_rate);
        } else if chunk_id == b"data" {
            data_slice = Some(&bytes[data_start..data_end]);
        }
        // RIFF chunks are word-aligned (padded to even length).
        offset = data_end.saturating_add(chunk_size % 2);
        if fmt_channels.is_some() && data_slice.is_some() {
            break;
        }
    }

    let (channels, sample_rate, raw_pcm) = match (fmt_channels, fmt_sample_rate, data_slice) {
        (Some(c), Some(sr), Some(data)) if !data.is_empty() => (c, sr, data),
        _ => return Err(VoiceCloneReferenceError::InvalidReferenceAudio),
    };
    let frame_bytes = usize::from(channels) * 2;
    if !raw_pcm.len().is_multiple_of(frame_bytes) {
        return Err(VoiceCloneReferenceError::InvalidReferenceAudio);
    }
    let frame_count = raw_pcm.len() / frame_bytes;
    let duration_ms_u64 = (frame_count as u64).saturating_mul(1_000) / u64::from(sample_rate);
    if duration_ms_u64 < u64::from(MIN_DURATION_MS) || duration_ms_u64 > u64::from(MAX_DURATION_MS)
    {
        return Err(VoiceCloneReferenceError::InvalidReferenceAudio);
    }

    let mut mono_pcm = Vec::with_capacity(frame_count * 2);
    let mut sum = 0.0f64;
    if channels == 1 {
        mono_pcm.extend_from_slice(raw_pcm);
        for chunk in raw_pcm.chunks_exact(2) {
            sum += f64::from(i16::from_le_bytes([chunk[0], chunk[1]]));
        }
    } else {
        for chunk in raw_pcm.chunks_exact(4) {
            let left = i32::from(i16::from_le_bytes([chunk[0], chunk[1]]));
            let right = i32::from(i16::from_le_bytes([chunk[2], chunk[3]]));
            let mono = ((left + right) / 2) as i16;
            mono_pcm.extend_from_slice(&mono.to_le_bytes());
            sum += f64::from(mono);
        }
    }

    // Two-pass zero-mean RMS so a constant DC-offset microphone bias is rejected as silence.
    let mean = sum / (frame_count as f64);
    let mut sum_sq = 0.0f64;
    for chunk in mono_pcm.chunks_exact(2) {
        let centered = f64::from(i16::from_le_bytes([chunk[0], chunk[1]])) - mean;
        sum_sq += centered * centered;
    }
    let rms = (sum_sq / (frame_count as f64)).sqrt();
    if rms < min_rms {
        return Err(VoiceCloneReferenceError::ReferenceTooQuiet);
    }

    let canonical = encode_mono_s16le_wav(sample_rate, &mono_pcm);
    Ok((canonical, duration_ms_u64 as u32))
}

pub fn encode_mono_s16le_wav(sample_rate_hz: u32, mono_pcm: &[u8]) -> Vec<u8> {
    let data_len = mono_pcm.len() as u32;
    let riff_size = 36u32.saturating_add(data_len);
    let byte_rate = sample_rate_hz.saturating_mul(2);
    let mut out = Vec::with_capacity(44 + mono_pcm.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate_hz.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(mono_pcm);
    out
}

/// Walks every path component from `/` (or CWD) with `O_PATH | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC`
/// so neither an ancestor symlink nor a leaf symlink can redirect reads, writes, or deletes, while
/// still traversing hardened `0711` ancestors without requiring directory read permission.
/// Reopens the verified leaf directory with `O_RDONLY | O_DIRECTORY | O_CLOEXEC`, enforces owner
/// uid match, and (when `create_missing == true`) fails closed if `0700` cannot be set.
fn open_verified_dir(
    dir: &Path,
    create_missing: bool,
) -> Result<Option<File>, VoiceCloneReferenceError> {
    let path_flags = OFlags::PATH | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC;
    let euid = rustix::process::geteuid().as_raw();
    let mut components = dir.components();
    let mut current = match components.next() {
        Some(Component::RootDir) => File::from(
            openat(CWD, "/", path_flags, Mode::empty())
                .map_err(|_| VoiceCloneReferenceError::StorageFailed)?,
        ),
        Some(Component::CurDir) => File::from(
            openat(CWD, ".", path_flags, Mode::empty())
                .map_err(|_| VoiceCloneReferenceError::StorageFailed)?,
        ),
        Some(Component::Normal(first)) => {
            let base = File::from(
                openat(CWD, ".", path_flags, Mode::empty())
                    .map_err(|_| VoiceCloneReferenceError::StorageFailed)?,
            );
            match step_dir(&base, first, create_missing, euid)? {
                Some(next) => next,
                None => return Ok(None),
            }
        }
        _ => return Err(VoiceCloneReferenceError::StorageFailed),
    };

    let mut saw_normal = false;
    for comp in components {
        match comp {
            Component::CurDir => continue,
            Component::Normal(seg) => {
                saw_normal = true;
                match step_dir(&current, seg, create_missing, euid)? {
                    Some(next) => current = next,
                    None => return Ok(None),
                }
            }
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(VoiceCloneReferenceError::StorageFailed);
            }
        }
    }
    if !saw_normal && dir == Path::new("/") {
        return Err(VoiceCloneReferenceError::StorageFailed);
    }

    let leaf = File::from(
        openat(
            &current,
            ".",
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .map_err(|_| VoiceCloneReferenceError::StorageFailed)?,
    );
    let meta = leaf
        .metadata()
        .map_err(|_| VoiceCloneReferenceError::StorageFailed)?;
    if !meta.is_dir() || meta.uid() != euid {
        return Err(VoiceCloneReferenceError::StorageFailed);
    }
    if create_missing {
        leaf.set_permissions(fs::Permissions::from_mode(0o700))
            .map_err(|_| VoiceCloneReferenceError::StorageFailed)?;
    }
    Ok(Some(leaf))
}

fn lock_dir_exclusive(dir_fd: &File) -> Result<(), VoiceCloneReferenceError> {
    loop {
        match flock(dir_fd, FlockOperation::LockExclusive) {
            Ok(()) => return Ok(()),
            Err(Errno::INTR) => continue,
            Err(_) => return Err(VoiceCloneReferenceError::StorageFailed),
        }
    }
}

fn sync_dir_fd_retry_eintr(file: &File) -> Result<(), VoiceCloneReferenceError> {
    loop {
        match file.sync_all() {
            Ok(()) => return Ok(()),
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return Err(VoiceCloneReferenceError::StorageFailed),
        }
    }
}

fn sync_path_dir_parent(
    parent: &File,
    euid: u32,
    created: bool,
) -> Result<(), VoiceCloneReferenceError> {
    if !created {
        let meta = parent
            .metadata()
            .map_err(|_| VoiceCloneReferenceError::StorageFailed)?;
        // Never fsync non-user-owned system mounts (e.g. `/` on squashfs/erofs or `/home` on
        // autofs) or non-writable ancestors (e.g. `0111` execute-only dirs) when the child
        // directory already exists.
        if meta.uid() != euid || (meta.mode() & 0o200) == 0 {
            return Ok(());
        }
    }
    let ro_parent = File::from(
        openat(
            parent,
            ".",
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .map_err(|_| VoiceCloneReferenceError::StorageFailed)?,
    );
    sync_dir_fd_retry_eintr(&ro_parent)
}

fn step_dir(
    parent: &File,
    segment: &std::ffi::OsStr,
    create_missing: bool,
    euid: u32,
) -> Result<Option<File>, VoiceCloneReferenceError> {
    let path_flags = OFlags::PATH | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC;
    match openat(parent, segment, path_flags, Mode::empty()) {
        Ok(fd) => {
            if create_missing {
                // Re-establish parent-entry durability on writes for user-owned parents even when
                // the directory already exists (e.g. retrying after an earlier mkdir succeeded
                // while its parent sync failed).
                sync_path_dir_parent(parent, euid, false)?;
            }
            Ok(Some(File::from(fd)))
        }
        Err(Errno::NOENT) => {
            if !create_missing {
                return Ok(None);
            }
            match mkdirat(parent, segment, Mode::RUSR | Mode::WUSR | Mode::XUSR) {
                Ok(()) | Err(Errno::EXIST) => {}
                Err(_) => return Err(VoiceCloneReferenceError::StorageFailed),
            }
            // Sync the parent directory so the newly created directory entry is durable
            // before writing files inside it and reporting upload success.
            sync_path_dir_parent(parent, euid, true)?;
            let fd = openat(parent, segment, path_flags, Mode::empty())
                .map_err(|_| VoiceCloneReferenceError::StorageFailed)?;
            Ok(Some(File::from(fd)))
        }
        Err(_) => Err(VoiceCloneReferenceError::StorageFailed),
    }
}

fn open_regular_readonly_at(
    dir_fd: &File,
    name: &str,
) -> Result<Option<File>, VoiceCloneReferenceError> {
    // O_NONBLOCK prevents hanging daemon startup if a FIFO is placed at reference.wav.
    match openat(
        dir_fd,
        name,
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC | OFlags::NONBLOCK,
        Mode::empty(),
    ) {
        Ok(fd) => {
            let file = File::from(fd);
            let meta = file
                .metadata()
                .map_err(|_| VoiceCloneReferenceError::StorageFailed)?;
            let euid = rustix::process::geteuid().as_raw();
            if !meta.is_file() || meta.uid() != euid {
                return Err(VoiceCloneReferenceError::StorageFailed);
            }
            Ok(Some(file))
        }
        Err(Errno::NOENT) => Ok(None),
        Err(_) => Err(VoiceCloneReferenceError::StorageFailed),
    }
}

fn is_incomplete_commit_marker_bytes(name: &[u8]) -> bool {
    name.starts_with(b".bak-wav-") || name.starts_with(b".commit-pending-")
}

fn is_auxiliary_entry_bytes(name: &[u8]) -> bool {
    is_incomplete_commit_marker_bytes(name) || name.starts_with(b".tmp-")
}

fn is_managed_entry_bytes(name: &[u8]) -> bool {
    name == REFERENCE_WAV_FILENAME.as_bytes()
        || name == REFERENCE_TXT_FILENAME.as_bytes()
        || is_auxiliary_entry_bytes(name)
}

fn list_auxiliary_entries_at(dir_fd: &File) -> Result<Vec<CString>, VoiceCloneReferenceError> {
    let dup_fd = openat(
        dir_fd,
        ".",
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(|_| VoiceCloneReferenceError::StorageFailed)?;
    let mut dir = Dir::new(dup_fd).map_err(|_| VoiceCloneReferenceError::StorageFailed)?;
    let mut names = Vec::new();
    while let Some(entry) = dir.read() {
        let entry = entry.map_err(|_| VoiceCloneReferenceError::StorageFailed)?;
        if is_auxiliary_entry_bytes(entry.file_name().to_bytes()) {
            names.push(entry.file_name().to_owned());
        }
    }
    Ok(names)
}

fn validate_managed_entries_at(dir_fd: &File) -> Result<bool, VoiceCloneReferenceError> {
    let dup_fd = openat(
        dir_fd,
        ".",
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(|_| VoiceCloneReferenceError::StorageFailed)?;
    let mut dir = Dir::new(dup_fd).map_err(|_| VoiceCloneReferenceError::StorageFailed)?;
    let mut found_regular = false;
    while let Some(entry) = dir.read() {
        let entry = entry.map_err(|_| VoiceCloneReferenceError::StorageFailed)?;
        let raw_name = entry.file_name();
        if is_managed_entry_bytes(raw_name.to_bytes()) {
            // Shared owning check across inspect(), commit_pair(), and delete():
            // match filesystem bytes directly so non-UTF-8 suffixes cannot bypass validation,
            // and require every managed entry to be an owner-matched regular file.
            if ensure_regular_or_absent_at(dir_fd, raw_name)? {
                found_regular = true;
            }
        }
    }
    Ok(found_regular)
}

fn has_incomplete_commit_marker_at(dir_fd: &File) -> Result<bool, VoiceCloneReferenceError> {
    Ok(list_auxiliary_entries_at(dir_fd)?
        .iter()
        .any(|name| is_incomplete_commit_marker_bytes(name.as_bytes())))
}

fn cleanup_auxiliary_files_at(dir_fd: &File) -> Result<(), VoiceCloneReferenceError> {
    for name in list_auxiliary_entries_at(dir_fd)? {
        ensure_regular_or_absent_at(dir_fd, name.as_c_str())?;
        unlink_if_exists_at(dir_fd, name.as_c_str())?;
    }
    Ok(())
}

fn ensure_regular_or_absent_at<P: rustix::path::Arg>(
    dir_fd: &File,
    name: P,
) -> Result<bool, VoiceCloneReferenceError> {
    match statat(dir_fd, name, AtFlags::SYMLINK_NOFOLLOW) {
        Ok(st) => {
            let euid = rustix::process::geteuid().as_raw();
            if FileType::from_raw_mode(st.st_mode) == FileType::RegularFile && st.st_uid == euid {
                Ok(true)
            } else {
                Err(VoiceCloneReferenceError::StorageFailed)
            }
        }
        Err(Errno::NOENT) => Ok(false),
        Err(_) => Err(VoiceCloneReferenceError::StorageFailed),
    }
}

fn stage_temp_file_0600_at(
    dir_fd: &File,
    bytes: &[u8],
) -> Result<String, VoiceCloneReferenceError> {
    stage_named_file_0600_at(dir_fd, ".tmp-", bytes)
}

fn stage_marker_file_0600_at(
    dir_fd: &File,
    prefix: &str,
) -> Result<String, VoiceCloneReferenceError> {
    stage_named_file_0600_at(dir_fd, prefix, b"")
}

fn stage_named_file_0600_at(
    dir_fd: &File,
    prefix: &str,
    bytes: &[u8],
) -> Result<String, VoiceCloneReferenceError> {
    let tmp_name = format!("{prefix}{}.part", Uuid::new_v4());
    let fd = openat(
        dir_fd,
        &tmp_name,
        OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::RUSR | Mode::WUSR,
    )
    .map_err(|_| VoiceCloneReferenceError::StorageFailed)?;
    let mut file = File::from(fd);
    if file
        .set_permissions(fs::Permissions::from_mode(0o600))
        .is_err()
        || file.write_all(bytes).is_err()
        || file.sync_all().is_err()
    {
        drop(file);
        let _ = unlink_if_exists_at(dir_fd, &tmp_name);
        return Err(VoiceCloneReferenceError::StorageFailed);
    }
    Ok(tmp_name)
}

fn unlink_if_exists_at<P: rustix::path::Arg>(
    dir_fd: &File,
    name: P,
) -> Result<(), VoiceCloneReferenceError> {
    match unlinkat(dir_fd, name, AtFlags::empty()) {
        Ok(()) | Err(Errno::NOENT) => Ok(()),
        Err(_) => Err(VoiceCloneReferenceError::StorageFailed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;
    use tempfile::tempdir;

    fn sine_pcm(sample_rate_hz: u32, duration_secs: usize, amplitude: i16) -> Vec<u8> {
        let total = sample_rate_hz as usize * duration_secs;
        let mut pcm = Vec::with_capacity(total * 2);
        for idx in 0..total {
            let t = idx as f64 / f64::from(sample_rate_hz);
            let sample = (f64::from(amplitude) * (2.0 * std::f64::consts::PI * 220.0 * t).sin())
                .round() as i16;
            pcm.extend_from_slice(&sample.to_le_bytes());
        }
        pcm
    }

    #[test]
    fn valid_wav_upload_writes_0600_atomic_files_and_inspects_duration() {
        let tmp = tempdir().unwrap();
        let store = VoiceCloneReferenceStore::new(tmp.path().join("voice-clone"));
        let wav = encode_mono_s16le_wav(24_000, &sine_pcm(24_000, 4, 2000));

        let info = store
            .save_uploaded_wav(&wav, Some("  hello world  "))
            .unwrap();
        assert!(info.present);
        assert_eq!(info.duration_ms, Some(4_000));
        assert_eq!(store.inspect(), info);
        assert_eq!(fs::read_to_string(store.txt_path()).unwrap(), "hello world");

        let wav_mode = fs::metadata(store.wav_path()).unwrap().permissions().mode() & 0o777;
        assert_eq!(wav_mode, 0o600);
        let dir_mode = fs::metadata(store.dir()).unwrap().permissions().mode() & 0o777;
        assert_eq!(dir_mode, 0o700);
    }

    #[test]
    fn recorded_pcm_clears_stale_reference_txt_and_rejects_silence() {
        let tmp = tempdir().unwrap();
        let store = VoiceCloneReferenceStore::new(tmp.path().join("voice-clone"));
        let wav = encode_mono_s16le_wav(24_000, &sine_pcm(24_000, 3, 2000));
        store
            .save_uploaded_wav(&wav, Some("old transcript"))
            .unwrap();
        assert!(store.txt_path().exists());

        let silent = vec![0u8; RECORD_PCM_BYTES];
        assert_eq!(
            store.save_recorded_pcm_24k(&silent),
            Err(VoiceCloneReferenceError::ReferenceTooQuiet)
        );
        // Failed record must not wipe existing reference.
        assert!(store.txt_path().exists());

        let loud = sine_pcm(24_000, RECORD_DURATION_SECS, 1500);
        let info = store.save_recorded_pcm_24k(&loud).unwrap();
        assert_eq!(info.duration_ms, Some(6_000));
        assert!(!store.txt_path().exists());
    }

    #[test]
    fn wav_validation_rejects_short_corrupt_and_oversized_inputs() {
        assert_eq!(
            parse_and_normalize_wav(b"not a wav", UPLOAD_MIN_RMS),
            Err(VoiceCloneReferenceError::InvalidReferenceAudio)
        );
        let too_short = encode_mono_s16le_wav(24_000, &sine_pcm(24_000, 1, 2000));
        assert_eq!(
            parse_and_normalize_wav(&too_short, UPLOAD_MIN_RMS),
            Err(VoiceCloneReferenceError::InvalidReferenceAudio)
        );
        let quiet = encode_mono_s16le_wav(24_000, &sine_pcm(24_000, 3, 10));
        assert_eq!(
            parse_and_normalize_wav(&quiet, UPLOAD_MIN_RMS),
            Err(VoiceCloneReferenceError::ReferenceTooQuiet)
        );
        let long_text = "a".repeat(MAX_REF_TEXT_CHARS + 1);
        assert_eq!(
            validate_ref_text(Some(&long_text)),
            Err(VoiceCloneReferenceError::InvalidReferenceText)
        );
    }

    #[test]
    fn bad_reference_txt_directory_preserves_existing_wav_and_reconciles_runtime_state() {
        let tmp = tempdir().unwrap();
        let ref_store = VoiceCloneReferenceStore::new(tmp.path().join("voice-clone"));
        let wav_orig = encode_mono_s16le_wav(24_000, &sine_pcm(24_000, 3, 2000));
        ref_store.save_uploaded_wav(&wav_orig, None).unwrap();
        let orig_bytes = fs::read(ref_store.wav_path()).unwrap();

        // Corrupt reference.txt into a directory to force a storage failure.
        fs::create_dir(ref_store.txt_path()).unwrap();

        // inspect() MUST agree with delete() and NOT advertise usable or deletable while
        // the invalid companion directory prevents safe cleanup!
        assert_eq!(
            ref_store.inspect(),
            VoiceCloneReferenceInfo {
                present: false,
                deletable: false,
                duration_ms: None,
            }
        );

        let wav_new = encode_mono_s16le_wav(24_000, &sine_pcm(24_000, 5, 2200));
        assert_eq!(
            ref_store.save_uploaded_wav(&wav_new, Some("new")),
            Err(VoiceCloneReferenceError::StorageFailed)
        );
        // Existing WAV must remain untouched on disk.
        assert_eq!(fs::read(ref_store.wav_path()).unwrap(), orig_bytes);

        // Delete must also fail BEFORE deleting reference.wav.
        assert_eq!(
            ref_store.delete(),
            Err(VoiceCloneReferenceError::StorageFailed)
        );
        assert_eq!(fs::read(ref_store.wav_path()).unwrap(), orig_bytes);

        // If reference.wav disappears externally while reference.txt is a directory,
        // manager.delete() reconciles RuntimeStore to reference_present=false & disables local clone!
        let rt_store = RuntimeStore::default();
        rt_store.set_local_voice_clone_state(true, true, Some(3000), None);
        rt_store
            .set_direction(crate::DirectionPatch {
                direction_id: translator_core::AudioDirection::Microphone,
                target_language: None,
                echo_target_language: None,
                enabled: None,
                voice_clone_enabled: Some(true),
                voice_clone_tts_model: Some("local-qwen3-tts-1.7b".to_owned()),
            })
            .unwrap();
        fs::remove_file(ref_store.wav_path()).unwrap();
        let mgr =
            VoiceCloneReferenceManager::new(rt_store.clone(), ref_store, AudioOperationGate::new());
        assert!(mgr.delete().is_err());
        let snap = rt_store.snapshot();
        assert!(!snap.voice_clone.local_reference_present);
        assert!(!snap.directions[0].voice_clone_enabled);
        assert_eq!(
            snap.voice_clone.last_error_code.as_deref(),
            Some("voice_clone_storage_failed")
        );
    }

    #[test]
    fn symlinked_reference_directory_is_rejected_for_inspect_write_and_delete() {
        let tmp = tempdir().unwrap();
        let external = tmp.path().join("external");
        fs::create_dir(&external).unwrap();
        let wav = encode_mono_s16le_wav(24_000, &sine_pcm(24_000, 3, 2000));
        let ext_wav = external.join(REFERENCE_WAV_FILENAME);
        fs::write(&ext_wav, &wav).unwrap();

        let link_dir = tmp.path().join("voice-clone-link");
        std::os::unix::fs::symlink(&external, &link_dir).unwrap();
        let store = VoiceCloneReferenceStore::new(link_dir);

        assert_eq!(
            store.inspect(),
            VoiceCloneReferenceInfo {
                present: false,
                deletable: false,
                duration_ms: None
            }
        );
        assert_eq!(
            store.save_uploaded_wav(&wav, Some("hi")),
            Err(VoiceCloneReferenceError::StorageFailed)
        );
        assert_eq!(store.delete(), Err(VoiceCloneReferenceError::StorageFailed));
        // External file must remain completely untouched.
        assert!(ext_wav.exists());
    }

    #[test]
    fn commit_pair_rolls_back_wav_to_prior_inode_when_txt_commit_fails() {
        let tmp = tempdir().unwrap();
        let store = VoiceCloneReferenceStore::new(tmp.path().join("voice-clone"));
        let wav_v1 = encode_mono_s16le_wav(24_000, &sine_pcm(24_000, 3, 2000));
        store.save_uploaded_wav(&wav_v1, Some("v1 text")).unwrap();
        let orig_wav = fs::read(store.wav_path()).unwrap();

        let wav_v2 = encode_mono_s16le_wav(24_000, &sine_pcm(24_000, 5, 2200));
        let (canon_v2, _) = parse_and_normalize_wav(&wav_v2, UPLOAD_MIN_RMS).unwrap();
        let err = store.commit_pair_with_hooks(
            &canon_v2,
            Some("v2 text"),
            |_, _| Err(VoiceCloneReferenceError::StorageFailed),
            |dir_fd, wav_bak| {
                renameat(dir_fd, wav_bak, dir_fd, REFERENCE_WAV_FILENAME)
                    .map_err(|_| VoiceCloneReferenceError::StorageFailed)
            },
        );
        assert_eq!(err, Err(VoiceCloneReferenceError::StorageFailed));
        // Both WAV and TXT must still be exact v1 pair, with no leftover temp/bak files.
        assert_eq!(fs::read(store.wav_path()).unwrap(), orig_wav);
        assert_eq!(fs::read_to_string(store.txt_path()).unwrap(), "v1 text");
        let entries: Vec<_> = fs::read_dir(store.dir())
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(entries.len(), 2);

        // If rollback rename itself fails, the backup file MUST be retained on disk (never unlinked).
        let err_double = store.commit_pair_with_hooks(
            &canon_v2,
            Some("v2 text"),
            |_, _| Err(VoiceCloneReferenceError::StorageFailed),
            |_, _| Err(VoiceCloneReferenceError::StorageFailed),
        );
        assert_eq!(err_double, Err(VoiceCloneReferenceError::StorageFailed));
        let bak_files: Vec<_> = fs::read_dir(store.dir())
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with(".bak-wav-"))
            })
            .collect();
        assert_eq!(bak_files.len(), 1);
        assert_eq!(fs::read(&bak_files[0]).unwrap(), orig_wav);
        // Incomplete rollback must quarantine the mismatched pair on inspect() until replaced or deleted,
        // while keeping `deletable = true` so the UI still exposes Delete!
        assert_eq!(
            store.inspect(),
            VoiceCloneReferenceInfo {
                present: false,
                deletable: true,
                duration_ms: None
            }
        );
        // Delete must remove the live pair AND the retained `.bak-wav-*` recovery copy.
        store.delete().unwrap();
        assert_eq!(
            store.inspect(),
            VoiceCloneReferenceInfo {
                present: false,
                deletable: false,
                duration_ms: None
            }
        );
        let remaining: Vec<_> = fs::read_dir(store.dir()).unwrap().collect();
        assert!(remaining.is_empty());
    }

    #[test]
    fn fifo_at_reference_wav_is_rejected_without_blocking_inspect() {
        let tmp = tempdir().unwrap();
        let dir = tmp.path().join("voice-clone");
        fs::create_dir(&dir).unwrap();
        let dir_fd = open_verified_dir(&dir, true).unwrap().unwrap();
        rustix::fs::mknodat(
            &dir_fd,
            REFERENCE_WAV_FILENAME,
            rustix::fs::FileType::Fifo,
            Mode::RUSR | Mode::WUSR,
            0,
        )
        .unwrap();
        let store = VoiceCloneReferenceStore::new(dir);
        let started = Instant::now();
        assert_eq!(
            store.inspect(),
            VoiceCloneReferenceInfo {
                present: false,
                deletable: false,
                duration_ms: None
            }
        );
        assert!(started.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn ancestor_symlink_is_rejected_for_inspect_write_and_delete() {
        let tmp = tempdir().unwrap();
        let external_parent = tmp.path().join("external-parent");
        let external_vc = external_parent.join("voice-clone");
        fs::create_dir_all(&external_vc).unwrap();
        let wav = encode_mono_s16le_wav(24_000, &sine_pcm(24_000, 3, 2000));
        let ext_wav = external_vc.join(REFERENCE_WAV_FILENAME);
        fs::write(&ext_wav, &wav).unwrap();

        let symlinked_parent = tmp.path().join("parent-link");
        std::os::unix::fs::symlink(&external_parent, &symlinked_parent).unwrap();
        let store = VoiceCloneReferenceStore::new(symlinked_parent.join("voice-clone"));

        assert_eq!(
            store.inspect(),
            VoiceCloneReferenceInfo {
                present: false,
                deletable: false,
                duration_ms: None
            }
        );
        assert_eq!(
            store.save_uploaded_wav(&wav, Some("hi")),
            Err(VoiceCloneReferenceError::StorageFailed)
        );
        assert_eq!(store.delete(), Err(VoiceCloneReferenceError::StorageFailed));
        assert!(ext_wav.exists());
    }

    #[test]
    fn first_upload_incomplete_commit_marker_quarantines_startup_inspect() {
        let tmp = tempdir().unwrap();
        let store = VoiceCloneReferenceStore::new(tmp.path().join("voice-clone"));
        let wav = encode_mono_s16le_wav(24_000, &sine_pcm(24_000, 3, 2000));
        let (canon, _) = parse_and_normalize_wav(&wav, UPLOAD_MIN_RMS).unwrap();

        // Simulate daemon crash right after publishing first reference.wav before TXT commit:
        // inspect() inside the commit_txt hook observes the exact crash-window disk state.
        let mut mid_commit_info = None;
        let mut saw_pending_marker = false;
        let err = store.commit_pair_with_hooks(
            &canon,
            Some("first transcript"),
            |_dir_fd, _txt_tmp| {
                mid_commit_info = Some(store.inspect());
                saw_pending_marker = fs::read_dir(store.dir()).unwrap().any(|entry| {
                    entry
                        .unwrap()
                        .file_name()
                        .to_str()
                        .is_some_and(|n| n.starts_with(".commit-pending-"))
                });
                Err(VoiceCloneReferenceError::StorageFailed)
            },
            |_, _| Ok(()),
        );
        assert_eq!(err, Err(VoiceCloneReferenceError::StorageFailed));
        assert!(saw_pending_marker);
        // On crash between WAV rename and TXT commit, startup inspect() MUST refuse the
        // incomplete first upload while keeping deletable=true so the user can clean it up.
        assert_eq!(
            mid_commit_info,
            Some(VoiceCloneReferenceInfo {
                present: false,
                deletable: true,
                duration_ms: None,
            })
        );
        // Synchronous rollback after commit_txt failure cleaned both WAV and pending marker.
        assert_eq!(
            store.inspect(),
            VoiceCloneReferenceInfo {
                present: false,
                deletable: false,
                duration_ms: None,
            }
        );

        // If the process actually crashed and left reference.wav + .commit-pending-* on disk,
        // delete() removes both and restores an empty clean directory.
        fs::write(store.wav_path(), &canon).unwrap();
        fs::write(store.dir().join(".commit-pending-crash.part"), b"").unwrap();
        assert_eq!(
            store.inspect(),
            VoiceCloneReferenceInfo {
                present: false,
                deletable: true,
                duration_ms: None,
            }
        );
        store.delete().unwrap();
        assert!(fs::read_dir(store.dir()).unwrap().next().is_none());
    }

    #[test]
    fn delete_propagates_directory_sync_failure_and_quarantines_interrupted_delete() {
        let tmp = tempdir().unwrap();
        let store = VoiceCloneReferenceStore::new(tmp.path().join("voice-clone"));
        let wav = encode_mono_s16le_wav(24_000, &sine_pcm(24_000, 3, 2000));
        store.save_uploaded_wav(&wav, Some("hello")).unwrap();

        // Failure while unlinking WAV leaves BOTH live files intact and usable (no marker leaked).
        let mut sync_count = 0usize;
        let err = store.delete_with_hooks(
            |_dir_fd| Err(VoiceCloneReferenceError::StorageFailed),
            |_dir_fd| {
                sync_count += 1;
                Ok(())
            },
        );
        assert_eq!(err, Err(VoiceCloneReferenceError::StorageFailed));
        assert_eq!(sync_count, 0);
        assert!(store.wav_path().exists());
        assert!(store.txt_path().exists());
        assert_eq!(
            store.inspect(),
            VoiceCloneReferenceInfo {
                present: true,
                deletable: true,
                duration_ms: Some(3000),
            }
        );

        // Failure on the FINAL barrier (sync call #2) after WAV & TXT are unlinked propagates
        // StorageFailed and confirms both barriers were exercised.
        let mut final_sync_calls = 0usize;
        let err_sync = store.delete_with_hooks(
            |dir_fd| unlink_if_exists_at(dir_fd, REFERENCE_WAV_FILENAME),
            |dir_fd| {
                final_sync_calls += 1;
                if final_sync_calls == 2 {
                    Err(VoiceCloneReferenceError::StorageFailed)
                } else {
                    sync_dir_fd_retry_eintr(dir_fd)
                }
            },
        );
        assert_eq!(err_sync, Err(VoiceCloneReferenceError::StorageFailed));
        assert_eq!(final_sync_calls, 2);
        assert!(!store.wav_path().exists());
        assert!(!store.txt_path().exists());
        store.delete().unwrap();
        assert!(fs::read_dir(store.dir()).unwrap().next().is_none());
    }

    #[test]
    fn commit_pair_syncs_live_entries_before_removing_recovery_marker() {
        let tmp = tempdir().unwrap();
        let store = VoiceCloneReferenceStore::new(tmp.path().join("voice-clone"));
        let wav = encode_mono_s16le_wav(24_000, &sine_pcm(24_000, 3, 2000));
        let (canon, _) = parse_and_normalize_wav(&wav, UPLOAD_MIN_RMS).unwrap();

        // Record (wav_exists, txt_exists, marker_exists) at each directory sync barrier.
        let mut barriers: Vec<(bool, bool, bool)> = Vec::new();
        store
            .commit_pair_with_sync_hooks(
                &canon,
                Some("barrier test"),
                |dir_fd, txt_tmp| {
                    renameat(dir_fd, txt_tmp.unwrap(), dir_fd, REFERENCE_TXT_FILENAME)
                        .map_err(|_| VoiceCloneReferenceError::StorageFailed)
                },
                |_, _| Ok(()),
                |dir_fd| {
                    let has_marker = has_incomplete_commit_marker_at(dir_fd)?;
                    barriers.push((
                        store.wav_path().exists(),
                        store.txt_path().exists(),
                        has_marker,
                    ));
                    dir_fd
                        .sync_all()
                        .map_err(|_| VoiceCloneReferenceError::StorageFailed)
                },
            )
            .unwrap();
        assert_eq!(
            barriers,
            vec![
                // Barrier 1: marker durable BEFORE touching live entries.
                (false, false, true),
                // Barrier 2: BOTH live WAV & TXT durable WHILE marker is still present.
                (true, true, true),
                // Barrier 3: marker removed and synced after live entries were durable.
                (true, true, false),
            ]
        );
    }

    #[test]
    fn first_upload_rollback_syncs_wav_removal_before_clearing_pending_marker() {
        let tmp = tempdir().unwrap();
        // Exercise nested missing ancestor + leaf creation (verifies parent sync path too).
        let store = VoiceCloneReferenceStore::new(tmp.path().join("nested/state/voice-clone"));
        let wav = encode_mono_s16le_wav(24_000, &sine_pcm(24_000, 3, 2000));
        let (canon, _) = parse_and_normalize_wav(&wav, UPLOAD_MIN_RMS).unwrap();

        // Case A: rollback sync succeeds -> barrier 2 must observe WAV already removed WHILE
        // `.commit-pending-*` is still on disk, and barrier 3 observes marker cleared.
        let mut barriers: Vec<(bool, bool)> = Vec::new();
        let err = store.commit_pair_with_sync_hooks(
            &canon,
            Some("first transcript"),
            |_, _| Err(VoiceCloneReferenceError::StorageFailed),
            |_, _| Ok(()),
            |dir_fd| {
                barriers.push((
                    store.wav_path().exists(),
                    has_incomplete_commit_marker_at(dir_fd)?,
                ));
                dir_fd
                    .sync_all()
                    .map_err(|_| VoiceCloneReferenceError::StorageFailed)
            },
        );
        assert_eq!(err, Err(VoiceCloneReferenceError::StorageFailed));
        assert_eq!(
            barriers,
            vec![
                // Barrier 1: pre-commit marker durable before WAV rename.
                (false, true),
                // Barrier 2: WAV unlinked & synced WHILE marker is STILL present.
                (false, true),
                // Barrier 3: marker cleared & synced after WAV removal was durable.
                (false, false),
            ]
        );

        // Case B: if rollback sync fails, `.commit-pending-*` MUST remain on disk so
        // startup inspect() keeps the directory quarantined (`present=false, deletable=true`).
        let mut sync_calls = 0usize;
        let err2 = store.commit_pair_with_sync_hooks(
            &canon,
            Some("first transcript"),
            |_, _| Err(VoiceCloneReferenceError::StorageFailed),
            |_, _| Ok(()),
            |dir_fd| {
                sync_calls += 1;
                if sync_calls == 2 {
                    return Err(VoiceCloneReferenceError::StorageFailed);
                }
                dir_fd
                    .sync_all()
                    .map_err(|_| VoiceCloneReferenceError::StorageFailed)
            },
        );
        assert_eq!(err2, Err(VoiceCloneReferenceError::StorageFailed));
        assert_eq!(
            store.inspect(),
            VoiceCloneReferenceInfo {
                present: false,
                deletable: true,
                duration_ms: None,
            }
        );
        // Retry delete when reference.wav is already absent (only `.commit-pending-*` remains):
        // MUST still sync the directory BEFORE clearing the quarantine marker, then sync again!
        let mut retry_barriers: Vec<bool> = Vec::new();
        store
            .delete_with_hooks(
                |dir_fd| unlink_if_exists_at(dir_fd, REFERENCE_WAV_FILENAME),
                |dir_fd| {
                    retry_barriers.push(has_incomplete_commit_marker_at(dir_fd)?);
                    dir_fd
                        .sync_all()
                        .map_err(|_| VoiceCloneReferenceError::StorageFailed)
                },
            )
            .unwrap();
        assert_eq!(retry_barriers, vec![true, false]);
        assert!(fs::read_dir(store.dir()).unwrap().next().is_none());
    }

    #[test]
    fn invalid_auxiliary_directory_rejects_inspect_replace_and_delete_preserving_live_pair() {
        let tmp = tempdir().unwrap();
        let store = VoiceCloneReferenceStore::new(tmp.path().join("voice-clone"));
        let wav_orig = encode_mono_s16le_wav(24_000, &sine_pcm(24_000, 3, 2000));
        store
            .save_uploaded_wav(&wav_orig, Some("original transcript"))
            .unwrap();
        let orig_wav_bytes = fs::read(store.wav_path()).unwrap();

        // Plant an invalid managed auxiliary directory `.tmp-stale`.
        fs::create_dir(store.dir().join(".tmp-stale")).unwrap();

        // inspect() MUST report neither present nor deletable.
        assert_eq!(
            store.inspect(),
            VoiceCloneReferenceInfo {
                present: false,
                deletable: false,
                duration_ms: None,
            }
        );

        // Replacement MUST fail BEFORE touching the existing live pair.
        let wav_new = encode_mono_s16le_wav(24_000, &sine_pcm(24_000, 5, 2200));
        assert_eq!(
            store.save_uploaded_wav(&wav_new, Some("replacement")),
            Err(VoiceCloneReferenceError::StorageFailed)
        );
        assert_eq!(fs::read(store.wav_path()).unwrap(), orig_wav_bytes);
        assert_eq!(
            fs::read_to_string(store.txt_path()).unwrap(),
            "original transcript"
        );

        // Delete MUST fail BEFORE removing either live file.
        assert_eq!(store.delete(), Err(VoiceCloneReferenceError::StorageFailed));
        assert_eq!(fs::read(store.wav_path()).unwrap(), orig_wav_bytes);
        assert_eq!(
            fs::read_to_string(store.txt_path()).unwrap(),
            "original transcript"
        );
    }

    #[test]
    fn non_utf8_managed_entries_are_validated_quarantined_and_cleaned_by_bytes() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;

        let tmp = tempdir().unwrap();
        let store = VoiceCloneReferenceStore::new(tmp.path().join("voice-clone"));
        let wav_orig = encode_mono_s16le_wav(24_000, &sine_pcm(24_000, 3, 2000));
        store.save_uploaded_wav(&wav_orig, Some("orig")).unwrap();
        let orig_wav_bytes = fs::read(store.wav_path()).unwrap();

        // 1. Non-UTF-8 auxiliary directory `.tmp-bad-\xff` must block inspect, replace, and delete!
        let non_utf8_dir = store.dir().join(OsStr::from_bytes(b".tmp-bad-\xff"));
        fs::create_dir(&non_utf8_dir).unwrap();
        assert_eq!(
            store.inspect(),
            VoiceCloneReferenceInfo {
                present: false,
                deletable: false,
                duration_ms: None,
            }
        );
        let wav_new = encode_mono_s16le_wav(24_000, &sine_pcm(24_000, 4, 2100));
        assert_eq!(
            store.save_uploaded_wav(&wav_new, Some("new")),
            Err(VoiceCloneReferenceError::StorageFailed)
        );
        assert_eq!(store.delete(), Err(VoiceCloneReferenceError::StorageFailed));
        assert_eq!(fs::read(store.wav_path()).unwrap(), orig_wav_bytes);
        fs::remove_dir(&non_utf8_dir).unwrap();

        // 2. Non-UTF-8 recovery marker `.commit-pending-\xff` must quarantine inspect() and be
        // removed cleanly by delete()!
        let non_utf8_marker = store.dir().join(OsStr::from_bytes(b".commit-pending-\xff"));
        fs::write(&non_utf8_marker, b"").unwrap();
        assert_eq!(
            store.inspect(),
            VoiceCloneReferenceInfo {
                present: false,
                deletable: true,
                duration_ms: None,
            }
        );
        store.delete().unwrap();
        assert!(fs::read_dir(store.dir()).unwrap().next().is_none());
    }

    #[test]
    fn delete_barrier1_sync_failure_preserves_txt_for_retry_and_rejects_dc_offset_silence() {
        let tmp = tempdir().unwrap();
        let store = VoiceCloneReferenceStore::new(tmp.path().join("voice-clone"));
        let wav = encode_mono_s16le_wav(24_000, &sine_pcm(24_000, 3, 2000));
        store.save_uploaded_wav(&wav, Some("intact")).unwrap();

        // Sync failure right after unlinking WAV preserves TXT & keeps deletable=true (present=false).
        let err = store.delete_with_hooks(
            |dir_fd| unlink_if_exists_at(dir_fd, REFERENCE_WAV_FILENAME),
            |_dir_fd| Err(VoiceCloneReferenceError::StorageFailed),
        );
        assert_eq!(err, Err(VoiceCloneReferenceError::StorageFailed));
        assert_eq!(
            store.inspect(),
            VoiceCloneReferenceInfo {
                present: false,
                deletable: true,
                duration_ms: None,
            }
        );
        assert_eq!(fs::read_to_string(store.txt_path()).unwrap(), "intact");
        store.delete().unwrap();
        assert!(fs::read_dir(store.dir()).unwrap().next().is_none());

        // Constant DC-offset samples (500 everywhere) must score 0.0 zero-mean RMS and be rejected!
        let dc_pcm: Vec<u8> = (0..(24_000 * 3))
            .flat_map(|_| 500_i16.to_le_bytes())
            .collect();
        let dc_wav = encode_mono_s16le_wav(24_000, &dc_pcm);
        assert_eq!(
            parse_and_normalize_wav(&dc_wav, UPLOAD_MIN_RMS),
            Err(VoiceCloneReferenceError::ReferenceTooQuiet)
        );
        assert_eq!(
            parse_and_normalize_wav(&dc_wav, RECORD_MIN_RMS),
            Err(VoiceCloneReferenceError::ReferenceTooQuiet)
        );

        // Startup inspect_status distinguishes clean absent directory from verification failure.
        let missing_store = VoiceCloneReferenceStore::new(tmp.path().join("not-created-yet"));
        assert_eq!(missing_store.inspect_status().1, None);
        let bad_dir = tmp.path().join("bad-vc");
        fs::create_dir(&bad_dir).unwrap();
        fs::create_dir(bad_dir.join(REFERENCE_TXT_FILENAME)).unwrap();
        let bad_store = VoiceCloneReferenceStore::new(bad_dir);
        assert_eq!(
            bad_store.inspect_status().1,
            Some("voice_clone_storage_failed")
        );
    }

    #[test]
    fn open_verified_dir_traverses_execute_only_ancestor_without_read_permission() {
        let tmp = tempdir().unwrap();
        let parent = tmp.path().join("restricted-home");
        let leaf = parent.join("voice-clone");
        fs::create_dir_all(&leaf).unwrap();
        let store = VoiceCloneReferenceStore::new(leaf);
        let wav = encode_mono_s16le_wav(24_000, &sine_pcm(24_000, 3, 2000));
        store.save_uploaded_wav(&wav, Some("ok")).unwrap();

        // Remove read & write permissions from ancestor (0o111, execute-only):
        // O_PATH traversal + non-writable parent skip must succeed for inspect(), save(), and delete()!
        fs::set_permissions(&parent, fs::Permissions::from_mode(0o111)).unwrap();
        let inspected = store.inspect();
        let saved = store.save_uploaded_wav(&wav, Some("updated"));
        let deleted = store.delete();
        // Restore permissions before tempdir drops.
        fs::set_permissions(&parent, fs::Permissions::from_mode(0o700)).unwrap();

        assert_eq!(
            inspected,
            VoiceCloneReferenceInfo {
                present: true,
                deletable: true,
                duration_ms: Some(3000),
            }
        );
        assert!(saved.is_ok());
        assert!(deleted.is_ok());
    }

    #[test]
    fn shared_reference_delete_disables_active_pocket_tts_and_preserves_runtime_flag() {
        let tmp = tempdir().unwrap();
        let ref_store = VoiceCloneReferenceStore::new(tmp.path().join("voice-clone"));
        let rt_store = RuntimeStore::default();
        rt_store.set_local_voice_clone_runtimes_state(false, true, false, false, None, None);
        let mgr =
            VoiceCloneReferenceManager::new(rt_store.clone(), ref_store, AudioOperationGate::new());

        let wav = encode_mono_s16le_wav(24_000, &sine_pcm(24_000, 3, 2000));
        mgr.upload(&BASE64_STANDARD.encode(&wav), None).unwrap();
        rt_store
            .set_direction(crate::DirectionPatch {
                direction_id: translator_core::AudioDirection::Microphone,
                target_language: None,
                echo_target_language: None,
                enabled: None,
                voice_clone_enabled: Some(true),
                voice_clone_tts_model: Some(translator_core::LOCAL_POCKET_TTS_MODEL.to_owned()),
            })
            .unwrap();
        assert!(rt_store.snapshot().directions[0].voice_clone_enabled);

        mgr.delete().unwrap();
        let snap = rt_store.snapshot();
        assert!(snap.voice_clone.local_pocket_runtime_available);
        assert!(!snap.voice_clone.local_reference_present);
        assert!(!snap.voice_clone_available);
        assert!(!snap.directions[0].voice_clone_enabled);
        assert_eq!(
            snap.directions[0].voice_clone_tts_model.as_str(),
            translator_core::LOCAL_POCKET_TTS_MODEL
        );
    }
}
