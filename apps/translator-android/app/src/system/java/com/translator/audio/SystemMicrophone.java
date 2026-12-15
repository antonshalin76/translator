package com.translator.audio;

import android.Manifest;
import android.content.Context;
import android.content.pm.PackageManager;
import android.media.AudioFormat;
import android.media.AudioManager;
import android.media.AudioTrack;
import android.media.audiopolicy.AudioMix;
import android.media.audiopolicy.AudioMixingRule;
import android.media.audiopolicy.AudioPolicy;
import android.os.Looper;
import android.os.Process;
import android.os.UserHandle;

import java.io.IOException;

public final class SystemMicrophone implements AutoCloseable {
    private final AudioManager manager;
    private final AudioPolicy policy;
    private final AudioTrack track;
    private boolean closed;

    private SystemMicrophone(AudioManager manager, AudioPolicy policy, AudioTrack track) {
        this.manager = manager;
        this.policy = policy;
        this.track = track;
    }

    public static SystemMicrophone open(Context context, int targetUid, AudioFormat format) throws IOException {
        if (context.checkSelfPermission(Manifest.permission.MODIFY_AUDIO_ROUTING) != PackageManager.PERMISSION_GRANTED
                || context.checkSelfPermission(Manifest.permission.CAPTURE_AUDIO_OUTPUT)
                != PackageManager.PERMISSION_GRANTED) {
            throw new IOException("Virtual microphone requires privileged audio permissions");
        }
        if (!Process.isApplicationUid(targetUid) || targetUid == Process.myUid()
                || !Process.myUserHandle().equals(UserHandle.getUserHandleForUid(targetUid))) {
            throw new IOException("Select another app in the same Android profile");
        }
        if (format.getEncoding() != AudioFormat.ENCODING_PCM_16BIT
                || format.getChannelMask() != AudioFormat.CHANNEL_OUT_MONO
                || format.getSampleRate() <= 0) {
            throw new IOException("Virtual microphone requires a mono PCM16 output format");
        }
        AudioManager manager = context.getSystemService(AudioManager.class);
        if (manager == null) {
            throw new IOException("Android audio service is unavailable");
        }

        AudioPolicy policy = null;
        AudioTrack track = null;
        boolean registered = false;
        try {
            AudioMixingRule rule = new AudioMixingRule.Builder()
                    .setTargetMixRole(AudioMixingRule.MIX_ROLE_INJECTOR)
                    .addMixRule(AudioMixingRule.RULE_MATCH_UID, targetUid)
                    .build();
            AudioMix mix = new AudioMix.Builder(rule)
                    .setFormat(format)
                    .setRouteFlags(AudioMix.ROUTE_FLAG_LOOP_BACK)
                    .build();
            policy = new AudioPolicy.Builder(context)
                    .setLooper(Looper.getMainLooper())
                    .addMix(mix)
                    .build();
            if (manager.registerAudioPolicy(policy) != AudioManager.SUCCESS) {
                throw new IOException("Android rejected the virtual microphone route");
            }
            registered = true;
            track = policy.createAudioTrackSource(mix);
            if (track == null || track.getState() != AudioTrack.STATE_INITIALIZED) {
                throw new IOException("Android could not open the virtual microphone track");
            }
            return new SystemMicrophone(manager, policy, track);
        } catch (IOException | RuntimeException | LinkageError error) {
            IOException failure = error instanceof IOException exception
                    ? exception : new IOException("Could not open the virtual microphone", error);
            if (registered) {
                try {
                    release(manager, policy, track);
                } catch (RuntimeException | LinkageError cleanupError) {
                    failure.addSuppressed(cleanupError);
                }
            }
            throw failure;
        }
    }

    public AudioTrack track() {
        return track;
    }

    @Override
    public synchronized void close() {
        if (!closed) {
            closed = true;
            release(manager, policy, track);
        }
    }

    private static void release(AudioManager manager, AudioPolicy policy, AudioTrack track) {
        try {
            if (track != null) {
                track.release();
            }
        } finally {
            manager.unregisterAudioPolicy(policy);
        }
    }
}
