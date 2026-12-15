#include <jni.h>

#include "gguf_loader.h"
#include "pipeline/pipeline_internal.h"
#include "qwen3_tts.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <mutex>
#include <string>
#include <vector>

namespace {
constexpr int sample_rate = 24000;
constexpr int max_audio_tokens = 384;
constexpr int max_wav_samples = (1572864 - 44) / 2;
std::mutex inference;

struct DeviceVoice {
    qwen3_tts::Qwen3TTS engine;
    std::vector<float> reference;
    std::atomic_bool cancelled{false};
    int threads = 1;
};

DeviceVoice & voice(jlong handle) {
    return *reinterpret_cast<DeviceVoice *>(handle);
}

std::string utf8(JNIEnv *env, jbyteArray bytes) {
    std::string result(env->GetArrayLength(bytes), '\0');
    env->GetByteArrayRegion(bytes, 0, result.size(), reinterpret_cast<jbyte *>(result.data()));
    return result;
}
}

extern "C" JNIEXPORT jlong JNICALL
Java_com_translator_audio_DeviceVoice_nativeCreate(JNIEnv *, jclass) {
    try {
        return reinterpret_cast<jlong>(new DeviceVoice());
    } catch (...) {
        return 0;
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_translator_audio_DeviceVoice_nativeFree(JNIEnv *, jclass, jlong handle) {
    std::lock_guard<std::mutex> guard(inference);
    delete &voice(handle);
}

extern "C" JNIEXPORT void JNICALL
Java_com_translator_audio_DeviceVoice_nativeCancel(JNIEnv *, jclass, jlong handle, jboolean cancelled) {
    voice(handle).cancelled.store(cancelled == JNI_TRUE);
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_translator_audio_DeviceVoice_nativeLoad(JNIEnv *env, jclass, jlong handle,
        jbyteArray model_dir, jbyteArray model_name, jshortArray reference, jint reference_rate, jint threads) {
    try {
        auto &device = voice(handle);
        std::lock_guard<std::mutex> guard(inference);
        if (device.cancelled.load()) {
            return JNI_FALSE;
        }
        auto dir = utf8(env, model_dir);
        auto name = utf8(env, model_name);
        std::vector<jshort> pcm(env->GetArrayLength(reference));
        env->GetShortArrayRegion(reference, 0, pcm.size(), pcm.data());
        if (env->ExceptionCheck()) {
            return JNI_FALSE;
        }
        std::vector<float> samples(pcm.size());
        std::transform(pcm.begin(), pcm.end(), samples.begin(), [](jshort sample) { return sample / 32768.0f; });
        qwen3_tts::pipeline_internal::resample_linear(samples.data(), samples.size(), reference_rate,
                                                     device.reference, sample_rate);
        device.threads = threads;
        qwen3_tts::set_cpu_thread_count(threads);
        if (device.cancelled.load() || !device.engine.load_models(dir, name)
                || !device.engine.get_model_capabilities().supports_voice_clone) {
            return JNI_FALSE;
        }
        return JNI_TRUE;
    } catch (...) {
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jshortArray JNICALL
Java_com_translator_audio_DeviceVoice_nativeSynthesize(JNIEnv *env, jclass, jlong handle,
        jbyteArray text, jint language_id) {
    try {
        auto &device = voice(handle);
        std::lock_guard<std::mutex> guard(inference);
        if (device.cancelled.load()) {
            return nullptr;
        }
        auto phrase = utf8(env, text);
        if (env->ExceptionCheck()) {
            return nullptr;
        }
        qwen3_tts::set_cpu_thread_count(device.threads);
        qwen3_tts::tts_streaming_params options;
        options.collect_audio = true;
        options.chunk_sec = 1.0f;
        options.generation.language_id = language_id;
        options.generation.max_audio_tokens = max_audio_tokens;
        options.generation.print_timing = false;
        auto result = device.engine.synthesize_with_voice_streaming(phrase,
                device.reference.data(), device.reference.size(),
                [&](const qwen3_tts::tts_audio_chunk &) { return !device.cancelled.load(); }, options);
        if (device.cancelled.load() || !result.success || result.sample_rate != sample_rate
                || result.audio.empty() || result.audio.size() > max_wav_samples
                || result.decode_frames >= max_audio_tokens) {
            return nullptr;
        }
        std::vector<jshort> pcm(result.audio.size());
        std::transform(result.audio.begin(), result.audio.end(), pcm.begin(), [](float sample) {
            return std::isfinite(sample)
                    ? static_cast<jshort>(std::lrintf(std::clamp(sample, -1.0f, 1.0f) * 32767.0f)) : 0;
        });
        jshortArray output = env->NewShortArray(pcm.size());
        if (output != nullptr) {
            env->SetShortArrayRegion(output, 0, pcm.size(), pcm.data());
        }
        return output;
    } catch (...) {
        return nullptr;
    }
}
