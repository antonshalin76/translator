cmake_minimum_required(VERSION 3.22)
project(translator_device_voice LANGUAGES C CXX)

include(FetchContent)
# The signed debug APK also runs inference on phones.
add_compile_options("$<$<CONFIG:Debug>:-O3>")
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(QWEN3_ANDROID_OPENMP OFF CACHE BOOL "" FORCE)
set(QWEN3_ANDROID_VULKAN OFF CACHE BOOL "" FORCE)
set(QWEN3_ANDROID_OPENCL OFF CACHE BOOL "" FORCE)

FetchContent_Declare(qwen3_android
    GIT_REPOSITORY https://github.com/Danmoreng/qwen3-tts-android.git
    GIT_TAG 35738304b31c425cc08fb5405372fedfd6531b3b
    GIT_SUBMODULES_RECURSE TRUE
)
FetchContent_Populate(qwen3_android)
add_subdirectory("${qwen3_android_SOURCE_DIR}/app/src/main/cpp"
    "${qwen3_android_BINARY_DIR}" EXCLUDE_FROM_ALL)

add_library(translator_device_voice SHARED device_voice.cpp)
target_compile_features(translator_device_voice PRIVATE cxx_std_17)
target_link_libraries(translator_device_voice PRIVATE qwen3_tts)
