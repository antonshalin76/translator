#!/usr/bin/env bash
set -eu
export CARGO_BUILD_JOBS=8
bin="${ANDROID_NDK_HOME:?}/toolchains/llvm/prebuilt/linux-x86_64/bin"
export CC_aarch64_linux_android="$bin/aarch64-linux-android26-clang"
export CXX_aarch64_linux_android="$bin/aarch64-linux-android26-clang++"
export AR_aarch64_linux_android="$bin/llvm-ar"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$CC_aarch64_linux_android"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS="-C target-cpu=generic -C strip=symbols"
cd "$(dirname "$0")"
cargo build --release --locked --target aarch64-linux-android
install -Dm755 "${CARGO_TARGET_DIR:-target}/aarch64-linux-android/release/translator-pocket" \
    ../app/build/pocket/arm64-v8a/libtranslator_pocket.so
