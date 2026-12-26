#!/usr/bin/env bash
# Build a self-contained AnimeJaNai runtime archive for Ubuntu 24.04.
#
# The resulting archive contains the full TensorRT runtime and one TensorRT
# builder resource (matching the selected GPU SM), so missing engines can be
# built on the target GPU without installing CUDA Toolkit or TensorRT there.

set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

GPU_ARCH="89"
OUTPUT_DIR="${PROJECT_ROOT}/dist"
LOCAL_MODELS_DIR="${PROJECT_ROOT}/onnx"
INSTALL_DEPS=0
CHECK_ONLY=0
KEEP_WORK=0
PACKAGE_VERSION="${PACKAGE_VERSION:-}"

usage() {
    cat <<'EOF'
Usage: scripts/package-ubuntu24-runtime.sh [options]

Options:
  --gpu-arch <75|80|86|89|90|100|120>
                              TensorRT builder/GPU architecture (default: 89)
  --output-dir <path>         Archive output directory (default: ./dist)
  --models-dir <path>         Prefer models from this directory before download
  --version <value>           Package version (default: git describe/commit)
  --install-deps              Install Ubuntu 24.04 build dependencies with apt
  --check                     Build every target and run the CPU tests, without
                              packaging (what fork-linux-ci.yml runs)
  --keep-work                 Keep the temporary work directory for inspection
  -h, --help                  Show this help

The script must run on Ubuntu 24.04 x86_64. GitHub Actions invokes this exact
script with --install-deps. A target GPU is not needed while packaging.
EOF
}

while (($#)); do
    case "$1" in
        --gpu-arch)
            GPU_ARCH="${2#sm}"
            shift 2
            ;;
        --output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --models-dir)
            LOCAL_MODELS_DIR="$2"
            shift 2
            ;;
        --version)
            PACKAGE_VERSION="$2"
            shift 2
            ;;
        --install-deps)
            INSTALL_DEPS=1
            shift
            ;;
        --check)
            CHECK_ONLY=1
            shift
            ;;
        --keep-work)
            KEEP_WORK=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

case "${GPU_ARCH}" in
    75|80|86|89|90|100|120) ;;
    *)
        echo "Unsupported GPU architecture: sm${GPU_ARCH}" >&2
        exit 2
        ;;
esac

if [[ "$(uname -m)" != "x86_64" ]]; then
    echo "This packager currently supports x86_64 only." >&2
    exit 1
fi

if [[ ! -r /etc/os-release ]]; then
    echo "Cannot identify the host OS." >&2
    exit 1
fi
# shellcheck disable=SC1091
source /etc/os-release
if [[ "${ID:-}" != "ubuntu" || "${VERSION_ID:-}" != "24.04" ]]; then
    echo "Ubuntu 24.04 is required; detected ${PRETTY_NAME:-unknown}." >&2
    exit 1
fi

# shellcheck source=scripts/runtime-versions.sh
source "$SCRIPT_DIR/runtime-versions.sh"
MODEL_TOOL="$SCRIPT_DIR/aji_tools/assets.py"
MODEL_MANIFEST="$SCRIPT_DIR/runtime-models.tsv"

run_root() {
    if [[ "$(id -u)" -eq 0 ]]; then
        "$@"
    elif command -v sudo >/dev/null 2>&1; then
        sudo "$@"
    else
        echo "Root access is required to install packages: $*" >&2
        return 1
    fi
}

# shellcheck source=scripts/runtime-inputs.sh
source "$SCRIPT_DIR/runtime-inputs.sh"
runtime_inputs

install_dependencies() (
    local dep_tmp
    dep_tmp=$(mktemp -d)
    trap 'rm -rf -- "$dep_tmp"' EXIT
    run_root apt-get update
    run_root apt-get install -y --no-install-recommends \
        ca-certificates curl gnupg git build-essential cmake ninja-build pkg-config \
        patchelf p7zip-full python3 python3-venv xz-utils zstd
    download_pinned "$AJI_KEYRING_2404_URL" "$dep_tmp/cuda-keyring.deb" "$AJI_KEYRING_2404_SHA256"
    run_root dpkg -i "$dep_tmp/cuda-keyring.deb"
    run_root apt-get update
    run_root apt-get install -y --no-install-recommends "${build_packages[@]}"
    run_root ldconfig
)

if [[ "${INSTALL_DEPS}" -eq 1 ]]; then
    install_dependencies
fi

for command_name in cmake ninja curl patchelf 7z zstd pkg-config python3; do
    if ! command -v "${command_name}" >/dev/null 2>&1; then
        echo "Missing required command: ${command_name} (use --install-deps)" >&2
        exit 1
    fi
done

# Validate all rows up front. Process substitution would discard read errors.
MODEL_ROWS=$(python3 -B "$MODEL_TOOL" "$MODEL_MANIFEST")
PACKAGE_VERSIONS=$(installed_packages)
CUDA_PREFIX="/usr/local/cuda-$AJI_CUDA_RELEASE"
NVCC="$CUDA_PREFIX/bin/nvcc"
if [[ ! -x "$NVCC" ]]; then
    echo "Missing pinned CUDA compiler: $NVCC" >&2
    exit 1
fi

TRTEXEC=""
for candidate in /usr/src/tensorrt/bin/trtexec /usr/bin/trtexec; do
    if [[ -x "$candidate" ]]; then
        TRTEXEC=$(readlink -f "$candidate")
        break
    fi
done
if [[ -z "${TRTEXEC}" && "${CHECK_ONLY}" -eq 0 ]]; then
    echo "trtexec was not found (install libnvinfer-bin)." >&2
    exit 1
fi

if [[ -z "${PACKAGE_VERSION}" ]]; then
    PACKAGE_VERSION="$(git -C "${PROJECT_ROOT}" describe --tags --always --dirty 2>/dev/null || date -u +%Y%m%d)"
fi
PACKAGE_VERSION="$(printf '%s' "${PACKAGE_VERSION}" | tr -cs 'A-Za-z0-9._-' '-')"

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/aji-runtime.XXXXXX")"
PROGRESS_PID=""
cleanup() {
    if [[ -n "${PROGRESS_PID}" ]]; then
        kill "${PROGRESS_PID}" 2>/dev/null || true
        wait "${PROGRESS_PID}" 2>/dev/null || true
    fi
    if [[ "${KEEP_WORK}" -eq 1 ]]; then
        echo "Kept work directory: ${WORK_DIR}"
    else
        rm -rf "${WORK_DIR}"
    fi
}
trap cleanup EXIT

FFMPEG_ROOT="${WORK_DIR}/ffmpeg"
FFMPEG_ARCHIVE="${WORK_DIR}/ffmpeg.tar.xz"
download_pinned "$FFMPEG_TAR_N81_URL" "$FFMPEG_ARCHIVE" "$FFMPEG_N81_SHA256"
mkdir -p "${FFMPEG_ROOT}"
tar -xJf "${FFMPEG_ARCHIVE}" -C "${FFMPEG_ROOT}" --strip-components=1
for pc_file in "${FFMPEG_ROOT}"/lib/pkgconfig/*.pc; do
    sed -i "s|^prefix=.*|prefix=${FFMPEG_ROOT}|" "${pc_file}"
done

BUILD_DIR="${WORK_DIR}/build"
PKG_CONFIG_PATH="${FFMPEG_ROOT}/lib/pkgconfig${PKG_CONFIG_PATH:+:${PKG_CONFIG_PATH}}" \
CUDACXX="${NVCC}" \
cmake -B "${BUILD_DIR}" -S "${PROJECT_ROOT}" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DAJI_TRT_ROOT=/usr \
    "${arch_options[@]}"

if [[ "${CHECK_ONLY}" -eq 1 ]]; then
    cmake --build "${BUILD_DIR}" --parallel "$(nproc)"
    # CMake skips aji_encode silently when it cannot find FFmpeg
    if [[ ! -x "${BUILD_DIR}/aji_encode" ]]; then
        echo "aji_encode was not built." >&2
        exit 1
    fi
    ctest --test-dir "${BUILD_DIR}" -L cpu --no-tests=error --output-on-failure
    # aji_encode loads CUDA when first used: it must start without the driver
    if readelf -d "${BUILD_DIR}/aji_encode" | grep -E 'NEEDED.*lib(cuda|cudart)[.]so'; then
        echo "aji_encode links CUDA directly." >&2
        exit 1
    fi
    LD_LIBRARY_PATH="${FFMPEG_ROOT}/lib:${BUILD_DIR}" \
        "${BUILD_DIR}/aji_encode" --help >/dev/null
    LD_LIBRARY_PATH="${FFMPEG_ROOT}/lib" \
        "${BUILD_DIR}/aji_profile" snapshot "${PROJECT_ROOT}/packaging/ubuntu24/runtime/animejanai.conf" 1003 >/dev/null
    echo "Check passed: sm${GPU_ARCH} build and CPU tests (GPU tests were built, not run)."
    exit 0
fi

cmake --build "${BUILD_DIR}" --parallel "$(nproc)" \
    --target aji aji_trt aji_encode aji_profile aji_harness aji_kernel_test

PACKAGE_NAME="animejanai-ubuntu24-x86_64-sm${GPU_ARCH}-${PACKAGE_VERSION}"
STAGE_ROOT="${WORK_DIR}/${PACKAGE_NAME}"
mkdir -p "${STAGE_ROOT}/build" "${STAGE_ROOT}/bin" "${STAGE_ROOT}/lib" \
    "${STAGE_ROOT}/onnx/rife" "${STAGE_ROOT}/licenses"

for output in libaji.so libaji_trt.so aji_encode aji_profile aji_harness aji_kernel_test; do
    if [[ ! -e "${BUILD_DIR}/${output}" ]]; then
        echo "Expected build output is missing: ${output}" >&2
        exit 1
    fi
    cp -a "${BUILD_DIR}/${output}" "${STAGE_ROOT}/build/"
done
if [[ "$GPU_ARCH" == 89 || "$GPU_ARCH" == 120 ]]; then
    "$CUDA_PREFIX/bin/cuobjdump" --list-elf "$STAGE_ROOT/build/libaji_trt.so" > "$WORK_DIR/elf-list"
    targets=$(grep -oE 'sm_[0-9]+[a-z]?' "$WORK_DIR/elf-list" | sort -u)
    [[ "$targets" == "sm_$GPU_ARCH" ]] || { echo "Unexpected CUDA targets: $targets" >&2; exit 1; }
    "$CUDA_PREFIX/bin/cuobjdump" --gpu-architecture "sm_$GPU_ARCH" --dump-elf-symbols \
        "$STAGE_ROOT/build/libaji_trt.so" > "$WORK_DIR/elf-symbols"
    for symbol in k_conv3x3 k_post_fused; do
        grep -q "$symbol" "$WORK_DIR/elf-symbols" || { echo "Missing sm_$GPU_ARCH kernel: $symbol" >&2; exit 1; }
    done
    stat -c '%n: %s bytes' "$STAGE_ROOT/build/libaji_trt.so"
fi
cp -a "${TRTEXEC}" "${STAGE_ROOT}/bin/trtexec.real"
cp -a "${FFMPEG_ROOT}/bin/ffmpeg" "${STAGE_ROOT}/bin/ffmpeg.real"
cp -a "${FFMPEG_ROOT}/bin/ffprobe" "${STAGE_ROOT}/bin/ffprobe.real"
cp -a "${FFMPEG_ROOT}"/lib/*.so* "${STAGE_ROOT}/lib/"
ln -s trtexec.real "${STAGE_ROOT}/bin/trtexec"
ln -s ffmpeg.real "${STAGE_ROOT}/bin/ffmpeg"
ln -s ffprobe.real "${STAGE_ROOT}/bin/ffprobe"

find_library_path() {
    local soname="$1"
    local result
    if [[ "$soname" == libcudart.so.* ]]; then
        result="$CUDA_PREFIX/lib64/$soname"
    else
        result="/usr/lib/x86_64-linux-gnu/$soname"
        # Builder resource DSOs may carry only the full version suffix.
        if [[ ! -e "$result" ]]; then
            result=$(find /usr/lib/x86_64-linux-gnu -type f -name "$soname.*" -print -quit)
        fi
    fi
    if [[ -z "${result}" || ! -e "${result}" ]]; then
        echo "Required library was not found: ${soname}" >&2
        return 1
    fi
    readlink -f "${result}"
}

copy_library_family() {
    local soname="$1"
    local real_file source_dir base_prefix candidate
    real_file="$(find_library_path "${soname}")"
    source_dir="$(dirname "${real_file}")"
    base_prefix="${soname%.so*}.so"
    cp -a "${real_file}" "${STAGE_ROOT}/lib/"
    for candidate in "${source_dir}/${base_prefix}" "${source_dir}/${soname}"; do
        if [[ -L "${candidate}" ]]; then
            cp -a "${candidate}" "${STAGE_ROOT}/lib/"
        fi
    done
    if [[ ! -e "${STAGE_ROOT}/lib/${soname}" ]]; then
        ln -s "$(basename "${real_file}")" "${STAGE_ROOT}/lib/${soname}"
    fi
}

copy_library_family libnvinfer.so.11
copy_library_family libnvinfer_plugin.so.11
copy_library_family libnvonnxparser.so.11
copy_library_family "libnvinfer_builder_resource_sm${GPU_ARCH}.so.11"
copy_library_family libcudart.so.13

for elf_file in \
    "${STAGE_ROOT}/build/aji_encode" \
    "${STAGE_ROOT}/build/aji_profile" \
    "${STAGE_ROOT}/build/aji_harness" \
    "${STAGE_ROOT}/build/aji_kernel_test"; do
    patchelf --set-rpath '$ORIGIN:$ORIGIN/../lib' "${elf_file}"
done
patchelf --set-rpath '$ORIGIN:$ORIGIN/../lib' "${STAGE_ROOT}/build/libaji_trt.so"
patchelf --set-rpath '$ORIGIN/../lib' "${STAGE_ROOT}/bin/trtexec.real"
patchelf --set-rpath '$ORIGIN/../lib' "${STAGE_ROOT}/bin/ffmpeg.real"
patchelf --set-rpath '$ORIGIN/../lib' "${STAGE_ROOT}/bin/ffprobe.real"

# Models: the shared manifest (scripts/runtime-models.tsv) names every file,
# its digest and source, the same list deploy.sh installs for source builds.
MODEL_PYTHON="${WORK_DIR}/model-converter/bin/python"
while IFS=$'\t' read -r -u 3 _group kind file sha url mirror; do
    stage_model "${kind}" "${file}" "${sha}" "${url}" "${mirror}"
done 3<<< "$MODEL_ROWS"

stage_launchers

TRT_VERSION=$AJI_TRT_VERSION
CUDA_VERSION=$AJI_CUDA_RELEASE
{
    printf '%s\n' "$PACKAGE_VERSIONS"
    printf 'ffmpeg-url=%s\nffmpeg-sha256=%s\n' "$FFMPEG_TAR_N81_URL" "$FFMPEG_N81_SHA256"
    printf 'cuda-keyring-sha256=%s\n' "$AJI_KEYRING_2404_SHA256"
} > "$STAGE_ROOT/BUILD-DEPENDENCIES.txt"
sed -i \
    -e "s/@GPU_ARCH@/sm${GPU_ARCH}/g" \
    -e "s/@PACKAGE_VERSION@/${PACKAGE_VERSION}/g" \
    -e "s/@TRT_VERSION@/${TRT_VERSION}/g" \
    -e "s/@CUDA_VERSION@/${CUDA_VERSION}/g" \
    "${STAGE_ROOT}/README.md" "${STAGE_ROOT}/runtime-info.sh"

if [[ -d /usr/share/doc/libnvinfer11 ]]; then
    cp -a /usr/share/doc/libnvinfer11/copyright \
        "${STAGE_ROOT}/licenses/TensorRT-copyright" 2>/dev/null || true
fi
find "${FFMPEG_ROOT}" -maxdepth 2 -type f \
    \( -iname 'license*' -o -iname 'copying*' \) \
    -exec cp -a {} "${STAGE_ROOT}/licenses/" \; 2>/dev/null || true

(
    cd "${STAGE_ROOT}"
    find . -type f ! -name SHA256SUMS -print0 \
        | sort -z | xargs -0 sha256sum > SHA256SUMS
)

export LD_LIBRARY_PATH="${STAGE_ROOT}/build:${STAGE_ROOT}/lib"
"$STAGE_ROOT/generate_cmd.sh" --help >/dev/null
"$STAGE_ROOT/build/aji_profile" snapshot "$STAGE_ROOT/animejanai.conf" 1003 >/dev/null
for elf_file in "${STAGE_ROOT}/build/aji_encode" "${STAGE_ROOT}/build/aji_profile" \
                "${STAGE_ROOT}/build/libaji_trt.so" \
                "${STAGE_ROOT}/bin/trtexec.real"; do
    missing="$(ldd "${elf_file}" 2>&1 | awk '/not found/ && $1 != "libcuda.so.1" {print}')"
    if [[ -n "${missing}" ]]; then
        echo "Unresolved packaged dependency in ${elf_file}:" >&2
        echo "${missing}" >&2
        exit 1
    fi
done

mkdir -p "${OUTPUT_DIR}"
ARCHIVE_PATH="${OUTPUT_DIR}/${PACKAGE_NAME}.tar.zst"
SOURCE_EPOCH="${SOURCE_DATE_EPOCH:-$(git -C "${PROJECT_ROOT}" log -1 --format=%ct 2>/dev/null || date +%s)}"
STAGE_SIZE="$(du -sh "${STAGE_ROOT}" | cut -f1)"
ARCHIVE_STARTED_AT="$(date +%s)"

echo
echo "Compressing ${STAGE_SIZE} runtime archive with zstd -19 using all CPU threads..."
archive_progress() {
    local now elapsed minutes seconds output_size
    while sleep 30; do
        now="$(date +%s)"
        elapsed=$((now - ARCHIVE_STARTED_AT))
        minutes=$((elapsed / 60))
        seconds=$((elapsed % 60))
        output_size="pending"
        if [[ -f "${ARCHIVE_PATH}" ]]; then
            output_size="$(du -h "${ARCHIVE_PATH}" | cut -f1)"
        fi
        printf '[archive] zstd -19 running: %dm %02ds elapsed, %s written\n' \
            "${minutes}" "${seconds}" "${output_size}"
    done
}

archive_progress &
PROGRESS_PID=$!
archive_status=0
tar --sort=name --mtime="@${SOURCE_EPOCH}" \
    --owner=0 --group=0 --numeric-owner \
    -I 'zstd -T0 -19' \
    -C "${WORK_DIR}" -cf "${ARCHIVE_PATH}" "${PACKAGE_NAME}" \
    || archive_status=$?
kill "${PROGRESS_PID}" 2>/dev/null || true
wait "${PROGRESS_PID}" 2>/dev/null || true
PROGRESS_PID=""
if ((archive_status != 0)); then
    echo "Runtime archive compression failed with exit code ${archive_status}." >&2
    exit "${archive_status}"
fi
ARCHIVE_ELAPSED=$(( $(date +%s) - ARCHIVE_STARTED_AT ))
printf 'Compression finished in %dm %02ds.\n' \
    "$((ARCHIVE_ELAPSED / 60))" "$((ARCHIVE_ELAPSED % 60))"
(
    cd "${OUTPUT_DIR}"
    sha256sum "$(basename "${ARCHIVE_PATH}")" \
        > "$(basename "${ARCHIVE_PATH}").sha256"
)
if [[ -n "${AJI_OUTPUT_UID:-}" && -n "${AJI_OUTPUT_GID:-}" ]]; then
    chown "${AJI_OUTPUT_UID}:${AJI_OUTPUT_GID}" \
        "${ARCHIVE_PATH}" "${ARCHIVE_PATH}.sha256"
fi

echo
echo "Runtime package created:"
du -h "${ARCHIVE_PATH}" "${ARCHIVE_PATH}.sha256"
echo "GPU builder architecture: sm${GPU_ARCH}"
echo "Models: $(wc -l <<< "$MODEL_ROWS") verified ONNX files"
