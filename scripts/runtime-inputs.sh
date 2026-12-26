# shellcheck shell=bash
# Functions for the Ubuntu packager. Sourcing this file performs no installs.

runtime_inputs() {
    local cuda_suffix
    # Pin the compiler, its device toolchain and the runtime separately. Their
    # patch numbers differ even within one CUDA release.
    cuda_suffix=${AJI_CUDA_RELEASE//./-}
    build_packages=(
        "cuda-nvcc-$cuda_suffix=$AJI_CUDA_NVCC_VERSION"
        "cuda-crt-$cuda_suffix=$AJI_CUDA_NVCC_VERSION"
        "libnvvm-$cuda_suffix=$AJI_CUDA_NVCC_VERSION"
        "libnvptxcompiler-$cuda_suffix=$AJI_CUDA_NVCC_VERSION"
        "cuda-cudart-$cuda_suffix=$AJI_CUDA_RUNTIME_VERSION"
        "cuda-cudart-dev-$cuda_suffix=$AJI_CUDA_RUNTIME_VERSION"
        "cuda-culibos-dev-$cuda_suffix=$AJI_CUDA_RUNTIME_VERSION"
        "cuda-driver-dev-$cuda_suffix=$AJI_CUDA_RUNTIME_VERSION"
        "cuda-cuobjdump-$cuda_suffix=$AJI_CUDA_RUNTIME_VERSION"
        "cccl-$cuda_suffix=$AJI_CUDA_CCCL_VERSION"
        "libnvinfer-dev=$AJI_TRT_VERSION"
        "libnvinfer11=$AJI_TRT_VERSION"
    )
    if [[ "$CHECK_ONLY" -eq 0 ]]; then
        build_packages+=("libnvinfer-bin=$AJI_TRT_VERSION" "libnvinfer-plugin11=$AJI_TRT_VERSION"
                         "libnvonnxparsers11=$AJI_TRT_VERSION")
    fi

    arch_options=("-DCMAKE_CUDA_ARCHITECTURES=${GPU_ARCH}-real")
    case "$GPU_ARCH" in
        89|120) arch_options+=("-DAJI_NATIVE_CUDA_ARCHITECTURES=${GPU_ARCH}-real") ;;
    esac
}

installed_packages() {
    local spec name version
    for spec in "${build_packages[@]}"; do
        name=${spec%%=*}
        version=$(dpkg-query -W -f='${Version}' "$name" 2>/dev/null) || version=missing
        if [[ "$version" != "${spec#*=}" ]]; then
            echo "Expected $spec, found $version (use --install-deps)." >&2
            return 1
        fi
        printf '%s=%s\n' "$name" "$version"
    done
}

download() {
    local url="$1"
    local destination="$2"
    local attempt request_url separator delay status=1
    for attempt in 1 2 3 4 5; do
        request_url="${url}"
        # Ask GitHub for a fresh release redirect after a failed request instead
        # of repeatedly fetching a potentially cached gateway error/expired URL.
        if ((attempt > 1)) && [[ "${url}" == https://github.com/*/releases/download/* ]]; then
            separator='?'
            [[ "${url}" != *\?* ]] || separator='&'
            request_url="${url}${separator}aji_retry=$(date +%s)-${RANDOM}-${attempt}"
        fi
        echo "Downloading $(basename "${destination}") (attempt ${attempt}/5): ${url}"
        if curl --fail --location --proto '=https' --proto-redir '=https' --connect-timeout 30 --speed-limit 1 --speed-time 60 \
            --output "${destination}.part" "${request_url}"; then
            if [[ -s "${destination}.part" ]]; then
                mv "${destination}.part" "${destination}" || return 1
                return 0
            fi
            echo "Empty download: ${url}" >&2
            status=1
        else
            status=$?
        fi
        rm -f -- "${destination}.part"
        if ((attempt < 5)); then
            delay=$((5 * (1 << (attempt - 1))))
            echo "Download failed (exit ${status}); retrying in ${delay}s: ${url}" >&2
            sleep "${delay}"
        fi
    done
    echo "Download failed after 5 attempts: ${url}" >&2
    return "${status}"
}

aji_sha_ok() {
    local actual
    [[ -f "$1" && -s "$1" && "$2" =~ ^[0-9a-f]{64}$ ]] || return 1
    actual=$(sha256sum < "$1") || return 1
    [[ "${actual%% *}" == "$2" ]]
}

download_pinned() {
    local url=$1 output=$2 expected=$3
    download "$url" "$output" || return 1
    if ! aji_sha_ok "$output" "$expected"; then
        echo "SHA256 mismatch for $url" >&2
        return 1
    fi
}

model_python() {
    if [[ ! -x "${MODEL_PYTHON}" ]]; then
        python3 -m venv "${WORK_DIR}/model-converter"
        "${WORK_DIR}/model-converter/bin/pip" install --disable-pip-version-check \
            --no-cache-dir "numpy==$AJI_NUMPY_VERSION" "onnx==$AJI_ONNX_VERSION"
    fi
}

stage_model() {
    local kind="$1" file="$2" sha="$3" url="$4" mirror="$5"
    local local_path="${LOCAL_MODELS_DIR}/${file}"
    local staged_path="${STAGE_ROOT}/onnx/${file}"
    mkdir -p "$(dirname "${staged_path}")"
    if [[ -s "${local_path}" ]]; then
        echo "Using local model: ${file}"
        cp -aL "${local_path}" "${staged_path}"
    else
        case "${kind}" in
            onnx)
                download "${url}" "${staged_path}" ||
                    { [[ "${mirror}" != "-" ]] && download "${mirror}" "${staged_path}"; }
                ;;
            apisr)
                if [[ -s "${PROJECT_ROOT}/models/${file}" ]]; then
                    cp -aL "${PROJECT_ROOT}/models/${file}" "${staged_path}"
                else
                    model_python
                    "${MODEL_PYTHON}" "${PROJECT_ROOT}/tools/prepare_apisr.py" \
                        --output "${staged_path}"
                fi
                ;;
            rife)
                # one archive holds every version: download it once
                local archive
                archive="${WORK_DIR}/$(basename "${url}")"
                [[ -s "${archive}" ]] || download "${url}" "${archive}"
                local extracted
                extracted=$(mktemp -d "${WORK_DIR}/rife.XXXXXX")
                python3 -B "$MODEL_TOOL" "$MODEL_MANIFEST" --extract "$archive" "$file" "$extracted"
                mv -- "$extracted/${file##*/}" "$staged_path"
                ;;
        esac
    fi
    if ! aji_sha_ok "${staged_path}" "${sha}"; then
        echo "Checksum mismatch for ${file}" >&2
        return 1
    fi
}

# This is the complete Python subset required on runtime hosts.
stage_launchers() {
    cp -a "${PROJECT_ROOT}/packaging/ubuntu24/runtime/." "${STAGE_ROOT}/"
    mkdir -p "$STAGE_ROOT/scripts/aji_tools"
    cp -a "$SCRIPT_DIR/encode-env.sh" "$SCRIPT_DIR/generate_cmd.py" "$STAGE_ROOT/scripts/"
    cp -a "$SCRIPT_DIR"/aji_tools/{__init__,common,commands,profiles,wizard}.py "$STAGE_ROOT/scripts/aji_tools/"
    cp -a "${PROJECT_ROOT}/generate_cmd.sh" "${STAGE_ROOT}/generate_cmd.sh"
    chmod +x "${STAGE_ROOT}/aji_encode" "${STAGE_ROOT}/ffmpeg" \
        "${STAGE_ROOT}/ffprobe" "${STAGE_ROOT}/trtexec" \
        "${STAGE_ROOT}/aji_harness" "${STAGE_ROOT}/aji_kernel_test" \
        "${STAGE_ROOT}/runtime-info.sh" "${STAGE_ROOT}/generate_cmd.sh"
}
