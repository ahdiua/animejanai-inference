"""Read-only discovery of compilers, SDKs and runtime tools."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

from .assets import matches
from .common import (ToolError, check_nvenc, cuda_driver_paths, executable, find_trtexec,
                     text, with_paths)
from .migrate import report_legacy
from .models import ModelStore


FFMPEG = Path('/opt/ffmpeg')
BUILD_OUTPUTS = ('libaji.so', 'libaji_trt.so', 'libaji_cuda.so', 'aji_encode', 'aji_profile', 'aji_harness')


@dataclass
class Settings:
    root: Path
    models: Path
    cuda_root: Path | None = None
    trt_root: Path | None = None
    trtexec: Path | None = None
    cuda_version: str | None = None
    ffmpeg_variant: str | None = None
    auto: bool = False

    @property
    def venv(self):
        return self.root / '.venv'

    @property
    def python(self):
        return self.venv / 'bin/python3'

    @property
    def store(self):
        return ModelStore(self.root, self.models)


@dataclass(frozen=True)
class TensorRT:
    root: Path
    include: Path
    lib: Path
    trtexec: Path
    version: str


def versions(root):
    # The same plain KEY=value entries are sourced by the Bash packager.
    settings = {}
    for line in (root / 'scripts/runtime-versions.sh').read_text().splitlines():
        if line and not line.startswith('#'):
            key, value = line.split('=', 1)
            settings[key] = value
    return settings


def ubuntu_version():
    release = platform.freedesktop_os_release()
    version = release.get('VERSION_ID')
    if (release['ID'] != 'ubuntu' or version not in ('22.04', '24.04')
            or platform.machine() != 'x86_64'):
        raise ToolError('自动安装仅支持 Ubuntu 22.04/24.04 x86_64。')
    return version


def gpu_driver():
    output = text(['nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader'])
    if not output:
        raise ToolError('没有检测到 NVIDIA GPU。')
    print(output)
    driver = output.splitlines()[0].rsplit(',', 1)[-1].strip()
    if not re.match(r'[0-9]+[.]', driver):
        raise ToolError('无法识别 NVIDIA 驱动版本。')
    return int(driver.split('.')[0])


def cuda_toolkit(root=None):
    if root:
        nvcc = root / 'bin/nvcc'
    else:
        name = os.environ.get('CUDACXX') or 'nvcc'
        nvcc = Path(shutil.which(name) or (name if name != 'nvcc' else '/usr/local/cuda/bin/nvcc'))
    if not executable(nvcc):
        raise ToolError(f'未找到 nvcc，{nvcc}')
    nvcc = nvcc.resolve()
    match = re.search(r'release (13[.][0-9]+)\b', text([nvcc, '--version']))
    if not match:
        raise ToolError(f'需要 CUDA Toolkit 13.x，{nvcc}')
    print(f'CUDA Toolkit {match[1]}  {nvcc}')
    return nvcc


def header_version(header):
    definitions = dict(re.findall(r'^\s*#define\s+(\w+)\s+(\w+)', header.read_text(), re.M))

    def number(field):
        value = 'NV_TENSORRT_' + field
        for _ in range(8):
            value = definitions.get(value, '')
            if value.isdecimal():
                return int(value)
        raise ToolError(f'无法解析 {header} 的 {field}')

    return tuple(number(key) for key in ('MAJOR', 'MINOR', 'PATCH'))


def tensorrt(root=None, trtexec=None, env=None):
    for prefix in ([root] if root else [Path('/usr'), Path.home() / 'sdk/tensorrt/usr']):
        header = next((p / 'NvInferVersion.h' for p in
                       (prefix / 'include/x86_64-linux-gnu', prefix / 'include')
                       if (p / 'NvInferVersion.h').is_file()), None)
        lib = next((p for p in (prefix / 'lib/x86_64-linux-gnu', prefix / 'lib')
                    if (p / 'libnvinfer.so').is_file()), None)
        if not header or not lib:
            continue
        try:
            major, minor, patch = header_version(header)
            if major != 11:
                continue
            tool = find_trtexec(prefix, trtexec)
            result = subprocess.run([tool, '--help'], text=True, capture_output=True, timeout=30,
                                    env=with_paths(env, LD_LIBRARY_PATH=[*cuda_driver_paths(), lib]))
        except (OSError, ToolError, subprocess.TimeoutExpired):
            continue
        found = re.search(r'TensorRT v([0-9]+)', result.stdout + result.stderr)
        if result.returncode or not found or int(found[1]) != major * 10000 + minor * 100 + patch:
            continue
        version = f'{major}.{minor}.{patch}'
        print(f'TensorRT {version}  {prefix}  {tool}')
        return TensorRT(prefix, header.parent, lib, tool, version)
    raise ToolError('未找到版本一致的 TensorRT 11 开发库和 trtexec，请指定 --trt-root 或 --trtexec。')


def build_environment(cuda=None, trt=None):
    bins = [FFMPEG / 'bin']
    libs = [FFMPEG / 'lib']
    if cuda:
        bins.append(cuda / 'bin')
        libs.append(cuda / 'lib64')
    if trt and trt.root != Path('/usr'):
        libs.insert(0, trt.lib)
    env = with_paths(PATH=bins, LD_LIBRARY_PATH=[*cuda_driver_paths(), *libs], PKG_CONFIG_PATH=[FFMPEG / 'lib/pkgconfig'])
    if cuda:
        env.update(CUDA_HOME=str(cuda), CUDACXX=str(cuda / 'bin/nvcc'))
    return env


def cmake_tool(venv):
    for candidate in (shutil.which('cmake'), venv / 'bin/cmake'):
        if not candidate or not executable(Path(candidate)):
            continue
        match = re.search(r'cmake version (\d+)[.](\d+)', text([candidate, '--version']))
        if match and (int(match[1]), int(match[2])) >= (3, 24):
            return Path(candidate)
    raise ToolError('需要 CMake 3.24+，请运行 ./deploy.sh --ffmpeg。')


def numpy_version(python, pins):
    version = text([python, '-c', 'import sys; print("%d.%d" % sys.version_info[:2])'])
    if version in ('3.10', '3.11'):
        return '2.2.6'
    if version in ('3.12', '3.13', '3.14'):
        return pins['AJI_NUMPY_VERSION']
    raise ToolError(f'模型工具需要 Python 3.10–3.14，当前为 {version}。')


def preflight(settings):
    python = settings.python if executable(settings.python) else sys.executable
    numpy_version(python, versions(settings.root))
    try:
        cmake_tool(settings.venv)
    except ToolError:
        print('未检测到 CMake 3.24+，将通过 APT 或项目 .venv 安装。')


def check_build_outputs(build):
    missing = [name for name in BUILD_OUTPUTS if not (build / name).is_file()]
    if missing:
        raise ToolError(f'构建目录 {build} 缺少 {", ".join(missing)}。')
    print(f'构建产物齐全，{build}')


def check_ffmpeg(env):
    print(text(['ffmpeg', '-version'], env=env).splitlines()[0])
    text(['pkg-config', '--exists', 'libavformat', 'libavcodec', 'libavutil',
          'libavfilter', 'libswscale'], env=env)


def check_tools(settings):
    print(cmake_tool(settings.venv))
    for tool in ('gcc', 'g++', 'pkg-config', 'git'):
        print(text([tool, '--version']).splitlines()[0])


def check_python(settings):
    if not executable(settings.python):
        raise ToolError(f'未找到项目虚拟环境 {settings.venv}，请先运行 --venv。')
    print(text([settings.python, '-B', '-c',
                'import onnx, numpy; print("ONNX", onnx.__version__, "NumPy", numpy.__version__)']))


def check_models(store):
    rows = store.rows()
    missing = [row.file for row in rows if not matches(store.directory / row.file, row.sha)]
    print(f'{store.directory}  已校验 {len(rows) - len(missing)}/{len(rows)}')
    for name in missing:
        print(f'  缺失或校验失败，{name}')
    report_legacy(store.directory)


def diagnose(settings):
    env = build_environment(settings.cuda_root)

    def nvenc():
        status = check_nvenc(env)
        if status.error:
            raise ToolError(status.error)
        print('NVENC 由容器补丁修复。' if status.preload else 'NVENC 原生编码正常。')

    checks = [
        ('NVIDIA 驱动', gpu_driver),
        ('操作系统', lambda: print(platform.freedesktop_os_release()['PRETTY_NAME'], platform.machine())),
        ('CUDA Toolkit', lambda: cuda_toolkit(settings.cuda_root)),
        ('TensorRT', lambda: tensorrt(settings.trt_root, settings.trtexec, env)),
        ('FFmpeg 与开发库', lambda: check_ffmpeg(env)),
        ('NVENC', nvenc),
        ('编译工具链', lambda: check_tools(settings)),
        ('Python 虚拟环境', lambda: check_python(settings)),
        ('构建产物', lambda: check_build_outputs(settings.root / 'build')),
        ('模型', lambda: check_models(settings.store)),
    ]
    failures = 0
    for i, (name, check) in enumerate(checks, 1):
        print(f'\n[{i}/{len(checks)}] {name}')
        try:
            check()
        except (OSError, ToolError, subprocess.SubprocessError) as error:
            failures += 1
            print(f'检查失败，{error}')
    print(f'环境自检完成，失败项目 {failures}。')
    return int(bool(failures))
