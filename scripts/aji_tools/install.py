"""Install a project venv, FFmpeg and the optional NVENC patch on Ubuntu."""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tempfile

from .common import NVENC_FIX, ToolError, check_nvenc, choose, executable, text
from .downloads import fetch
from .environment import (FFMPEG, build_environment, check_ffmpeg, cmake_tool,
                          numpy_version, preflight, ubuntu_version, versions)
from . import ubuntu


MASTER_URL = ('https://github.com/BtbN/FFmpeg-Builds/releases/download/autobuild-2026-08-31-13-27/'
              'ffmpeg-N-126342-gf88b741dbf-linux64-gpl-shared.tar.xz')
MASTER_SHA = '390706494998c2e2e97d64f260b47c21389b7ad08bdcaca292661ae893486875'
PATCH_URL = ('https://raw.githubusercontent.com/flexgrip/nvidia-gpu-enumeration/'
             '1475091ae9e8fb23cc22d565adf932a488d00bcd/nvenc_fix.c')
PATCH_SHA = '13d3b4256f447dae4fb36b2f1f6fc2bb3a4bcc48813e96df149bdbaa63d5d7db'


def ensure_venv(settings):
    if not executable(settings.python) or not (settings.venv / 'pyvenv.cfg').is_file():
        subprocess.run(['python3', '-m', 'venv', settings.venv], check=True)


def setup_python(settings):
    ubuntu_version()
    preflight(settings)
    ubuntu.root_run('apt-get', 'update')
    ubuntu.apt_install('python3', 'python3-venv', 'python3-pip', 'p7zip-full', 'aria2')
    ensure_venv(settings)
    pins = versions(settings.root)
    numpy = numpy_version(settings.python, pins)
    pip = [settings.python, '-m', 'pip', 'install']
    subprocess.run([*pip, '--upgrade', 'pip'], check=True)
    subprocess.run([*pip, '--no-cache-dir', f'numpy=={numpy}',
                    'onnx==' + pins['AJI_ONNX_VERSION'], 'tqdm', 'py7zr'], check=True)
    print(f'Python 虚拟环境配置完成，{settings.venv}')


def ensure_cmake(settings):
    try:
        return cmake_tool(settings.venv)
    except ToolError:
        ensure_venv(settings)
        subprocess.run([settings.python, '-m', 'pip', 'install', '--only-binary=:all:',
                        'cmake==3.31.6'], check=True)
        return cmake_tool(settings.venv)


def stage_ffmpeg(archive):
    # The URL and hash are pinned. Validate every required path and finish
    # extraction before replacing an existing /opt/ffmpeg tree.
    members = text(['tar', '-tJf', archive], timeout=300).splitlines()
    paths = {name.partition('/')[2] for name in members}
    for name in ('bin/ffmpeg', 'bin/ffprobe', 'lib/pkgconfig/libavcodec.pc', 'lib/pkgconfig/libavformat.pc'):
        if name not in paths:
            raise ToolError(f'FFmpeg 压缩包缺少 {name}')
    ubuntu.root_run('mkdir', '-p', FFMPEG.parent)
    stage = Path(ubuntu.root_run('mktemp', '-d', str(FFMPEG.parent / '.aji-ffmpeg.XXXXXXXX'),
                          text=True, stdout=subprocess.PIPE).stdout.strip())
    new, old = stage / 'new', stage / 'previous'
    ubuntu.root_run('mkdir', new)
    ubuntu.root_run('tar', '-xJf', archive, '-C', new, '--strip-components=1', '--no-same-owner')
    ubuntu.root_run('find', new / 'lib/pkgconfig', '-name', '*.pc', '-exec', 'sed', '-i',
             f's|^prefix=.*|prefix={FFMPEG}|', '{}', '+')
    had_previous = FFMPEG.exists() or FFMPEG.is_symlink()
    if had_previous:
        ubuntu.root_run('mv', '-T', FFMPEG, old)
    try:
        ubuntu.root_run('mv', '-T', new, FFMPEG)
    except subprocess.CalledProcessError:
        if had_previous:
            ubuntu.root_run('mv', '-T', old, FFMPEG)
        raise
    if had_previous:
        print(f'旧版 FFmpeg 已移到 {old}，验证完成后清理。')
    ubuntu.install_text(f'{FFMPEG}/lib\n', '/etc/ld.so.conf.d/ffmpeg.conf')
    ubuntu.root_run('ldconfig')
    for tool in ('ffmpeg', 'ffprobe'):
        ubuntu.root_run('ln', '-sfT', FFMPEG / 'bin' / tool, Path('/usr/local/bin') / tool)
    check_ffmpeg(build_environment())
    ubuntu.install_environment_profile('ffmpeg', FFMPEG)
    ubuntu.root_run('rm', '-rf', '--', stage)


def install_ffmpeg(settings):
    ubuntu_version()
    preflight(settings)
    variant = settings.ffmpeg_variant
    if not variant:
        variants = ['n8.1', 'master']
        variant = variants[choose('选择 FFmpeg 版本', variants, auto=settings.auto)]
    pins = versions(settings.root)
    url, sha = ((MASTER_URL, MASTER_SHA) if variant == 'master'
                else (pins['FFMPEG_TAR_N81_URL'], pins['FFMPEG_N81_SHA256']))
    ubuntu.root_run('apt-get', 'update')
    ubuntu.apt_install('build-essential', 'cmake', 'pkg-config', 'git', 'p7zip-full', 'aria2',
                'wget', 'curl', 'ca-certificates', 'tar', 'xz-utils', 'python3', 'python3-venv')
    ensure_cmake(settings)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / 'ffmpeg.tar.xz'
        fetch(url, archive, sha)
        stage_ffmpeg(archive)


def install_nvenc(settings):
    ubuntu_version()
    if not shutil.which('gcc'):
        ubuntu.root_run('apt-get', 'update')
        ubuntu.apt_install('gcc', 'build-essential')
    with tempfile.TemporaryDirectory() as tmp:
        source, target = Path(tmp) / 'nvenc_fix.c', Path(tmp) / 'libnvenc_fix.so'
        try:
            fetch(PATCH_URL, source, PATCH_SHA)
        except (ToolError, subprocess.CalledProcessError):
            fetch('https://ghproxy.net/' + PATCH_URL, source, PATCH_SHA)
        subprocess.run(['gcc', '-shared', '-fPIC', '-O2', '-o', target, source, '-ldl'], check=True)
        ubuntu.root_run('install', '-m', '755', target, NVENC_FIX)
    result = check_nvenc(build_environment(settings.cuda_root))
    if result.error:
        raise ToolError(result.error)
    print('NVENC 检查通过。')
