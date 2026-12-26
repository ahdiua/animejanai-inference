"""Ubuntu package operations. Every privileged command passes through root_run."""
from __future__ import annotations

import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile

from .common import ToolError, ask, choose, confirm, text
from .downloads import fetch
from .environment import build_environment, cuda_toolkit, gpu_driver, tensorrt, ubuntu_version, versions


def root_run(*args, **kwargs):
    command = list(args)
    if os.geteuid() != 0:
        if not shutil.which('sudo'):
            raise ToolError('需要 root 权限，未找到 sudo。')
        command.insert(0, 'sudo')
    return subprocess.run(command, check=True, **kwargs)


def apt_install(*packages):
    root_run('apt-get', 'install', '-y', '--no-install-recommends', *packages)


def install_text(content, target):
    with tempfile.TemporaryDirectory() as temp:
        source = Path(temp) / 'setting'
        source.write_text(content)
        root_run('install', '-m', '644', source, target)


def update_repo(settings):
    version = ubuntu_version()
    gpu_driver()
    if version == '24.04':
        pins = versions(settings.root)
        url, sha = pins['AJI_KEYRING_2404_URL'], pins['AJI_KEYRING_2404_SHA256']
    else:
        url = ('https://developer.download.nvidia.com/compute/cuda/repos/'
               'ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb')
        sha = 'd93190d50b98ad4699ff40f4f7af50f16a76dac3bb8da1eaaf366d47898ff8df'

    pin = Path('/etc/apt/preferences.d/aji-exclude-nsight')
    release = version.replace('.', '')
    managed = (Path(f'/etc/apt/sources.list.d/cuda-ubuntu{release}-x86_64.list'),
               Path('/etc/apt/preferences.d/cuda-repository-pin-600'),
               Path('/usr/share/keyrings/cuda-archive-keyring.gpg'), pin)
    with tempfile.TemporaryDirectory() as temp:
        deb = Path(temp) / 'cuda-keyring.deb'
        fetch(url, deb, sha)
        existing = [path for path in managed if path.exists() or path.is_symlink()]
        if existing:
            backup = root_run('mktemp', '-d', '/var/backups/aji-cuda-repo.XXXXXXXX',
                              stdout=subprocess.PIPE, text=True).stdout.strip()
            root_run('cp', '-a', '--parents', '--', *existing, backup)
            print(f'原有仓库配置已备份到 {backup}，可按原路径恢复。')
        root_run('dpkg', '--force-confmiss', '--force-confold', '-i', deb)
    install_text('Package: nsight-compute* nsight-systems*\n'
                 'Pin: origin developer.download.nvidia.com\nPin-Priority: -1\n', pin)
    root_run('apt-get', 'update')


# Only remove exact lines emitted by previous versions of this installer.
LEGACY_EXPORTS = {
    'cuda': {'export CUDA_HOME=/usr/local/cuda', 'export PATH=/usr/local/cuda/bin:$PATH',
             'export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH'},
    'ffmpeg': {'export PKG_CONFIG_PATH="/opt/ffmpeg/lib/pkgconfig:${PKG_CONFIG_PATH:-}"',
               'export LD_LIBRARY_PATH="/opt/ffmpeg/lib:${LD_LIBRARY_PATH:-}"',
               'export PATH="/opt/ffmpeg/bin:$PATH"'},
}


def install_environment_profile(component, directory, bashrc=None):
    profile = Path('/etc/profile.d') / f'{component}.sh'
    bashrc = bashrc or Path.home() / '.bashrc'
    paths = {'PATH': directory / 'bin'}
    lines = []
    if component == 'cuda':
        lines.append(f'export CUDA_HOME={shlex.quote(str(directory))}')
        paths['LD_LIBRARY_PATH'] = directory / 'lib64'
    else:
        paths['LD_LIBRARY_PATH'] = directory / 'lib'
        paths['PKG_CONFIG_PATH'] = directory / 'lib/pkgconfig'
    for name, path in paths.items():
        lines.append(f'export {name}={shlex.quote(str(path))}"${{{name}:+:${name}}}"')
    # /etc/profile.d is also read by POSIX shells, so avoid Bash arrays here.
    lines.append('''while :; do
    case "$LD_LIBRARY_PATH" in
        :*) LD_LIBRARY_PATH=${LD_LIBRARY_PATH#:} ;;
        *:) LD_LIBRARY_PATH=${LD_LIBRARY_PATH%:} ;;
        *::*) LD_LIBRARY_PATH=${LD_LIBRARY_PATH%%::*}:${LD_LIBRARY_PATH#*::} ;;
        *) break ;;
    esac
done
export LD_LIBRARY_PATH
''')
    install_text('\n'.join(lines), profile)
    previous = bashrc.read_text() if bashrc.exists() else ''
    updated = [line for line in previous.splitlines() if line not in LEGACY_EXPORTS[component]]
    include = f'[ ! -r {profile} ] || . {profile}'
    if include not in updated:
        updated.append(include)
    content = '\n'.join(updated) + '\n'
    if content != previous:
        bashrc.write_text(content)


def old_cuda_packages():
    listing = text(['dpkg-query', '-W', '-f=${binary:Package}\\t${Version}\\t${db:Status-Abbrev}\\n'])
    old = []
    for line in listing.splitlines():
        name, version, status = line.split()[:3]
        package = name.split(':')[0]
        if not status.startswith('ii') or not re.match(
                r'^(cuda($|-)|libcu|libnccl|libnvinfer|libnvonnxparsers|python3-libnvinfer|tensorrt($|-)|nsight-)',
                package):
            continue
        if re.search(r'-(10|11|12)(-|$)', package) or re.search(r'[+]cuda(10|11|12)([.~-]|$)', version):
            old.append(name)
    return old


def purge_old_cuda():
    packages = old_cuda_packages()
    if packages:
        print('清理旧版 CUDA 软件包', *packages)
        root_run('apt-get', 'purge', '-y', *packages)
    for path in Path('/usr/local').glob('cuda-*'):
        if path.is_dir() and not path.is_symlink() and re.fullmatch(r'cuda-1[012][.]\d+', path.name):
            print(f'清理旧版 CUDA 目录 {path}')
            root_run('rm', '-rf', '--', path)


def cuda_version(settings):
    version = settings.cuda_version
    if not version:
        names = text(['apt-cache', 'pkgnames']).splitlines()
        available = sorted({int(name.rsplit('-', 1)[-1]) for name in names
                            if re.fullmatch('cuda-nvcc-13-[0-9]+', name)}, reverse=True)
        if not available:
            raise ToolError('APT 中没有 CUDA 13.x，请先配置 NVIDIA 官方源。')
        choices = [f'13.{minor}' for minor in available]
        index = choose('选择 CUDA 版本', [*choices, '手动输入版本'], auto=settings.auto)
        version = choices[index] if index < len(choices) else ask('请输入 CUDA 13.x 版本 ')
    if not re.fullmatch(r'13[.][0-9]{1,2}', version):
        raise ToolError('CUDA 版本必须为 13.x。')
    return version


def trt_packages():
    def candidates(name):
        rows = text(['apt-cache', 'madison', name]).splitlines()
        return {row.split('|')[1].strip() for row in rows if '|' in row}

    common = candidates('tensorrt') & candidates('tensorrt-dev')
    compatible = [version for version in common if version.startswith('11.')
                  and ('+cuda' not in version or '+cuda13.' in version)]
    if not compatible:
        raise ToolError('APT 中没有配套的 TensorRT 11 和 tensorrt-dev。')
    version = max(compatible, key=lambda v: tuple(map(int, re.findall('[0-9]+', v))))
    return f'tensorrt={version}', f'tensorrt-dev={version}'


def install_cuda(settings):
    ubuntu_version()
    if gpu_driver() < 580:
        raise ToolError('CUDA 13.x 自动安装要求 NVIDIA 驱动 580+。')
    version = cuda_version(settings)
    suffix = version.replace('.', '-')
    root_run('apt-get', 'update')
    packages = trt_packages()
    if any(Path('/usr/local').glob('cuda-[0-9]*')) and confirm(
            '是否清理旧版 CUDA 10/11/12？', auto=settings.auto):
        purge_old_cuda()
    apt_install(*packages, f'cuda-nvcc-{suffix}', f'cuda-cudart-dev-{suffix}',
                f'cuda-driver-dev-{suffix}')
    settings.cuda_root = Path(f'/usr/local/cuda-{version}')
    settings.trt_root = Path('/usr')
    cuda_toolkit(settings.cuda_root)
    trt = tensorrt(settings.trt_root, settings.trtexec, build_environment(settings.cuda_root))
    settings.trtexec = trt.trtexec
    install_environment_profile('cuda', settings.cuda_root)
