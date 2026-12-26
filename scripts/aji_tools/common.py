"""Standard-library helpers shared by deployment and the runtime wizard."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
import sys


class ToolError(RuntimeError):
    """An actionable error for the command line, without a Python traceback."""


def text(command, *, env=None, stdin=None, timeout=60):
    """Capture one command without a shell. Keep diagnostics on failure."""
    result = subprocess.run(command, text=True, capture_output=True, input=stdin,
                            env=env, timeout=timeout)
    if result.returncode:
        reason = result.stderr.strip() or result.stdout.strip() or f'退出码 {result.returncode}'
        raise ToolError(f'{command[0]} 执行失败，{reason}')
    return result.stdout.strip()


def main_entry(main):
    try:
        return main() or 0
    except (EOFError, KeyboardInterrupt):
        print('\n已取消当前操作。', file=sys.stderr)
        return 130
    except (ToolError, OSError, subprocess.SubprocessError) as error:
        print(f'[错误] {error}', file=sys.stderr)
        return 1


def ask(prompt, default=None, *, auto=False):
    if auto:
        if default is None:
            raise ToolError(f'非交互模式需要明确输入，{prompt}')
        return default
    value = input(prompt).strip()
    return value or (default if default is not None else '')


def confirm(prompt, *, default=False, auto=False):
    label = '[Y/n]' if default else '[y/N]'
    while True:
        value = ask(f'{prompt} {label} ', 'y' if default else 'n', auto=auto).lower()
        if value in ('y', 'yes', 'n', 'no'):
            return value.startswith('y')
        print('请输入 y 或 n。')


def index_of(value, size):
    if not (value.isascii() and value.isdigit() and len(value) <= 6 and 1 <= int(value) <= size):
        raise ToolError(f'请输入 1 到 {size} 之间的编号。')
    return int(value) - 1


def choose(prompt, choices, default=1, *, auto=False):
    for i, choice in enumerate(choices, 1):
        print(f'  {i:2}) {choice}')
    while True:
        answer = ask(f'{prompt}（默认 {default}） ', str(default), auto=auto)
        try:
            return index_of(answer, len(choices))
        except ToolError as error:
            print(error)


def user_path(value):
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        value = value[1:-1]
    if not value:
        raise ToolError('路径不能为空。')
    return Path(value).expanduser().resolve()


def with_paths(env=None, **paths):
    """Prepend directories without duplicates or empty loader search entries."""
    result = dict(os.environ if env is None else env)
    for name, additions in paths.items():
        entries = [str(p) for p in additions] + result.get(name, '').split(os.pathsep)
        result[name] = os.pathsep.join(dict.fromkeys(filter(None, entries)))
    return result


def cuda_driver_paths():
    # On WSL, /usr/lib can contain the native Linux libcuda stub. The GPU is
    # exposed by the Windows host through the WSL driver instead.
    directory = Path('/usr/lib/wsl/lib')
    if 'microsoft' in os.uname().release.lower() and (directory / 'libcuda.so.1').is_file():
        return (directory,)
    return ()


def executable(path):
    return path.is_file() and os.access(path, os.X_OK)


def find_trtexec(root=None, explicit=None):
    if explicit:
        if not executable(explicit):
            raise ToolError(f'trtexec 无法执行，{explicit}')
        return explicit.resolve()
    for prefix in ([root] if root else [Path('/usr'), Path.home() / 'sdk/tensorrt/usr']):
        candidates = [prefix / 'src/tensorrt/bin/trtexec', prefix / 'bin/trtexec']
        if prefix.name == 'usr':
            candidates.append(prefix.parent / 'bin/trtexec')
        for tool in candidates:
            if executable(tool):
                return tool.resolve()
    tool = shutil.which('trtexec')
    if tool:
        return Path(tool).resolve()
    raise ToolError('找不到 trtexec，请安装 TensorRT 或传入 --trtexec 绝对路径。')


NVENC_FIX = Path('/opt/libnvenc_fix.so')


@dataclass(frozen=True)
class NvencStatus:
    error: str = ''
    needs_patch: bool = False
    preload: Path | None = None


def check_nvenc(env, codec='hevc_nvenc', patch=NVENC_FIX):
    command = ['ffmpeg', '-nostdin', '-v', 'error', '-f', 'lavfi', '-i',
               'nullsrc=s=256x256:d=0.1', '-c:v', codec, '-f', 'null', '-']
    try:
        text(command, env=env)
        return NvencStatus()
    except ToolError as error:
        message = str(error)
    if not any(token in message.lower() for token in ('unsupported device', 'no capable devices')):
        return NvencStatus(error=message)
    if patch.is_file():
        preload = f"{patch} {env.get('LD_PRELOAD', '')}".strip()
        try:
            text(command, env={**env, 'LD_PRELOAD': preload})
            return NvencStatus(needs_patch=True, preload=patch)
        except ToolError as error:
            message = str(error)
    return NvencStatus(error=message, needs_patch=True)
