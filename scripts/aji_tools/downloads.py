"""Fetch dependency archives over HTTPS into private temporary directories."""
from __future__ import annotations

import re
import shutil
import subprocess

from .assets import matches
from .common import ToolError


def fetch(url, destination, expected=None):
    if not url.startswith('https://') or (expected is not None and not re.fullmatch('[0-9a-f]{64}', expected)):
        raise ToolError('下载地址或 SHA-256 无效。')
    if shutil.which('curl'):
        command = ['curl', '--fail', '--location', '--proto', '=https', '--proto-redir', '=https',
                   '--connect-timeout', '20', '--max-time', '1800', '--retry', '2',
                   '--output', destination, url]
    elif shutil.which('wget'):
        command = ['wget', '--https-only', '--timeout=30', '--tries=3', '-O', destination, '--', url]
    else:
        raise ToolError('下载依赖需要 curl 或 wget。')
    print(f'正在下载 {url}', flush=True)
    subprocess.run(command, check=True)
    if not destination.is_file() or not destination.stat().st_size:
        raise ToolError(f'下载文件为空，{url}')
    if expected and not matches(destination, expected):
        raise ToolError(f'SHA256 不匹配，{url}')
