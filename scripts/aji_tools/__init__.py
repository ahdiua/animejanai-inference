"""Shared source installation and offline encoding tools."""
import sys

if sys.version_info < (3, 10):
    raise SystemExit('AnimeJaNai 部署工具与任务向导需要 Python 3.10 或更高版本。')
