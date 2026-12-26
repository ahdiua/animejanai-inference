#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
if ! command -v python3 >/dev/null; then
    echo '任务向导需要 Python 3.10+，Ubuntu 可运行 sudo apt-get install python3。' >&2
    exit 1
fi
exec python3 -B "$root/scripts/generate_cmd.py" "$@"
