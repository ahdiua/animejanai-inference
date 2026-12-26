#!/usr/bin/env bash
# The Python CLI owns all menu and deployment logic. Only bootstrap a missing
# interpreter for an explicit install, never for --check or --help.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
if ! command -v python3 >/dev/null; then
    case "$*" in
        '--venv'|'--venv --yes'|'--all --yes'|'--yes --all')
            # shellcheck source=/dev/null
            source /etc/os-release
            if [[ "$ID" != ubuntu || ! "$VERSION_ID" =~ ^(22|24)\.04$ || $(uname -m) != x86_64 ]]; then
                echo '请先安装 Python 3.10+。' >&2
                exit 1
            fi
            elevate=()
            if (( EUID != 0 )); then elevate=(sudo); fi
            "${elevate[@]}" apt-get update
            "${elevate[@]}" apt-get install -y --no-install-recommends python3
            ;;
        *) echo '部署工具需要 Python 3.10+，Ubuntu 可先运行 ./deploy.sh --venv。' >&2; exit 1 ;;
    esac
fi
exec python3 -B "$root/scripts/deploy.py" "$@"
