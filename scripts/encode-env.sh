# shellcheck shell=bash
# Path handling for generated scripts. Works with set -u and unset variables.

# 移除空路径项及重复项，避免当前目录意外进入动态库搜索路径。
prepend_path() {
    local name="$1" first="$2" item result="" rest
    rest="$first:${!name-}"
    while [ -n "$rest" ]; do
        item=${rest%%:*}
        if [[ "$rest" == *:* ]]; then rest=${rest#*:}; else rest=""; fi
        [ -n "$item" ] || continue
        case ":$result:" in *":$item:"*) continue ;; esac
        result+="${result:+:}$item"
    done
    printf -v "$name" '%s' "$result"
    export "${name?}"
}
