"""Migrate legacy model names without losing an unverified copy."""
from __future__ import annotations

import re
import shutil

from .assets import digest, matches
from .common import confirm


LEGACY_NAMES = ('performance.onnx', 'balanced.onnx', 'performance_sharp1.onnx',
                'balanced_sharp1.onnx', 'sd_compact.onnx', 'realesrgan_anime6b.onnx')


def engine_files(models):
    for directory in (models, models / 'rife'):
        if not directory.is_dir() or directory.is_symlink():
            continue
        for path in sorted(directory.iterdir()):
            if path.is_symlink() or re.search(r'[.]trt-.*[.]gpu-.*[.]engine(?:[.]|$)', path.name):
                continue
            if path.is_dir() and path.name.startswith('.aji-engine.'):
                yield path
            if path.is_file() and path.name.endswith(('.engine', '.engine.label', '.engine.onnxinfo',
                                                      '.engine.build.log', '.timing.cache')):
                yield path


def report_legacy(models):
    short = sum((models / name).is_file() for name in LEGACY_NAMES)
    engines = len(list(engine_files(models)))
    if short or engines:
        print(f'发现 {short} 个短名称模型和 {engines} 个手工 Engine 相关文件。'
              '请运行 ./deploy.sh --migrate 检查。')


def unchanged(path, expected):
    # A symlink may resolve through the very name being removed.
    return not path.is_symlink() and matches(path, expected)


def identity(path):
    stat = path.lstat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def show_files(paths):
    total = 0
    for path in paths:
        size = path.stat().st_size
        if path.is_dir():
            size = sum(f.stat().st_size for f in path.rglob('*') if not f.is_symlink() and f.is_file())
        total += size
        print(f'  {size / (1 << 20):8.2f} MiB  {path}')
    print(f'  合计 {total / (1 << 20):.2f} MiB')


def remove_models(candidates, question, *, auto):
    if not candidates:
        return
    show_files(candidates)
    if not confirm(question, auto=auto):
        return
    for path, (sha, target) in candidates.items():
        if not unchanged(path, sha) or (target is not None and not unchanged(target, sha)):
            print(f'{path} 或目标文件已变化，跳过删除。')
            continue
        path.unlink()


def migrate(models, rows, *, auto=False):
    if not models.is_dir():
        print('模型目录不存在，无需迁移。')
        return
    by_sha = {row.sha: models / row.file for row in rows if row.kind == 'onnx'}
    duplicates, unknown = {}, {}
    for name in LEGACY_NAMES:
        path = models / name
        if path.is_symlink():
            print(f'{path} 是软链接，保留原样。')
            continue
        if not path.is_file():
            continue
        sha = digest(path)
        target = by_sha.get(sha)
        if target is None:
            unknown[path] = (sha, None)
        elif path == target:
            continue
        elif target.exists() or target.is_symlink():
            if unchanged(target, sha):
                print(f'{path} 与 {target} 校验一致。')
                duplicates[path] = (sha, target)
            else:
                print(f'{target} 校验失败或为软链接，保留 {path}。')
        elif confirm(f'将 {name} 改名为 {target.name}？', default=True, auto=auto):
            if not unchanged(path, sha):
                print(f'{path} 已变化，跳过改名。')
                continue
            # A concurrent creator of the destination must never be overwritten.
            try:
                target.hardlink_to(path)
            except FileExistsError:
                print(f'{target} 已出现，保留 {path}。')
                continue
            if path.samefile(target) and unchanged(target, sha):
                path.unlink()
                print(f'已改名为 {target.name}。')

    remove_models(duplicates, '仅删除已验证的重复文件？', auto=auto)
    remove_models(unknown, '这些模型无法识别，可能没有其他副本，确认删除？', auto=auto)

    engines = {path: identity(path) for path in engine_files(models)}
    if engines:
        show_files(engines)
        print('首次运行时后端可能清理手工 Engine，如需保留请先移出模型目录。')
        if confirm('删除这些手工 Engine 及附属文件？', auto=auto):
            for path, original in engines.items():
                if not path.exists() or path.is_symlink() or identity(path) != original:
                    print(f'{path} 已变化，跳过删除。')
                    continue
                if path.is_dir() and path.name.startswith('.aji-engine.'):
                    shutil.rmtree(path)
                elif path.is_file():
                    path.unlink()
    missing = sum(not matches(models / row.file, row.sha) for row in rows)
    if missing:
        print(f'{missing} 个内置模型缺失或校验失败，可运行 ./deploy.sh --models 下载。')
    else:
        print('内置方案所需模型齐全。')
