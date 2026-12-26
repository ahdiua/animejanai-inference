#!/usr/bin/env python3
"""Deployment CLI and interactive menu. See aji_tools for individual operations."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys

from aji_tools import build, environment, install, ubuntu, wizard
from aji_tools.commands import Layout
from aji_tools.common import ToolError, ask, check_nvenc, main_entry, user_path
from aji_tools.migrate import migrate


ROOT = Path(__file__).resolve().parents[1]


def one_click(settings):
    if not sys.stdin.isatty() and not settings.auto:
        raise ToolError('--all 非交互执行需要 --yes。')
    environment.ubuntu_version()
    environment.preflight(settings)
    ubuntu.update_repo(settings)
    ubuntu.install_cuda(settings)
    install.install_ffmpeg(settings)
    status = check_nvenc(environment.build_environment(settings.cuda_root))
    if status.needs_patch and status.error:
        install.install_nvenc(settings)
    elif status.error:
        print('NVENC 未检测到容器枚举故障，跳过补丁，可使用 CPU 编码器。')
    install.setup_python(settings)
    build.build_project(settings)
    print('安装及编译完成。使用 ./deploy.sh --models 获取模型，或用 --test 测试编码。')


def generate(settings):
    layout = Layout.discover(settings.root, cuda_root=settings.cuda_root,
                             trt_root=settings.trt_root, trtexec=settings.trtexec)
    wizard.generate(layout)


def migrate_models(settings):
    migrate(settings.models, settings.store.rows(), auto=settings.auto)
    return 0


# The same table drives flags, help text, menu numbers and dispatch.
ACTIONS = [
    (('--check', '-c'), '全面环境自检与诊断（只读）', environment.diagnose),
    (('--all', '--install-all'), '一键安装与编译', one_click),
    (('--repo',), '备份并更新 NVIDIA 官方源', ubuntu.update_repo),
    (('--cuda',), '安装 CUDA Toolkit 13.x 和 TensorRT 11.x', ubuntu.install_cuda),
    (('--ffmpeg',), '安装编译工具和 BtbN FFmpeg Shared', install.install_ffmpeg),
    (('--nvenc-fix', '--fix'), '安装并检查 NVENC 枚举补丁', install.install_nvenc),
    (('--venv',), '配置模型工具的 Python 虚拟环境', install.setup_python),
    (('--build',), '编译 AnimeJaNai-Inference', build.build_project),
    (('--models', '--engine'), '下载超分或插帧模型、导入自定义 ONNX', lambda s: s.store.select(s.auto)),
    (('--test',), '截取 1 分钟片段并测试编码', build.run_test_clip),
    (('--clean-cuda', '--purge-cuda'), '清理旧版 CUDA 10/11/12', lambda _: ubuntu.purge_old_cuda()),
    (('--gen', '--run', '--generate', '--wizard'), '交互式任务生成器（不自动执行）', generate),
    (('--migrate',), '迁移短名称模型并清理旧 Engine', migrate_models),
]


def menu(settings):
    while True:
        print(f'\nAnimeJaNai 环境管理   {settings.root}')
        for idx, (flags, label, _) in enumerate(ACTIONS, 1):
            print(f'  {idx:2}) {label}  {flags[0]}')
        print('   0) 退出')
        choice = ask('选择操作 ')
        if choice == '0':
            return
        if choice not in {str(i) for i in range(1, len(ACTIONS) + 1)}:
            print('无效选项，请重新输入。')
            continue
        try:
            ACTIONS[int(choice) - 1][2](settings)
        except (ToolError, OSError, subprocess.SubprocessError) as error:
            print(f'[错误] {error}', file=sys.stderr)
        ask('按回车返回主菜单 ')


def parse(argv):
    parser = argparse.ArgumentParser(prog='./deploy.sh', allow_abbrev=False,
                                     description='AnimeJaNai 部署工具，不指定操作时打开交互菜单。')
    group = parser.add_mutually_exclusive_group()
    for flags, label, action in ACTIONS:
        group.add_argument(*flags, action='store_const', dest='action', const=action, help=label)
    parser.add_argument('--project-root', type=user_path, default=os.environ.get('PROJECT_ROOT') or ROOT,
                        help='源码目录，默认为脚本所在的项目')
    parser.add_argument('--cuda-root', type=user_path, default=os.environ.get('CUDA_ROOT') or None,
                        help='CUDA Toolkit 13.x 根目录')
    parser.add_argument('--trt-root', type=user_path, default=os.environ.get('TRT_ROOT') or None,
                        help='TensorRT 11 根目录')
    parser.add_argument('--trtexec', type=user_path, default=os.environ.get('TRTEXEC_BIN') or None,
                        help='配套 trtexec 的路径')
    parser.add_argument('--cuda-version', default=os.environ.get('CUDA_VERSION') or None,
                        help='要安装的 CUDA 版本，如 13.5')
    parser.add_argument('--ffmpeg-variant', choices=['n8.1', 'master'],
                        default=os.environ.get('FFMPEG_VARIANT') or None, help='选择固定的 FFmpeg 构建')
    parser.add_argument('--yes', action='store_true', default=os.environ.get('ASSUME_DEFAULTS') == '1',
                        help='接受已有默认值，用于非交互部署')
    if argv and argv[0] in ('check', 'all'):
        argv = ['--' + argv[0], *argv[1:]]
    args = parser.parse_args(argv)
    if args.action in (one_click, ubuntu.install_cuda) and args.cuda_version and not re.fullmatch(r'13[.][0-9]{1,2}', args.cuda_version):
        parser.error('CUDA 版本必须为 13.x。')
    if args.yes and not args.action:
        parser.error('--yes 需要指定操作。')
    if '--engine' in argv:
        print('--engine 已废弃，改为下载模型。Engine 在首次使用时自动构建。', file=sys.stderr)
    project = args.project_root / 'CMakeLists.txt'
    if not project.is_file() or 'animejanai' not in project.read_text().lower():
        raise ToolError('未找到项目，请通过 --project-root 指定 fork 的源码目录。')
    settings = environment.Settings(
        root=args.project_root, models=Path.home() / 'models', cuda_root=args.cuda_root,
        trt_root=args.trt_root, trtexec=args.trtexec, cuda_version=args.cuda_version,
        ffmpeg_variant=args.ffmpeg_variant, auto=args.yes,
    )
    return args.action or menu, settings


def main():
    action, settings = parse(sys.argv[1:])
    return action(settings)


if __name__ == '__main__':
    raise SystemExit(main_entry(main))
