#!/usr/bin/env python3
"""Source and packaged runtime entry point for the interactive task wizard."""
import argparse
import os
from pathlib import Path

from aji_tools.commands import Layout
from aji_tools.common import main_entry, user_path
from aji_tools.wizard import generate


def main():
    parser = argparse.ArgumentParser(prog='./generate_cmd.sh', description='生成 AnimeJaNai 编码任务，不自动执行。')
    parser.add_argument('videos', nargs='*', type=user_path, help='可选的输入视频路径')
    parser.add_argument('--cuda-root', type=user_path, default=os.environ.get('CUDA_ROOT') or None)
    parser.add_argument('--trt-root', type=user_path, default=os.environ.get('TRT_ROOT') or None)
    parser.add_argument('--trtexec', type=user_path, default=os.environ.get('TRTEXEC_BIN') or None)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    layout = Layout.discover(root, cuda_root=args.cuda_root, trt_root=args.trt_root, trtexec=args.trtexec)
    generate(layout, args.videos)


if __name__ == '__main__':
    raise SystemExit(main_entry(main))
