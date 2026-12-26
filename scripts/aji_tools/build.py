"""Build the source installation and run its optional one-minute video test."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile
import time

from .commands import Clip, Layout, Options, clip_command, encoder_options
from .common import ToolError, ask, check_nvenc, confirm, user_path
from .environment import (build_environment, check_build_outputs, cmake_tool, cuda_toolkit,
                          tensorrt)


def build_project(settings):
    cmake = cmake_tool(settings.venv)
    nvcc = cuda_toolkit(settings.cuda_root)
    cuda = nvcc.parent.parent
    trt = tensorrt(settings.trt_root, settings.trtexec, build_environment(cuda))
    env = build_environment(cuda, trt)
    build = settings.root / 'build'
    subprocess.run([cmake, '-B', build, '-S', settings.root, f'-DAJI_TRT_ROOT={trt.root}',
                    f'-DAJI_TRT_INCLUDE={trt.include}', f'-DAJI_TRT_LIB={trt.lib}',
                    f'-DCMAKE_CUDA_COMPILER={nvcc}', '-DCMAKE_CUDA_ARCHITECTURES=native',
                    '-DCMAKE_BUILD_TYPE=Release'], env=env, check=True)
    jobs = os.environ.get('CMAKE_BUILD_PARALLEL_LEVEL') or str(len(os.sched_getaffinity(0)))
    subprocess.run([cmake, '--build', build, '--parallel', jobs], env=env, check=True)
    check_build_outputs(build)


def test_source(settings):
    sample = settings.root / 'example.mkv'
    if sample.is_file():
        return sample
    for path in sorted(settings.root.glob('*.mkv')):
        if path.is_file() and not path.name.startswith('test_clip'):
            if confirm(f'使用 {path} 作为测试源？', default=True, auto=settings.auto):
                return path
            break
    source = user_path(ask('输入测试视频路径 ', auto=settings.auto))
    if not source.is_file():
        raise ToolError(f'视频不存在，{source}')
    return source


def run_test_clip(settings):
    source = test_source(settings)
    trt = tensorrt(settings.trt_root, settings.trtexec, build_environment(settings.cuda_root))
    layout = Layout.discover(settings.root, cuda_root=settings.cuda_root,
                             trt_root=trt.root, trtexec=trt.trtexec)
    tool = layout.profile_tool()
    video = tool.probe(source)
    profile = tool.snapshot(1003)
    tool.check(profile, [video])
    work = Path(tempfile.mkdtemp(prefix='deploy-test.', dir=settings.root / 'build'))
    clip, output = work / 'input.mkv', work / 'upscaled.mkv'
    print(f'测试文件目录为 {work}')
    env = layout.environment()
    status = check_nvenc(env)
    if status.error:
        print(f'{status.error}\nNVENC 不可用，使用 libx265。')
    options = Options(codec='libx265' if status.error else 'hevc_nvenc', quality=None,
                      decoder='auto', pixel_format='yuv420p10', overwrite=True,
                      audio=True, subtitles=True, clip=Clip('00:00:30', '60'))
    subprocess.run([*clip_command(video, options), clip], check=True, env=env, cwd=work)
    tool.check(profile, [tool.probe(clip)])
    if status.preload:
        env['LD_PRELOAD'] = f"{status.preload} {env.get('LD_PRELOAD', '')}".strip()
    command = [layout.encoder, '--input', clip]
    for args in encoder_options(layout, profile.slot, layout.conf, output, options):
        command.extend(map(str, args))
    start = time.monotonic()
    subprocess.run(command, check=True, env=env, cwd=work)
    if not output.is_file() or not output.stat().st_size:
        raise ToolError(f'测试没有生成有效输出，{output}')
    result = tool.probe(output)
    print(f'超分测试完成，耗时 {time.monotonic()-start:.1f} 秒，'
          f'{result.width}×{result.height}，输出 {output}')
