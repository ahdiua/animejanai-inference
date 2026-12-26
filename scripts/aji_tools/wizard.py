"""Eight-step interactive wizard. Dialogs never execute the generated jobs."""
from __future__ import annotations

import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess

from .commands import Clip, Options, check_outputs, default_output, write_batch
from .common import NVENC_FIX, ToolError, ask, check_nvenc, choose, confirm, index_of, text, user_path


SLOTS = {
    1001: 'Quality', 1002: 'Balanced', 1003: 'Performance',
    2001: 'Sharp Balanced', 2002: 'Sharp Performance', 2003: 'SD Compact',
    2004: 'RealESRGAN AnimeVideo-v3 (4x)', 2005: 'APISR 2x RRDB GAN',
    2006: 'Real-ESRGAN x4plus Anime 6B (4x)', 2025: '仅 RIFE v4.25 2x',
    2026: '仅 RIFE v4.26 2x', 3025: 'Performance + RIFE v4.25 2x',
    3026: 'Performance + RIFE v4.26 2x',
}
EXTENSIONS = {'.mkv', '.mp4', '.mov', '.flv', '.ts', '.webm'}


def discover_videos(root):
    home = Path.home()
    directories = [Path.cwd(), root, home, Path('/root'), home / 'videos', home / 'autodl-tmp',
                   Path('/root/autodl-tmp'), Path('/root/autodl-fs')]
    found = set()
    for directory in dict.fromkeys(directories):
        count = 0
        for current, dirs, files in os.walk(directory, followlinks=True):
            if Path(current) != directory:
                dirs.clear()
            for name in sorted(files):
                if Path(name).suffix.lower() not in EXTENSIONS:
                    continue
                if name.startswith(('test_clip', 'temp_clip')) or '_upscaled' in name or '_aji' in name:
                    continue
                path = Path(current) / name
                if path.is_file():
                    found.add(path.resolve())
                    count += 1
                if count >= 30:
                    break
            if count >= 30:
                break
    return sorted(found)


def select_input(root):
    found = discover_videos(root)
    if found:
        for i, path in enumerate(found, 1):
            print(f'  {i}) {path}')
        print(f'  a) 全选\n  {len(found)+1}) 手动输入路径（可添加多个）')
        while True:
            answer = ask('选择编号（空格或逗号分隔，默认 1） ', '1')
            if answer.lower() == 'a':
                return found
            if answer == str(len(found) + 1):
                break
            try:
                indices = [index_of(v, len(found)) for v in answer.replace(',', ' ').split()]
                if indices:
                    return [found[i] for i in dict.fromkeys(indices)]
            except ToolError as error:
                print(error)
    result = []
    while True:
        value = ask('输入视频路径（每行一个，添加完毕后回车） ')
        if not value and result:
            return result
        if value:
            path = user_path(value)
            if path.is_file():
                if path not in result:
                    result.append(path)
                continue
        print('没有找到文件，请重新输入。')


def select_rife(tool, profile, upscale):
    models = tool.rife_models()
    if not models:
        raise ToolError(f'未在 {tool.models / "rife"} 找到可用的 RIFE 模型，请先下载。')
    names = [m.name for m in models]
    default = names.index('rife_v4.26') + 1 if 'rife_v4.26' in names else 1
    model = models[choose('选择 RIFE 模型', names, default)]
    factor = [(2, 1), (5, 2), (4, 1)][choose('插帧倍率', ['2x', '5/2x', '4x'])]
    before = not upscale or choose('处理顺序', ['先插帧、再超分', '先超分、再插帧']) == 0
    while True:
        threshold = ask('转场检测阈值（默认 0.150） ', '0.150')
        if re.fullmatch(r'[0-9]*[.]?[0-9]+', threshold):
            break
        print('请输入非负数字，如 0.150。')
    profile.add_rife(model, factor, before, threshold)


def select_profile(tool, videos):
    labels = [f'{name}（Slot {slot}）' for slot, name in SLOTS.items()]
    while True:
        selection = choose('选择处理方案', [*labels, '自定义模型', '仅自定义插帧'], 3)
        if selection < len(labels):
            slot = list(SLOTS)[selection]
            profile = tool.snapshot(slot)
            depth = 2 if slot in (2004, 2006) else None
            break
        profile = tool.snapshot(0)
        profile.settings['chain_1_max_fps'] = '61'
        depth = None
        if selection == len(labels):
            names = tool.custom_models()
            if not names:
                print('没有方案以外的 ONNX 模型，可通过 ./deploy.sh --models 导入。')
                continue
            name = names[choose('选择自定义模型', names)]
            profile.settings['profile_name'] = 'Custom ' + name
            profile.settings['chain_1_model_1_name'] = name
            if any(token in name.lower() for token in ('4x', 'anime6b', 'animevideov3')):
                depth = 2
        else:
            profile.settings['profile_name'] = 'Custom RIFE only'
            select_rife(tool, profile, False)
        break

    chains = tool.check(profile, videos)
    print('\n[步骤 3/8] RIFE 插帧设置')
    if any(chain.rife for chain in chains):
        print('所选方案已配置插帧。')
    elif confirm('是否叠加 RIFE 插帧？'):
        select_rife(tool, profile, True)
        chains = tool.check(profile, videos)
    for i, chain in enumerate(chains, 1):
        parts = ['超分或缩放'] if chain.upscale else []
        if chain.rife:
            parts.append(f'{chain.rife} {chain.num}/{chain.den}x')
        print(f'  [{i}] Slot {profile.slot} / Chain {chain.index}   {" + ".join(parts)}')
    if depth:
        print('4x 模型已设置 --pipeline-depth 2 以降低显存占用，可在输出设置中指定最终高度。')
    return profile, chains, depth


def select_clip():
    if choose('压制范围', ['整片完整处理', '截取片段测试']) == 0:
        return None
    start = ask('开始时间（如 00:00:30，默认 00:01:00） ', '00:01:00')
    duration = ask('持续时长（秒，默认 60） ', '60')
    if not re.fullmatch(r'[0-9]+(?:[.][0-9]+)?', duration) or float(duration) <= 0:
        raise ToolError('片段时长必须是正数。')
    return Clip(start, duration)


def select_outputs(videos, chains, clip):
    directory = None
    if len(videos) > 1:
        value = ask('统一输出文件夹（留空时，输出到各输入视频所在文件夹） ')
        if value:
            directory = user_path(value)
            if directory.exists() and not directory.is_dir():
                raise ToolError(f'输出位置不是文件夹，{directory}')
    outputs = [default_output(v, ch, clip, directory)
               for v, ch in zip(videos, chains, strict=True)]
    if len(videos) == 1:
        value = ask(f'默认输出 {outputs[0]}\n回车确认，或直接输入新路径 ')
        if value:
            outputs = [user_path(value)]
    check_outputs(videos, outputs)
    for path in outputs:
        print(f'  输出到 {path}')
    if directory:
        directory.mkdir(parents=True, exist_ok=True)
    return outputs, confirm('若输出文件已存在，是否自动覆盖？', default=True)


def nvenc_split(root):
    if shutil.which('nvidia-smi'):
        try:
            result = text(['nvidia-smi', '--query-gpu=name,compute_cap',
                           '--format=csv,noheader,nounits'], timeout=10)
            if result:
                name, _, cap = result.splitlines()[0].rpartition(',')
                if cap.strip().startswith(('10.', '12.')) or re.search('Blackwell|RTX *50[0-9]{2}', name):
                    return 3
                if cap.strip():
                    return 2
        except (OSError, ToolError, subprocess.TimeoutExpired):
            pass
    for sm in (100, 120):
        if any((root / 'lib').glob(f'libnvinfer_builder_resource_sm{sm}.so*')):
            return 3
    return 2


def select_encoder(root):
    codecs = ['hevc_nvenc', 'av1_nvenc', 'h264_nvenc', 'libx265', 'libx264', 'ffv1']
    codec = codecs[choose('选择编码器', codecs)]
    if codec.endswith('_nvenc'):
        split = '' if codec == 'h264_nvenc' else f' -split_encode_mode {nvenc_split(root)}'
        presets = [f'-cq {cq} -preset p{p} -tune hq{split}' for cq, p in [(18, 7), (20, 6), (23, 4)]]
    elif codec == 'ffv1':
        presets = ['-level 3', '-level 3 -coder 1 -context 1']
    else:
        presets = ['-crf 18 -preset slow', '-crf 20 -preset medium']
    idx = choose('画质与预设参数', [*presets, '自定义参数'])
    quality = presets[idx] if idx < len(presets) else ask('输入编码参数 ', presets[0])
    return codec, quality


def select_options(layout, clip, overwrite, depth):
    print('\n[步骤 6/8] 编码器与画质')
    codec, quality = select_encoder(layout.root)
    print('\n[步骤 7/8] 解码器与色彩像素格式')
    decoders = ['nvdec', 'auto', 'cpu']
    decoder = decoders[choose('选择解码器', decoders)]
    # aji_encode rejects 4:4:4 for hardware encoders. H.264 NVENC on Ada
    # only accepts 8-bit input, so prefer that format for compatibility.
    formats = ['yuv420p10', 'yuv420p']
    if not codec.endswith('_nvenc'):
        formats.append('yuv444p10')
    pix = formats[choose('选择像素格式', formats, 2 if codec == 'h264_nvenc' else 1)]
    print('\n[步骤 8/8] 音轨、字幕与输出缩放')
    audio = confirm('保留全部音频流？', default=True)
    subs = confirm('保留全部字幕流及字体附件？', default=True)
    height = ask('最终输出高度（如 1080，留空不缩放） ')
    if height and not re.fullmatch(r'[1-9][0-9]{0,5}', height):
        raise ToolError('输出高度必须是正整数。')
    no_reuse = confirm('是否关闭静止帧复用？')
    native_off = confirm('是否强制使用 TensorRT 做对比测试？（默认遵循配置）')
    preload = None
    if codec.endswith('_nvenc') and NVENC_FIX.is_file():
        status = check_nvenc(layout.environment(), codec)
        preload = status.preload
        if status.error:
            print(f'NVENC 预检失败，{status.error}')
    options = Options(codec=codec, quality=quality, decoder=decoder, pixel_format=pix,
                      overwrite=overwrite, audio=audio, subtitles=subs,
                      resize=int(height) if height else None, no_reuse=no_reuse,
                      depth=depth, clip=clip, preload=preload)
    return options, native_off


def generate(layout, paths=()):
    tool = layout.profile_tool()
    print('AnimeJaNai 视频任务向导\n\n[步骤 1/8] 选择输入视频')
    inputs = list(dict.fromkeys(paths)) or select_input(layout.root)
    videos = [tool.probe(path) for path in inputs]
    for i, video in enumerate(videos, 1):
        duration = f'{video.seconds / 60:.1f} 分钟' if video.seconds >= 0 else '时长未知'
        print(f'  [{i}] {video.path}\n      {video.width}×{video.height}  {video.codec}  '
              f'{video.fps} fps  {duration}')
    print('\n[步骤 2/8] 选择方案')
    profile, chains, depth = select_profile(tool, videos)
    for directory in (tool.models, tool.models / 'rife'):
        for file in directory.glob('*.engine'):
            if not file.match('*.trt-*.gpu-*.engine'):
                print(f'注意，后端可能清理 {file}，运行前请先备份或执行 ./deploy.sh --migrate。')
    print('\n[步骤 4/8] 选择处理范围')
    clip = select_clip()
    print('\n[步骤 5/8] 设置输出路径')
    outputs, overwrite = select_outputs(videos, chains, clip)
    options, native_off = select_options(layout, clip, overwrite, depth)
    if native_off:
        profile.global_settings['native'] = 'off'
    script, conf, content = write_batch(layout, videos, outputs, profile, options)
    print(f'\n已生成 {len(videos)} 个串行任务，未自动执行。任一任务失败时停止队列。')
    print(f'配置快照保存在 {conf}，任务结束前请保留此文件。')
    cmd = shlex.join(['bash', str(script)])
    print(f'\n前台执行\n{cmd}\n\n或在后台执行\nnohup {cmd} > encode.log 2>&1 &\ntail -f encode.log')
    print('\n也可以复制下面的完整命令执行，包括两端括号。')
    print('(\n' + content.partition('\n')[2] + ')')
