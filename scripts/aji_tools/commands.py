"""Plan an encoding batch and write a replayable shell script. No jobs run here."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shlex
import tempfile

from .common import ToolError, cuda_driver_paths, executable, find_trtexec, with_paths
from .profiles import ProfileTool


@dataclass(frozen=True)
class Layout:
    root: Path
    encoder: Path
    conf: Path
    models: Path
    trtexec: Path
    bins: tuple[Path, ...]
    libs: tuple[Path, ...]

    @classmethod
    def discover(cls, root, *, cuda_root=None, trt_root=None, trtexec=None):
        if (root / 'bin/ffmpeg.real').is_file() and (root / 'lib').is_dir():
            return cls(root, root / 'aji_encode', root / 'animejanai.conf', root / 'onnx',
                       root / 'bin/trtexec.real', (root / 'bin',),
                       (*cuda_driver_paths(), root / 'build', root / 'lib'))
        cuda = cuda_root or Path('/usr/local/cuda')
        ffmpeg = Path('/opt/ffmpeg')
        libs = [*cuda_driver_paths(), root / 'build', ffmpeg / 'lib', cuda / 'lib64']
        if trt_root and trt_root != Path('/usr'):
            libs.extend([trt_root / 'lib/x86_64-linux-gnu', trt_root / 'lib'])
        return cls(root, root / 'build/aji_encode', root / 'packaging/ubuntu24/runtime/animejanai.conf',
                   Path.home() / 'models', find_trtexec(trt_root, trtexec),
                   (ffmpeg / 'bin', cuda / 'bin'), tuple(libs))

    def environment(self):
        return with_paths(PATH=self.bins, LD_LIBRARY_PATH=self.libs)

    def profile_tool(self):
        helper = self.root / 'build/aji_profile'
        for path in (self.encoder, helper, self.trtexec):
            if not executable(path):
                raise ToolError(f'未找到可执行文件 {path}，请重新编译或解压完整的 Runtime 包。')
        if not self.conf.is_file():
            raise ToolError(f'未找到配置文件 {self.conf}')
        if not self.models.is_dir():
            raise ToolError(f'模型目录不存在 {self.models}，请运行 ./deploy.sh --models。')
        return ProfileTool(helper, self.conf, self.models, self.environment())


@dataclass(frozen=True)
class Clip:
    start: str
    duration: str


@dataclass(frozen=True)
class Options:
    codec: str
    quality: str | None
    decoder: str
    pixel_format: str
    overwrite: bool
    audio: bool
    subtitles: bool
    resize: int | None = None
    no_reuse: bool = False
    depth: int | None = None
    clip: Clip | None = None
    preload: Path | None = None


def default_output(video, chain, clip=None, directory=None):
    suffix = f'_clip_{clip.duration}s' if clip else ''
    return (directory or video.path.parent) / f'{video.path.stem}{suffix}{chain.suffix}.mkv'


def check_outputs(videos, outputs):
    # Catch symlinks, hard links and two inputs sharing a basename when a
    # batch uses one output directory. Do this before creating that directory.
    used = {v.path.resolve() for v in videos}
    identities = set()
    for path in used:
        if path.exists():
            stat = path.stat()
            identities.add((stat.st_dev, stat.st_ino))
    for output in outputs:
        path = output.resolve()
        if path.is_dir():
            raise ToolError(f'输出路径是文件夹，{path}')
        if path in used:
            raise ToolError(f'输出路径与输入视频或其他任务的输出冲突，{path}')
        if path.exists():
            stat = path.stat()
            identity = (stat.st_dev, stat.st_ino)
            if identity in identities:
                raise ToolError(f'输出冲突，{path} 与其他文件指向同一内容。')
            identities.add(identity)
        used.add(path)


def clip_command(video, options):
    args = ['ffmpeg', '-nostdin', '-y', '-ss', options.clip.start, '-i', str(video.path),
            '-t', options.clip.duration, '-map', f'0:{video.stream}']
    if options.audio:
        args.extend(['-map', '0:a?'])
    if options.subtitles:
        args.extend(['-map', '0:s?', '-map', '0:t?'])
    return [*args, '-c', 'copy']


def encoder_options(layout, slot, conf, output, options):
    args = [('--output', output), ('--conf', conf), ('--slot', slot),
            ('--model-dir', layout.models), ('--rife-model-dir', layout.models / 'rife'),
            ('--trtexec', layout.trtexec), ('--decoder', options.decoder),
            ('--vcodec', options.codec), ('--pix-fmt', options.pixel_format)]
    if options.quality:
        args.append(('--vquality', options.quality))
    if options.overwrite:
        args.append(('--overwrite',))
    if not options.audio:
        args.append(('--no-audio',))
    if not options.subtitles:
        args.append(('--no-subs',))
    if options.resize:
        args.append(('--final-resize-height', options.resize))
    if options.no_reuse:
        args.append(('--no-reuse-held-frames',))
    if options.depth:
        args.append(('--pipeline-depth', options.depth))
    return args


def render_script(layout, videos, outputs, slot, conf, options):
    # Only fixed shell syntax is interpolated. Paths and user-provided FFmpeg
    # flags are always serialized as individual arguments, including quotes.
    lines = ['#!/usr/bin/env bash', 'set -euo pipefail', '',
             shlex.join(['source', str(layout.root / 'scripts/encode-env.sh')]),
             shlex.join(['prepend_path', 'PATH', ':'.join(map(str, layout.bins))]),
             shlex.join(['prepend_path', 'LD_LIBRARY_PATH', ':'.join(map(str, layout.libs))])]
    if options.clip:
        lines += ['clip_dir=$(mktemp -d)', """trap 'rm -rf -- "$clip_dir"' EXIT"""]
    clip_path = '"$clip_dir/clip.mkv"'
    prefix = ''
    if options.preload and options.codec.endswith('_nvenc'):
        prefix = 'LD_PRELOAD=' + shlex.quote(str(options.preload)) + '"${LD_PRELOAD:+ $LD_PRELOAD}" '
    for i, (video, output) in enumerate(zip(videos, outputs, strict=True), 1):
        lines += ['', shlex.join(['printf', '%s\\n', f'[{i}/{len(videos)}] 输入 {video.path}',
                                  f'输出 {output}'])]
        if options.clip:
            lines.append(shlex.join(clip_command(video, options)) + ' ' + clip_path)
        source = clip_path if options.clip else shlex.quote(str(video.path))
        command = [prefix + shlex.quote(str(layout.encoder)), '--input ' + source]
        for args in encoder_options(layout, slot, conf, output, options):
            command.append(shlex.join(map(str, args)))
        lines.append(' \\\n    '.join(command))
    lines.append(shlex.join(['printf', '%s\\n', f'全部 {len(videos)} 个视频处理完成。']))
    return '\n'.join(lines) + '\n'


def write_batch(layout, videos, outputs, profile, options):
    """Commit the script by rename, leaving old readers and their configs alone."""
    destination = layout.root / 'run_encode.sh'
    if not videos or len(videos) != len(outputs):
        raise ToolError('批次输入和输出数量不一致。')
    check_outputs(videos, [destination, *outputs])
    conf = script = None
    try:
        with tempfile.NamedTemporaryFile('w', dir=layout.root, prefix='run_encode.',
                                         suffix='.conf', encoding='utf-8', delete=False) as f:
            conf = Path(f.name)
            f.write(profile.as_ini())
        content = render_script(layout, videos, outputs, profile.slot, conf, options)
        with tempfile.NamedTemporaryFile('w', dir=layout.root, prefix='.run_encode.',
                                         encoding='utf-8', delete=False) as f:
            script = Path(f.name)
            f.write(content)
        script.chmod(0o700)
        script.replace(destination)
    except BaseException:
        if script:
            script.unlink(missing_ok=True)
        if conf:
            conf.unlink(missing_ok=True)
        raise
    return destination, conf, content
