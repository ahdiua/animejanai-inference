"""Install selected models. The model converter runs in the project venv."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from urllib.parse import urlsplit

from .assets import extract_rife, load_manifest, matches
from .common import ToolError, ask, choose, executable, user_path
from .downloads import fetch
from .migrate import report_legacy


GROUPS = {
    'all': '全部内置模型',
    'hd': 'AnimeJaNai HD Performance / Balanced 及 Sharp1',
    'sd': 'AnimeJaNai SD Compact',
    'animevideo': 'RealESRGAN AnimeVideo-v3 (4x)',
    'apisr': 'APISR 2x RRDB GAN',
    'anime6b': 'Real-ESRGAN x4plus Anime 6B (4x)',
    'rife': 'RIFE v4.25 / v4.26 FP16',
    'custom': '导入自定义 ONNX（本地路径或 HTTPS 链接）',
}


class ModelStore:
    def __init__(self, project, directory):
        self.root = project
        self.directory = directory
        self.manifest = project / 'scripts/runtime-models.tsv'

    def rows(self, groups=()):
        try:
            return load_manifest(self.manifest, groups)
        except ValueError as error:
            raise ToolError(f'模型清单校验失败，{error}') from error

    def run_python(self, script, *args):
        python = self.root / '.venv/bin/python3'
        if not executable(python):
            raise ToolError('请先运行 ./deploy.sh --venv 配置模型校验环境。')
        try:
            subprocess.run([python, '-B', self.root / script, *args], check=True)
        except subprocess.CalledProcessError as error:
            raise ToolError(f'{script} 执行失败，请检查上面的模型校验或下载提示。') from error

    def import_custom(self, source):
        source = source.strip()
        if len(source) >= 2 and source[0] == source[-1] and source[0] in ('"', "'"):
            source = source[1:-1]
        remote = source.startswith('https://')
        path = Path(urlsplit(source).path) if remote else user_path(source)
        if not remote and not path.is_file():
            raise ToolError('请输入有效的本地文件或 HTTPS 模型链接。')
        name = path.name
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._+-]*[.]onnx', name):
            name = 'custom_' + hashlib.sha256(source.encode()).hexdigest()[:16] + '.onnx'
        dest = self.directory / name
        if name in {row.file for row in self.rows()} or dest.exists() or dest.is_symlink():
            raise ToolError(f'文件名与内置方案或已有模型冲突，请先改名，{dest}')
        self.directory.mkdir(parents=True, exist_ok=True)
        if remote:
            self.run_python('scripts/download_model.py', '--new', source, dest)
        else:
            self.run_python('scripts/download_model.py', '--local', path, dest)
        print(f'已导入 {dest}，请在向导中选择“自定义模型”。')

    def prepare_apisr(self, row, staged):
        local = self.root / 'models' / row.file
        if matches(local, row.sha):
            shutil.copyfile(local, staged)
        else:
            self.run_python('tools/prepare_apisr.py', '--output', staged)

    def prepare_rife(self, row, stage, archives):
        if row.url not in archives:
            print('每个上游 RIFE 压缩包约 320 MB，本次只下载一次。')
            archive = stage.parent / f'rife-{len(archives)}.7z'
            fetch(row.url, archive)
            archives[row.url] = archive
        if shutil.which('7z'):
            extract_rife(archives[row.url], row.file, stage)
        else:
            self.run_python('scripts/aji_tools/assets.py', self.manifest,
                            '--extract', archives[row.url], row.file, stage)

    def install_one(self, row, work, archives):
        target = self.directory / row.file
        if matches(target, row.sha):
            print(f'已校验 {target}')
            return
        if row.kind == 'onnx':
            mirror = '' if row.mirror == '-' else row.mirror
            self.run_python('scripts/download_model.py', row.url, target,
                            '--mirror', mirror, '--sha256', row.sha)
            return
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            stage = Path(tmp)
            staged = stage / target.name
            if row.kind == 'apisr':
                self.prepare_apisr(row, staged)
            else:
                self.prepare_rife(row, stage, archives)
            if not matches(staged, row.sha):
                raise ToolError(f'{row.file} 成品 SHA256 不匹配，保留原文件。')
            target.parent.mkdir(parents=True, exist_ok=True)
            staged.replace(target)
        print(f'已安装 {target}')

    def install(self, groups=()):
        rows = self.rows(groups)
        self.directory.mkdir(parents=True, exist_ok=True)
        failures, archives = [], {}
        with tempfile.TemporaryDirectory(dir=self.directory, prefix='.aji-models-') as tmp:
            for row in rows:
                try:
                    self.install_one(row, Path(tmp), archives)
                except (OSError, ValueError, ToolError, subprocess.SubprocessError) as error:
                    failures.append(f'{row.file}，{error}')
        if failures:
            raise ToolError('以下模型安装失败。\n' + '\n'.join(failures))

    def select(self, auto=False):
        print(f'模型目录为 {self.directory}，需要的 Engine 将在首次使用时构建。')
        group = list(GROUPS)[choose('选择模型', list(GROUPS.values()), auto=auto)]
        if group == 'custom':
            self.import_custom(ask('输入 ONNX 下载地址或本地路径 ', auto=auto))
        else:
            self.install([] if group == 'all' else [group])
        report_legacy(self.directory)
