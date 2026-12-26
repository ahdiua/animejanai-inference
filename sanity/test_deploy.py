#!/usr/bin/env python3
"""Isolated deployment tests. No apt changes, network access or GPU required."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import deploy
import download_model as downloader
from aji_tools import assets, build, common, downloads, environment, install, migrate, ubuntu
from aji_tools.common import ToolError
from aji_tools.models import ModelStore


class IsolatedTest(unittest.TestCase):
    def mock(self, target, name, **kwargs):
        replacement = patch.object(target, name, **kwargs)
        self.addCleanup(replacement.stop)
        return replacement.start()

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='aji-deploy-test-')
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.settings = environment.Settings(self.directory, self.directory / 'models')
        scripts = self.directory / 'scripts'
        scripts.mkdir()
        for name in ('runtime-models.tsv', 'runtime-versions.sh'):
            shutil.copyfile(ROOT / 'scripts' / name, scripts / name)
        (self.directory / 'CMakeLists.txt').write_text('project(animejanai-test)')
        self.root_run = self.mock(ubuntu, 'root_run', side_effect=AssertionError('unexpected root call'))
        self.mock(ubuntu, 'ubuntu_version', return_value='24.04')
        self.mock(install, 'ubuntu_version', return_value='24.04')
        self.mock(ubuntu, 'gpu_driver', return_value=580)
        self.mock(ubuntu, 'fetch', side_effect=AssertionError('unexpected network'))
        self.mock(install, 'fetch', side_effect=AssertionError('unexpected network'))
        self.stdout = io.StringIO()
        output = contextlib.redirect_stdout(self.stdout)
        output.__enter__()
        self.addCleanup(output.__exit__, None, None, None)

    def executable(self, relative, body):
        path = self.directory / relative
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text('#!/bin/bash\n' + body)
        path.chmod(0o755)
        return path


class DeployTests(IsolatedTest):
    def cli(self, *arguments, stdin='', expected=0):
        env = {**os.environ, 'HOME': str(self.directory)}
        for key in ('PROJECT_ROOT', 'CUDA_ROOT', 'TRT_ROOT', 'TRTEXEC_BIN', 'ASSUME_DEFAULTS',
                    'LD_PRELOAD', 'LD_LIBRARY_PATH', 'CUDA_VERSION', 'FFMPEG_VARIANT'):
            env.pop(key, None)
        result = subprocess.run(['bash', ROOT / 'deploy.sh', *arguments], cwd=self.directory,
                                env=env, input=stdin, capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        return result

    def test_help_has_no_initialization(self):
        result = self.cli('--project-root', self.directory / 'missing', '--help')
        self.assertIn('--migrate', result.stdout)
        self.assertIn('--models', result.stdout)

    def test_script_root_wins_over_working_directory(self):
        result = self.cli(stdin='0\n')
        self.assertIn(str(ROOT), result.stdout)

    def test_invalid_project_fails_without_clone(self):
        result = self.cli('--check', '--project-root', self.directory / 'missing', expected=1)
        self.assertIn('未找到项目', result.stderr)
        self.assertFalse((self.directory / 'missing').exists())

    def test_empty_library_paths_removed_and_deduplicated(self):
        env = common.with_paths({'LD_LIBRARY_PATH': ':/a::/b:/a:'}, LD_LIBRARY_PATH=['/b'])
        self.assertEqual(env['LD_LIBRARY_PATH'], '/b:/a')

    def test_system_tensorrt_does_not_mask_wsl_driver(self):
        trt = environment.TensorRT(Path('/usr'), Path('/usr/include'), Path('/usr/lib'),
                                   Path('/usr/bin/trtexec'), '11.4.0')
        wsl = Path('/usr/lib/wsl/lib')
        with patch.dict(os.environ, {'LD_LIBRARY_PATH': str(wsl)}), \
                patch('aji_tools.commands.find_trtexec', return_value=trt.trtexec):
            layout = build.Layout.discover(ROOT, trt_root=trt.root)
            for env in (layout.environment(), environment.build_environment(trt=trt)):
                paths = env['LD_LIBRARY_PATH'].split(':')
                self.assertIn(str(wsl), paths)
                self.assertNotIn('/usr/lib', paths)

    def test_input_rejects_arithmetic_commands(self):
        with self.assertRaises(ToolError):
            common.index_of(f'a[$(touch "{self.directory}/injected")0]+1', 3)
        self.assertFalse((self.directory / 'injected').exists())

    def test_indices_are_decimal_and_bounded(self):
        self.assertEqual(common.index_of('08', 9), 7)
        for value in ('0', '10', '1234567', '-2'):
            with self.assertRaises(ToolError):
                common.index_of(value, 9)

    def test_eof_is_not_a_default_answer(self):
        with patch('builtins.input', side_effect=EOFError), self.assertRaises(EOFError):
            common.ask('choice', '1')

    def test_explicit_default_mode(self):
        self.assertEqual(common.ask('choice', '1', auto=True), '1')
        with self.assertRaises(ToolError):
            common.ask('choice', auto=True)

    def test_all_without_stdin_fails_before_changes(self):
        self.assertIn('--yes', self.cli('--all', expected=1).stderr)

    def test_menu_eof_exits(self):
        self.cli(expected=130)

    def test_menu_and_cli_expose_same_operations(self):
        for flags, _, action in deploy.ACTIONS:
            for flag in flags:
                with self.subTest(flag=flag), contextlib.redirect_stderr(io.StringIO()):
                    selected, _ = deploy.parse([flag])
                    self.assertIs(selected, action)

    def test_venv_apt_failure_stops_before_creation(self):
        self.root_run.side_effect = subprocess.CalledProcessError(7, 'apt-get')
        with patch.object(install, 'ensure_venv') as create, self.assertRaises(subprocess.CalledProcessError):
            install.setup_python(self.settings)
        create.assert_not_called()

    def test_venv_creation_failure_propagates(self):
        self.root_run.side_effect = None
        self.mock(install, 'preflight')
        with patch.object(subprocess, 'run', side_effect=subprocess.CalledProcessError(7, 'python3')) as run:
            with self.assertRaises(subprocess.CalledProcessError):
                install.setup_python(self.settings)
        run.assert_called_once_with(['python3', '-m', 'venv', self.settings.venv], check=True)

    def test_one_click_stops_on_dependency_failure(self):
        self.settings.auto = True
        self.mock(environment, 'ubuntu_version', return_value='24.04')
        self.mock(ubuntu, 'update_repo')
        self.mock(ubuntu, 'install_cuda', side_effect=ToolError('CUDA failed'))
        self.mock(install, 'install_ffmpeg')
        with self.assertRaisesRegex(ToolError, 'CUDA failed'):
            deploy.one_click(self.settings)
        install.install_ffmpeg.assert_not_called()

    def test_keyring_install_failure_propagates(self):
        ubuntu.fetch.side_effect = None
        self.root_run.side_effect = subprocess.CalledProcessError(7, 'dpkg')
        with self.assertRaises(subprocess.CalledProcessError):
            ubuntu.update_repo(self.settings)
        self.assertFalse(any(call.args[:2] == ('apt-get', 'update') for call in self.root_run.call_args_list))

    def test_no_system_changes_on_keyring_download_failure(self):
        ubuntu.fetch.side_effect = ToolError('download failed')
        with self.assertRaises(ToolError):
            ubuntu.update_repo(self.settings)
        self.root_run.assert_not_called()

    def test_keyring_refresh_keeps_existing_repo_files(self):
        self.root_run.side_effect = None
        self.root_run.return_value.stdout = str(self.directory)
        ubuntu.fetch.side_effect = None
        with patch.object(Path, 'exists', return_value=True):
            ubuntu.update_repo(self.settings)
        commands = [item.args for item in self.root_run.call_args_list]
        self.assertEqual([cmd[0] for cmd in commands], ['mktemp', 'cp', 'dpkg', 'install', 'apt-get'])
        self.assertIn('--force-confold', commands[2])
        self.assertEqual(commands[-2][-1].name, 'aji-exclude-nsight')
        self.assertNotIn('*', str(commands))

    def test_unsupported_python_fails_before_system_changes(self):
        self.settings.auto = True
        self.mock(environment, 'ubuntu_version', return_value='22.04')
        self.mock(environment, 'text', return_value='3.9')
        with self.assertRaisesRegex(ToolError, '3.9'):
            deploy.one_click(self.settings)
        self.root_run.assert_not_called()

    def test_jammy_python_and_cmake_are_supported(self):
        old = self.executable('usr/bin/cmake', 'echo cmake version 3.22.1')
        new = self.executable('.venv/bin/cmake', 'echo cmake version 3.31.6')
        with patch.object(shutil, 'which', return_value=str(old)):
            self.assertEqual(environment.cmake_tool(self.settings.venv), new)
        for version, numpy in [('3.10', '2.2.6'), ('3.11', '2.2.6'), ('3.12', '2.5.2')]:
            with patch.object(environment, 'text', return_value=version):
                self.assertEqual(environment.numpy_version('python3', environment.versions(ROOT)), numpy)

    def test_old_cmake_bootstraps_into_venv(self):
        self.mock(install, 'cmake_tool', side_effect=[ToolError(), 'cmake'])
        self.mock(install, 'ensure_venv')
        with patch.object(subprocess, 'run') as run:
            self.assertEqual(install.ensure_cmake(self.settings), 'cmake')
        self.assertEqual(run.call_args.args[0][0], self.settings.python)
        self.assertIn('cmake==3.31.6', run.call_args.args[0])

    def test_corrupt_ffmpeg_is_checked_before_old_install_removed(self):
        archive = self.directory / 'bad.tar.xz'
        archive.write_text('corrupt')
        with self.assertRaises(ToolError):
            install.stage_ffmpeg(archive)
        self.root_run.assert_not_called()

    def test_nvenc_failed_download_never_compiles_stale_source(self):
        install.fetch.side_effect = ToolError('corrupt')
        with patch.object(shutil, 'which', return_value='gcc'), patch.object(subprocess, 'run') as run:
            with self.assertRaises(ToolError):
                install.install_nvenc(self.settings)
        run.assert_not_called()
        self.assertEqual(install.fetch.call_count, 2)

    def test_checksum_mismatch_is_rejected(self):
        path = self.directory / 'source'
        path.write_text('corrupt')
        with patch.object(subprocess, 'run'), patch.object(shutil, 'which', return_value='curl'):
            with self.assertRaisesRegex(ToolError, 'SHA256'):
                downloads.fetch('https://example.test/file', path, '0' * 64)

    def test_cuda_selection_is_read_only(self):
        nvcc = self.executable('cuda/bin/nvcc', 'echo release 13.2, V13.2.0')
        self.assertEqual(environment.cuda_toolkit(nvcc.parent.parent), nvcc)
        self.root_run.assert_not_called()
    def test_old_cuda_packages_include_shared_config_and_version_suffixes(self):
        self.mock(ubuntu, "text", return_value="""cuda-nvcc-12-6 12.6.77-1 ii
cuda-toolkit-12-config-common 12.6.77-1 ii
libcudnn9-cuda-12:amd64 9.6.0-1 ii
libcudnn9-dev-cuda-12 9.6.0-1 ii
libnccl2 2.23.4-1+cuda12.6 ii
libnvinfer10 10.7.0-1+cuda12.6 ii
libnvonnxparsers10 10.7.0-1+cuda12.6 ii
cuda-nvcc-11-8 11.8-1 ii
cuda-nvcc-10-2 10.2-1 ii
cuda-nvcc-13-2 13.2.86-1 ii
cuda-toolkit-13-config-common 13.4.92-1 ii
cuda-toolkit-config-common 13.4.92-1 ii
libnvinfer11 11.2.1-1+cuda13.3 ii
libnvinfer10 10.16.1-1+cuda13.2 ii
libnccl2 2.31.2-1+cuda13.4 ii
libcuda1 580.0-1 ii
nvidia-driver-580 580.0-1 ii
libcurl4 8.5.0-1 ii
libcutensor2 2.0.2.5-1 ii
nsight-compute-2024.3.2 2024.3.2-1 ii
cuda-nvcc-12-9 12.9-1 rc""")
        self.assertEqual(ubuntu.old_cuda_packages(), [
            'cuda-nvcc-12-6', 'cuda-toolkit-12-config-common',
            'libcudnn9-cuda-12:amd64', 'libcudnn9-dev-cuda-12',
            'libnccl2', 'libnvinfer10', 'libnvonnxparsers10',
            'cuda-nvcc-11-8', 'cuda-nvcc-10-2'])

    def test_old_cuda_scan_failure_stops_cleanup(self):
        self.mock(ubuntu, 'text', side_effect=ToolError('scan failed'))
        with self.assertRaises(ToolError):
            ubuntu.purge_old_cuda()
        self.root_run.assert_not_called()

    def test_old_cuda_scan_can_be_empty(self):
        self.mock(ubuntu, 'text', return_value='')
        self.assertEqual(ubuntu.old_cuda_packages(), [])

    def test_cuda_wrong_major_rejected(self):
        nvcc = self.executable('cuda/bin/nvcc', 'echo release 14.0, V14.0.0')
        with self.assertRaises(ToolError):
            environment.cuda_toolkit(nvcc.parent.parent)

    def make_trt(self, version='110201'):
        root = self.directory / 'trt'
        (root / 'include').mkdir(parents=True)
        (root / 'include/NvInferVersion.h').write_text('''#define TRT_MAJOR_ENTERPRISE 11
#define NV_TENSORRT_MAJOR TRT_MAJOR_ENTERPRISE
#define NV_TENSORRT_MINOR 2
#define NV_TENSORRT_PATCH 1
''')
        (root / 'lib').mkdir()
        (root / 'lib/libnvinfer.so').touch()
        self.executable('trt/bin/trtexec', f'echo TensorRT v{version}')
        return root

    def test_trt_header_alias_and_non_path_tool(self):
        root = self.make_trt()
        trt = environment.tensorrt(root)
        self.assertEqual(trt.version, '11.2.1')
        self.assertEqual(trt.trtexec, root / 'bin/trtexec')

    def test_gen_passes_explicit_trtexec_without_path_lookup(self):
        tool = self.executable("SDK path/bin/trtexec", 'exit 0')
        action, settings = deploy.parse(['--gen', '--trtexec', str(tool)])
        with patch.object(deploy.wizard, 'generate') as wizard:
            action(settings)
        self.assertEqual(wizard.call_args.args[0].trtexec, tool)
        with self.assertRaises(ToolError):
            common.find_trtexec(explicit=self.directory / 'missing')

    def test_trt_mismatch_rejected(self):
        with self.assertRaises(ToolError):
            environment.tensorrt(self.make_trt('110300'))

    def test_diagnostics_aggregate_failures(self):
        for func in ('gpu_driver', 'cuda_toolkit', 'tensorrt', 'check_ffmpeg', 'check_tools',
                     'check_python', 'check_build_outputs', 'check_models'):
            self.mock(environment, func, side_effect=ToolError('unavailable'))
        self.mock(environment, 'check_nvenc', return_value=common.NvencStatus())
        self.assertEqual(environment.diagnose(self.settings), 1)
        self.assertIn('失败项目 8', self.stdout.getvalue())
        self.root_run.assert_not_called()

    def test_native_nvenc_never_loads_patch(self):
        with patch.object(common, 'text') as run:
            status = common.check_nvenc({}, patch=self.directory / 'patch.so')
        self.assertIsNone(status.preload)
        self.assertEqual(run.call_count, 1)
        self.assertNotIn('LD_PRELOAD', run.call_args.kwargs['env'])

    def test_patch_only_for_enumeration_failure(self):
        library = self.directory / 'patch.so'
        library.touch()
        env = {'LD_PRELOAD': 'old.so'}
        with patch.object(common, 'text', side_effect=[ToolError('unsupported device'), '']) as run:
            status = common.check_nvenc(env, 'av1_nvenc', library)
        self.assertEqual(status.preload, library)
        self.assertIn('av1_nvenc', run.call_args.args[0])
        self.assertEqual(run.call_args.kwargs['env']['LD_PRELOAD'], f'{library} old.so')
        self.assertEqual(env['LD_PRELOAD'], 'old.so')
        with patch.object(common, 'text', side_effect=ToolError('cannot load libnvidia-encode')) as run:
            status = common.check_nvenc(env, patch=library)
        self.assertFalse(status.needs_patch)
        self.assertEqual(run.call_count, 1)

    def test_clip_uses_checked_slot_and_propagates_encoder_failure(self):
        (self.directory / 'example.mkv').touch()
        (self.directory / 'build').mkdir()
        layout = Mock()
        layout.environment.return_value = {}
        layout.encoder = self.directory / 'build/aji_encode'
        layout.models = self.settings.models
        layout.conf = self.directory / 'animejanai.conf'
        layout.trtexec = self.directory / 'trtexec'
        tool = layout.profile_tool.return_value
        tool.snapshot.return_value.slot = 1003
        info = tool.probe.return_value
        info.stream, info.path = 1, self.directory / 'example.mkv'
        self.mock(build, 'tensorrt')
        self.mock(build.Layout, 'discover', return_value=layout)
        self.mock(build, 'check_nvenc', return_value=common.NvencStatus())
        with patch.object(subprocess, 'run', side_effect=[None, subprocess.CalledProcessError(7, 'aji')]) as run:
            with self.assertRaises(subprocess.CalledProcessError):
                build.run_test_clip(self.settings)
        self.assertEqual(tool.check.call_count, 2)
        self.assertIn('0:1', run.call_args_list[0].args[0])
        args = run.call_args.args[0]
        for flag, expected in [('--slot', '1003'), ('--model-dir', layout.models),
                               ('--rife-model-dir', layout.models / 'rife'), ('--conf', layout.conf),
                               ('--trtexec', layout.trtexec)]:
            self.assertEqual(args[args.index(flag) + 1], str(expected))
        self.assertNotIn('--engine', args)

    def test_cuda_invalid_manual_version_never_installs(self):
        self.settings.cuda_version = '12.8'
        with self.assertRaises(ToolError):
            ubuntu.install_cuda(self.settings)
        self.root_run.assert_not_called()

    def test_cuda_install_uses_exact_selected_package_versions(self):
        self.settings.cuda_version = '13.2'
        self.settings.auto = True
        self.root_run.side_effect = None
        self.mock(ubuntu, 'text', return_value='trt | 12.0.0-1 | repo\ntrt | 11.3.0.99-1 | repo\n'
                  'trt | 11.5.0.63-1+cuda12.9 | repo')
        for name in ('cuda_toolkit', 'tensorrt', 'install_environment_profile'):
            self.mock(ubuntu, name)
        ubuntu.install_cuda(self.settings)
        args = self.root_run.call_args.args
        self.assertIn('tensorrt=11.3.0.99-1', args)
        self.assertIn('tensorrt-dev=11.3.0.99-1', args)
        self.assertIn('cuda-nvcc-13-2', args)
        self.assertEqual(self.settings.cuda_root, Path('/usr/local/cuda-13.2'))

    def test_ffmpeg_failed_version_check_is_failure(self):
        self.mock(environment, 'text', side_effect=ToolError('broken'))
        with self.assertRaises(ToolError):
            environment.check_ffmpeg({})

    def test_legacy_profile_migration_preserves_user_lines(self):
        bashrc = self.directory / '.bashrc'
        bashrc.write_text('export CUSTOM=value\nexport LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH\n')
        self.mock(ubuntu, 'install_text')
        for _ in range(2):
            ubuntu.install_environment_profile('cuda', Path('/opt/cuda with space'), bashrc)
        content = bashrc.read_text()
        self.assertIn('export CUSTOM=value', content)
        self.assertNotIn('/usr/local/cuda/lib64', content)
        self.assertEqual(content.count('] || . /etc/profile.d/cuda.sh'), 1)

    def test_environment_profile_cleans_inherited_empty_paths(self):
        install_text = self.mock(ubuntu, 'install_text')
        ubuntu.install_environment_profile('cuda', Path('/opt/cuda with space'), self.directory / '.bashrc')
        profile = install_text.call_args.args[0]
        output = subprocess.check_output(['sh', '-c', profile + 'echo "$LD_LIBRARY_PATH"'],
                                         env={'LD_LIBRARY_PATH': ':/old::/other:'}, text=True)
        self.assertEqual(output.strip(), '/opt/cuda with space/lib64:/old:/other')


class ModelStoreTests(IsolatedTest):
    def setUp(self):
        super().setUp()
        self.store = self.settings.store
        self.models = self.store.directory
        self.models.mkdir()
        self.store.run_python = Mock(side_effect=AssertionError('unexpected model download'))

    def test_failed_model_download_is_reported(self):
        self.store.run_python.side_effect = ToolError('download failed')
        with self.assertRaisesRegex(ToolError, 'download failed'):
            self.store.install(['hd'])
        self.assertEqual(self.store.run_python.call_count, 4)
        self.assertEqual(list(self.models.iterdir()), [])

    def test_model_groups_follow_the_manifest(self):
        self.store.install_one = Mock()
        with patch('builtins.input', return_value='7'):
            self.store.select()
        calls = [item.args[0].file for item in self.store.install_one.call_args_list]
        self.assertEqual(calls, ['rife/rife_v4.26.onnx', 'rife/rife_v4.25.onnx'])

    def test_custom_models_keep_names_and_never_overwrite(self):
        taken = self.models / 'taken.onnx'
        taken.write_text('existing')
        self.store.run_python.side_effect = None
        self.store.import_custom('https://example.test/x/4x_Custom.onnx?download=1')
        self.assertEqual(self.store.run_python.call_args.args[-1], self.models / '4x_Custom.onnx')
        self.store.import_custom('https://example.test/get?id=7')
        self.assertRegex(self.store.run_python.call_args.args[-1].name, '^custom_[0-9a-f]{16}[.]onnx$')
        for name in ('taken.onnx', 'RealESRGAN_x4plus_anime_6B.onnx'):
            with self.assertRaises(ToolError):
                self.store.import_custom('https://example.test/' + name)
        self.assertEqual(taken.read_text(), 'existing')

    def test_import_uses_the_single_file_checker(self):
        local = self.directory / 'my.onnx'
        local.touch()
        self.store.run_python.side_effect = None
        self.store.import_custom(str(local))
        self.store.run_python.assert_called_once_with('scripts/download_model.py', '--local', local,
                                                      self.models / local.name)

    def test_broken_manifest_aborts_before_any_install(self):
        self.store.install_one = Mock()
        file = self.store.manifest
        valid = '\t'.join(self.store.rows()[0])
        for content in (None, '', '# no rows', valid + '\nmissing\tcolumns',
                        valid + '\n' + valid, valid.replace(valid.split('\t')[3], '-'),
                        valid.replace('2x_', '../2x_'), valid.replace('https:', 'http:')):
            with self.subTest(content=content):
                if content is None:
                    file.unlink()
                else:
                    file.write_text(content + '\n')
                with self.assertRaises((OSError, ToolError)):
                    self.store.install()
                self.store.install_one.assert_not_called()

    def test_missing_group_fails_before_download(self):
        with self.assertRaises(ToolError):
            self.store.install(['absent'])
        self.store.run_python.assert_not_called()

    def test_corrupt_apisr_cannot_replace_existing_file(self):
        target = self.models / '2x_APISR_RRDB_GAN_fp16.onnx'
        target.write_bytes(b'original')
        self.store.run_python.side_effect = lambda *args: args[-1].write_bytes(b'corrupt')
        with self.assertRaisesRegex(ToolError, 'SHA256'):
            self.store.install(['apisr'])
        self.assertEqual(target.read_bytes(), b'original')

    def test_rife_archive_downloaded_once_and_verified_after_extraction(self):
        rows = [row._replace(sha=hashlib.sha256(Path(row.file).name.encode()).hexdigest())
                for row in self.store.rows(['rife'])]
        self.store.manifest.write_text(''.join('\t'.join(row) + '\n' for row in rows))

        def extract(archive, file, stage):
            name = Path(file).name
            (stage / name).write_text(name)

        with patch('aji_tools.models.fetch') as fetch, patch('aji_tools.models.extract_rife', extract), \
                patch.object(shutil, 'which', return_value='7z'):
            self.store.install(['rife'])
            self.store.install(['rife'])
        self.assertEqual(fetch.call_count, 1)
        self.assertTrue(all(assets.matches(self.models / r.file, r.sha) for r in rows))


class MigrationTests(IsolatedTest):
    def setUp(self):
        super().setUp()
        self.models = self.settings.models
        self.models.mkdir()
        self.old = self.models / 'performance.onnx'
        self.old.write_bytes(b'performance model')
        self.unknown = self.models / 'sd_compact.onnx'
        self.unknown.write_bytes(b'unknown')
        self.rows = self.settings.store.rows()
        self.rows[0] = self.rows[0]._replace(sha=assets.digest(self.old))
        self.target = self.models / self.rows[0].file
        self.engine = self.models / 'perf_1080p.engine'
        self.engine.touch()
        self.managed = self.models / 'x.trt-11.4.0.gpu-rtx-sm89.engine'
        self.managed.touch()
        for suffix in ('.label', '.build.log'):
            Path(str(self.engine) + suffix).touch()
        for suffix in ('.onnxinfo', '.build.log'):
            Path(str(self.managed) + suffix).touch()
        (self.models / '.aji-engine.tmp').mkdir()
        (self.models / 'perf.timing.cache').touch()

    def run_migration(self, answers):
        with patch('builtins.input', side_effect=answers):
            migrate.migrate(self.models, self.rows)

    def test_migration_renames_by_checksum_and_deletes_only_when_confirmed(self):
        self.run_migration(['y', 'n', 'n'])
        self.assertFalse(self.old.exists())
        self.assertEqual(self.target.read_bytes(), b'performance model')
        self.assertTrue(self.unknown.exists() and self.engine.exists())
        self.run_migration(['y', 'y'])
        names = {p.name for p in self.models.iterdir()}
        self.assertEqual(names, {self.target.name, self.managed.name, self.managed.name + '.onnxinfo',
                                 self.managed.name + '.build.log'})

    def test_migration_declined_rename_and_assume_yes_keep_files(self):
        self.run_migration(['n', 'y', 'n'])
        self.assertTrue(self.old.exists())
        self.assertFalse(self.unknown.exists())
        migrate.migrate(self.models, self.rows, auto=True)
        self.assertTrue(self.engine.exists())
        self.assertTrue(self.target.exists())

    def test_migration_only_deletes_verified_duplicate(self):
        self.target.write_bytes(self.old.read_bytes())
        self.run_migration(['y', 'n', 'n'])
        self.assertFalse(self.old.exists())
        self.assertEqual(self.target.read_bytes(), b'performance model')
        self.assertEqual(self.unknown.read_bytes(), b'unknown')

    def test_migration_keeps_only_good_copy_and_rejects_symlink(self):
        self.target.write_bytes(b'corrupt')
        for kind in ('corrupt', 'symlink', 'dangling'):
            with self.subTest(kind=kind):
                if kind != 'corrupt':
                    self.target.unlink()
                    self.target.symlink_to(self.old if kind == 'symlink' else self.models / 'missing')
                self.run_migration(['n', 'n'])
                self.assertIn(str(self.target), self.stdout.getvalue())
                self.assertEqual(self.old.read_bytes(), b'performance model')

    def test_migration_rechecks_both_files_after_confirmation(self):
        for changed in (self.old, self.target):
            with self.subTest(changed=changed.name):
                self.old.write_bytes(b'performance model')
                self.target.write_bytes(self.old.read_bytes())

                def respond(prompt):
                    if '重复' in prompt:
                        changed.write_bytes(b'replaced')
                        return 'y'
                    return 'n'

                self.run_migration(respond)
                self.assertIn('跳过删除', self.stdout.getvalue())
                self.assertTrue(self.old.is_file() and self.target.is_file())
                self.assertEqual(changed.read_bytes(), b'replaced')

    def test_engine_replaced_during_confirmation_is_preserved(self):
        def respond(prompt):
            if 'Engine' in prompt:
                self.engine.write_bytes(b'new engine')
                return 'y'
            return 'n'

        self.run_migration(respond)
        self.assertEqual(self.engine.read_bytes(), b'new engine')

    def test_migration_does_not_overwrite_target_created_during_prompt(self):
        def respond(prompt):
            if '改名' in prompt:
                self.target.write_bytes(b'other')
                return 'y'
            return 'n'

        self.run_migration(respond)
        self.assertEqual(self.old.read_bytes(), b'performance model')
        self.assertEqual(self.target.read_bytes(), b'other')


class ManifestTests(unittest.TestCase):
    """deploy.sh and the runtime packager share scripts/runtime-models.tsv;
    every model a packaged or built-in slot names must be in it."""

    def test_every_slot_model_is_in_the_manifest(self):
        import re
        rows = [line.split('\t') for line in (ROOT / 'scripts/runtime-models.tsv').read_text().splitlines()
                if line and not line.startswith('#')]
        self.assertTrue(all(len(r) == 6 for r in rows), rows)
        files = {r[2] for r in rows}
        conf = (ROOT / 'packaging/ubuntu24/runtime/animejanai.conf').read_text()
        names = set(re.findall(r'^chain_\d+_model_\d+_name=(.+)$', conf, re.M))
        builtin = (ROOT / 'src/aji_conf.cpp').read_text()
        names |= set(re.findall(r'^const char \*(?:HD_BAL|HD_PERF|SD) = "([^"]+)";', builtin, re.M))
        self.assertEqual(len(names), 8, names)
        self.assertEqual({n + '.onnx' for n in names} - files, set())
        for code in re.findall(r'^chain_\d+_rife_model=(\d+)$', conf, re.M):
            self.assertIn(f'rife/rife_v{code[0]}.{code[1:]}.onnx', files)
        self.assertTrue(all(re.fullmatch(r'[0-9a-f]{64}', row[3]) for row in rows))


class Response(io.BytesIO):
    def __init__(self, content, length=None):
        super().__init__(content)
        self.url = 'https://example.test/file'
        self.headers = {'Content-Length': str(len(content) if length is None else length)}


class ModelDownloadTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.destination = Path(self.temporary.name) / 'model.onnx'
        self.url = 'https://example.test/a.onnx'
        self.validator = patch.object(downloader, 'validate_onnx')
        self.validator.start()
        self.addCleanup(self.validator.stop)
        aria2_patch = patch.object(downloader.shutil, 'which', return_value=None)
        self.aria2 = aria2_patch.start()
        self.addCleanup(aria2_patch.stop)

    def request(self, content, url=None, length=None, expected=''):
        with patch.object(downloader.urllib.request.OpenerDirector, 'open', return_value=Response(content, length)) as mock:
            downloader.download(url or self.url, self.destination, expected=expected)
            return mock

    def test_partial_download_preserves_existing_model(self):
        self.destination.write_bytes(b'old')
        with self.assertRaises(RuntimeError):
            self.request(b'partial', length=100)
        self.assertEqual(self.destination.read_bytes(), b'old')
        self.assertEqual(list(self.destination.parent.glob('.aji-download-*')), [])

    def test_reuses_only_verified_matching_url(self):
        self.request(b'model-a')
        mock = self.request(b'model-b')
        mock.assert_not_called()
        self.request(b'model-b', url='https://example.test/b.onnx')
        self.assertEqual(self.destination.read_bytes(), b'model-b')

    def test_python_download_sends_cdn_compatible_user_agent(self):
        mock = self.request(b'model')
        request = mock.call_args.args[0]
        self.assertEqual(request.full_url, self.url)
        self.assertEqual(request.get_header('User-agent'), 'Mozilla/5.0')

    def fake_aria2(self, args, **kwargs):
        directory = next(arg.split('=', 1)[1] for arg in args if arg.startswith('--dir='))
        name = next(arg.split('=', 1)[1] for arg in args if arg.startswith('--out='))
        (Path(directory) / name).write_bytes(b'aria2-model')

    def test_aria2_preferred_and_validated_before_publish(self):
        self.aria2.return_value = '/usr/bin/aria2c'
        with patch.object(downloader.subprocess, 'run', side_effect=self.fake_aria2) as run:
            mock = self.request(b'python-model')
        mock.assert_not_called()
        self.assertEqual(self.destination.read_bytes(), b'aria2-model')
        self.assertEqual(run.call_args.args[0][-1], self.url)
        downloader.validate_onnx.assert_called_once()

    def test_aria2_failure_falls_back_to_python(self):
        self.aria2.return_value = '/usr/bin/aria2c'
        def fail(args, **kwargs):
            self.fake_aria2(args)
            raise subprocess.CalledProcessError(1, args)
        with patch.object(downloader.subprocess, 'run', side_effect=fail):
            mock = self.request(b'python-model')
        mock.assert_called_once()
        self.assertEqual(self.destination.read_bytes(), b'python-model')
        self.assertEqual(list(self.destination.parent.glob('.aji-download-*')), [])

    def test_invalid_aria2_download_preserves_existing_model(self):
        self.aria2.return_value = '/usr/bin/aria2c'
        self.destination.write_bytes(b'old-model')
        with patch.object(downloader.subprocess, 'run', side_effect=self.fake_aria2):
            with patch.object(downloader, 'validate_onnx', side_effect=ValueError('invalid ONNX')):
                with self.assertRaises(RuntimeError):
                    downloader.download(self.url, self.destination)
        self.assertEqual(self.destination.read_bytes(), b'old-model')

    def test_primary_failure_uses_mirror(self):
        mirror = 'https://mirror.test/model.onnx'
        with patch.object(downloader.urllib.request.OpenerDirector, 'open', side_effect=[
                downloader.urllib.error.HTTPError(self.url, 403, 'Forbidden', {}, None),
                Response(b'mirror-model')]) as mock:
            downloader.download(self.url, self.destination, mirror=mirror)
        self.assertEqual([call.args[0].full_url for call in mock.call_args_list], [self.url, mirror])
        self.assertEqual(self.destination.read_bytes(), b'mirror-model')

    def test_local_corruption_redownloads(self):
        self.request(b'model-a')
        self.destination.write_bytes(b'corrupt')
        mock = self.request(b'model-a')
        mock.assert_called_once()
        self.assertEqual(self.destination.read_bytes(), b'model-a')

    def test_hash_mismatch_cannot_publish(self):
        with self.assertRaises(RuntimeError):
            self.request(b'model-a', expected='0' * 64)
        self.assertFalse(self.destination.exists())

    def test_malformed_receipt_redownloads(self):
        self.destination.write_bytes(b'old')
        self.destination.with_name('model.onnx.download.json').write_text('[]')
        self.request(b'new')
        self.assertEqual(self.destination.read_bytes(), b'new')

    def test_rejects_http_and_https_downgrade(self):
        with self.assertRaises(ValueError):
            downloader.download('http://example.test/model', self.destination)
        with self.assertRaises(ValueError):
            downloader.HTTPSRedirect().redirect_request(None, None, 302, '', {}, 'http://example.test/model')

    def test_validation_failure_preserves_destination(self):
        self.destination.write_bytes(b'old')
        with patch.object(downloader, 'validate_onnx', side_effect=ValueError('invalid ONNX')):
            with self.assertRaises(RuntimeError):
                self.request(b'html response')
        self.assertEqual(self.destination.read_bytes(), b'old')


try:
    import onnx
except ImportError:
    onnx = None


@unittest.skipIf(onnx is None, 'install onnx for format validation tests')
class RealOnnxTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / 'model.onnx'

    def model(self):
        return onnx.helper.make_model(onnx.helper.make_graph(
            [onnx.helper.make_node('Identity', ['input'], ['output'])], 'test',
            [onnx.helper.make_tensor_value_info('input', onnx.TensorProto.FLOAT, [1])],
            [onnx.helper.make_tensor_value_info('output', onnx.TensorProto.FLOAT, [1])]))

    def test_valid_embedded_model(self):
        onnx.save(self.model(), self.path)
        downloader.validate_onnx(self.path)

    def test_local_import_validates_staged_copy_and_does_not_overwrite(self):
        onnx.save(self.model(), self.path)
        dest = self.path.parent / 'copy.onnx'
        downloader.import_local(self.path, dest)
        self.assertEqual(dest.read_bytes(), self.path.read_bytes())
        dest.write_bytes(b'keep')
        with self.assertRaises(FileExistsError):
            downloader.import_local(self.path, dest)
        self.assertEqual(dest.read_bytes(), b'keep')

    def test_local_import_rejects_real_external_weights(self):
        import numpy as np
        model = self.model()
        model.graph.initializer.append(
            onnx.numpy_helper.from_array(np.ones(2, dtype=np.float32), 'weights'))
        onnx.save_model(model, self.path, save_as_external_data=True,
                        location='weights.bin', size_threshold=0)
        onnx.checker.check_model(str(self.path))
        dest = self.path.parent / 'copy.onnx'
        with self.assertRaisesRegex(ValueError, 'embed all tensor data'):
            downloader.import_local(self.path, dest)
        self.assertFalse(dest.exists())
        self.assertFalse(list(dest.parent.glob('.aji-import-*')))

    def test_html_response_rejected(self):
        self.path.write_text('<html>error</html>')
        with self.assertRaises(ValueError):
            downloader.validate_onnx(self.path)

    def test_external_tensor_rejected_before_checker(self):
        model = self.model()
        tensor = model.graph.initializer.add()
        tensor.name = 'external'
        tensor.data_type = onnx.TensorProto.FLOAT
        tensor.dims.append(1)
        tensor.data_location = onnx.TensorProto.EXTERNAL
        tensor.external_data.add(key='location', value='/etc/passwd')
        self.path.write_bytes(model.SerializeToString())
        with self.assertRaisesRegex(ValueError, 'embed all tensor data'):
            downloader.validate_onnx(self.path)


if __name__ == '__main__':
    unittest.main()
