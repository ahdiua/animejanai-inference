#!/usr/bin/env python3
"""CPU-only tests for the interactive wizard, task snapshots and runtime launcher."""
import contextlib
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from aji_tools import wizard
from aji_tools.commands import Clip, Layout, Options, write_batch
from aji_tools.common import ToolError
from aji_tools.profiles import Chain, ProfileTool, Video


def video(path, width=1920, height=1080, fps='24000/1001'):
    return Video(Path(path), 0, width, height, fps, 1000, 'h264', 60.0)


class OutputPathTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='aji-output-test-')
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.inputs = [str(self.directory / f'episode [{i:02d}].mkv') for i in range(25)]

    def select(self, answers, inputs=None, clip=None, rife=False, upscale=True, expected=0):
        videos = [video(path) for path in (self.inputs if inputs is None else inputs)]
        chain = Chain(1, upscale, 'rife_v4.26' if rife else '', 4, 1)
        values = iter(answers.splitlines() + ['NEXT_STEP'])
        with patch('builtins.input', side_effect=values), contextlib.redirect_stdout(io.StringIO()):
            if expected:
                with self.assertRaises(ToolError) as error:
                    wizard.select_outputs(videos, [chain] * len(videos), clip)
                return str(error.exception)
            outputs, overwrite = wizard.select_outputs(videos, [chain] * len(videos), clip)
        self.assertEqual(next(values), 'NEXT_STEP')
        return list(map(str, outputs)), '--overwrite' if overwrite else ''

    def test_batch_default_needs_one_path_answer(self):
        outputs, overwrite = self.select('\n\n')
        self.assertEqual(outputs, [str(Path(p).with_suffix('')) + '_upscaled.mkv' for p in self.inputs])
        self.assertEqual(overwrite, '--overwrite')

    def test_batch_custom_directory_is_created_for_all_videos(self):
        target = self.directory / "输出 [A&B] 'quoted' $literal" / 'new'
        outputs, overwrite = self.select(f'"{target}"\nn\n')
        self.assertTrue(target.is_dir())
        self.assertEqual(outputs, [str(target / (Path(p).stem + '_upscaled.mkv')) for p in self.inputs])
        self.assertEqual(overwrite, '')

    def test_default_preserves_each_input_directory(self):
        inputs = [str(self.directory / folder / 'episode.mkv') for folder in ('a', 'b')]
        outputs, _ = self.select('\n\n', inputs=inputs)
        self.assertEqual(outputs, [str(Path(p).with_suffix('')) + '_upscaled.mkv' for p in inputs])

    def test_processing_suffixes(self):
        for clip in (0, 1):
            for rife, upscale in ((0, 1), (1, 0), (1, 1)):
                with self.subTest(clip=clip, rife=rife, upscale=upscale):
                    settings = Clip('0', '120') if clip else None
                    suffix = ('_clip_120s' if clip else '') + ('_rife4x' if rife else '')
                    suffix += ('_upscaled' if upscale else '') + '.mkv'
                    outputs, _ = self.select('\n\n', clip=settings, rife=rife, upscale=upscale)
                    self.assertEqual(outputs, [str(Path(p).with_suffix('')) + suffix for p in self.inputs])

    def test_single_video_can_still_choose_a_filename(self):
        target = self.directory / 'custom name.mkv'
        outputs, _ = self.select(f'{target}\n\n', inputs=self.inputs[:1])
        self.assertEqual(outputs, [str(target)])

    def test_batch_rejects_duplicate_output_names(self):
        inputs = [str(self.directory / folder / 'episode.mkv') for folder in ('a', 'b')]
        target = self.directory / 'combined'
        message = self.select(f'{target}\n', inputs=inputs, expected=1)
        self.assertIn('输出冲突', message)
        self.assertFalse(target.exists())

    def test_rejects_output_overwriting_an_input(self):
        inputs = [str(self.directory / name) for name in ('episode.mkv', 'episode_upscaled.mkv')]
        self.assertIn('输出冲突', self.select('\n', inputs=inputs, expected=1))

    def test_rejects_file_as_batch_directory(self):
        target = self.directory / 'existing.mkv'
        target.touch()
        self.assertIn('不是文件夹', self.select(f'{target}\n', expected=1))


class ProfileTests(unittest.TestCase):
    """Every profile runs through a conf slot; customizations go to a task conf."""
    MODELS = ('2x_AnimeJaNai_HD_V3.1_Performance_SPANF3_b5f48_unshuffle_fp16',
              '2x_AnimeJaNai_SD_V1beta34_Compact_1x3xHxW_dyn-HW_strong_fp16_op21_dynamo',
              'RealESRGAN_x4plus_anime_6B', '4x_Custom')

    @classmethod
    def setUpClass(cls):
        # Exercise exactly the same parser and selector as the CUDA backend,
        # including on CPU-only CI runners with no pre-existing build tree.
        cls.temp_build = tempfile.TemporaryDirectory(prefix='aji-profile-build-')
        cls.addClassCleanup(cls.temp_build.cleanup)
        cls.profile = Path(cls.temp_build.name) / 'aji_profile'
        flags = subprocess.check_output(
            ['pkg-config', '--cflags', '--libs', 'libavformat', 'libavcodec', 'libavutil'],
            text=True)
        subprocess.run(['c++', '-std=c++17', str(ROOT / 'src/aji_profile.cpp'),
                        str(ROOT / 'src/aji_conf.cpp'), '-o', str(cls.profile),
                        *shlex.split(flags)], check=True, timeout=90)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='aji-profile-test-')
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.models = self.directory / 'my models'
        (self.models / 'rife').mkdir(parents=True)
        for name in self.MODELS:
            (self.models / f'{name}.onnx').write_text('fake')
        (self.models / 'rife/rife_v4.26.onnx').write_text('fake')
        self.argv_file = self.directory / 'argv.json'
        self.base = self.directory / 'base.conf'
        shutil.copyfile(ROOT / 'packaging/ubuntu24/runtime/animejanai.conf', self.base)
        self.encoder = self.directory / 'fake_encode'
        self.encoder.write_text('#!/usr/bin/env python3\nimport json, sys\n'
                                + f'open({str(self.argv_file)!r}, "w").write(json.dumps(sys.argv[1:]))\n')
        self.encoder.chmod(0o755)

        (self.directory / 'scripts').mkdir()
        shutil.copyfile(ROOT / 'scripts/encode-env.sh', self.directory / 'scripts/encode-env.sh')
        self.tool = ProfileTool(self.profile, self.base, self.models, os.environ)
        self.layout = Layout(self.directory, self.encoder, self.base, self.models,
                             Path('/opt/trt/trtexec'), (), (self.directory / 'lib',))

    def generate(self, answers, expected=0, *, videos=None, native_off=False, clip=None,
                 audio=True, subs=True, env=None, preload=None, quality='-level 3'):
        videos = videos or [video(self.directory / 'in.mkv')]
        with patch('builtins.input', side_effect=answers.splitlines()), contextlib.redirect_stdout(io.StringIO()):
            if expected:
                with self.assertRaises(ToolError) as error:
                    wizard.select_profile(self.tool, videos)
                return str(error.exception), None
            profile, _, depth = wizard.select_profile(self.tool, videos)
        if native_off:
            profile.global_settings['native'] = 'off'
        options = Options('ffv1', quality, 'cpu', 'yuv420p10', True, audio, subs,
                          depth=depth, clip=clip, preload=preload)
        script, conf, _ = write_batch(self.layout, videos, [self.directory / 'out.mkv'], profile, options)
        result = subprocess.run(['bash', script], capture_output=True, text=True, timeout=20, env=env)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        args = json.loads(self.argv_file.read_text())
        self.assertEqual(conf, Path(self.value(args, '--conf')))
        self.assertEqual(conf.parent, self.directory)
        self.assertRegex(conf.name, r'^run_encode\.\w{8}\.conf$')
        return args, conf.read_text()

    @staticmethod
    def value(args, option):
        return args[args.index(option) + 1]

    def test_builtin_slot_uses_a_snapshot_of_the_base_conf(self):
        args, task_conf = self.generate('3\nn\n')
        self.assertEqual(self.value(args, '--slot'), '1003')
        self.assertIn('[slot_1003]', task_conf)
        self.assertEqual(self.value(args, '--model-dir'), str(self.models))
        self.assertEqual(self.value(args, '--rife-model-dir'), str(self.models / 'rife'))
        self.assertEqual(self.value(args, '--trtexec'), '/opt/trt/trtexec')
        for removed in ('--engine', '--max-width', '--rife-model', '--rife-factor', '--rife-order'):
            self.assertNotIn(removed, args)
        self.assertIn('config_version=2', task_conf)

    def test_custom_rife_on_a_builtin_slot_writes_a_task_conf(self):
        args, task_conf = self.generate('3\ny\n1\n2\n2\n0.2\n')
        self.assertEqual(self.value(args, '--slot'), '9001')
        self.assertIn('[slot_9001]', task_conf)
        self.assertIn('config_version=2', task_conf)
        # each built-in chain keeps its own model and gets the same RIFE keys
        for chain in (1, 2):
            for line in (f'chain_{chain}_rife=yes', f'chain_{chain}_rife_model=426',
                         f'chain_{chain}_rife_factor_numerator=5',
                         f'chain_{chain}_rife_factor_denominator=2',
                         f'chain_{chain}_rife_before_upscale=no',
                         f'chain_{chain}_rife_scene_detect_threshold=0.2'):
                self.assertIn(line + '\n', task_conf)
        self.assertIn('chain_1_model_1_name=' + self.MODELS[0] + '\n', task_conf)
        self.assertIn('chain_2_model_1_name=' + self.MODELS[1] + '\n', task_conf)

    def test_custom_4x_model_adds_pipeline_depth(self):
        args, task_conf = self.generate('14\n1\nn\n')
        self.assertEqual(self.value(args, '--slot'), '9001')
        self.assertEqual(self.value(args, '--pipeline-depth'), '2')
        self.assertIn('chain_1_model_1_name=4x_Custom\n', task_conf)

    def test_slot_2006_runs_from_the_packaged_conf(self):
        args, task_conf = self.generate('9\nn\n')
        self.assertEqual(self.value(args, '--slot'), '2006')
        self.assertEqual(self.value(args, '--pipeline-depth'), '2')
        self.assertIn('config_version=2', task_conf)

    def test_missing_model_stops_generation(self):
        output, _ = self.generate('10\n', expected=1)
        self.assertIn('rife_v4.25.onnx', output)
        self.assertFalse((self.directory / 'run_encode.sh').exists())

    def test_tensorrt_comparison_writes_native_off(self):
        args, task_conf = self.generate('3\nn\n', native_off=True)
        self.assertEqual(self.value(args, '--slot'), '1003')
        self.assertIn('native=off\n', task_conf)
        self.assertIn('[slot_1003]', task_conf)

    def test_sharp_and_global_settings_survive_custom_interpolation(self):
        sharp = self.MODELS[0].replace('V3.1_', 'V3.1Sharp1_')
        (self.models / (sharp + '.onnx')).write_text('sharp')
        (self.models / (self.MODELS[0] + '.onnx')).unlink()
        self.base.write_text('[ Global ]\n performance_preset = SHARP\nNative = off\n'
                             'reuse_held_frames = no\n')
        args, conf = self.generate('3\ny\n1\n2\n2\n0.2\n')
        self.assertIn('chain_1_model_1_name=' + sharp + '\n', conf)
        self.assertIn('native=off\n', conf)
        self.assertIn('reuse_held_frames=no\n', conf)
        # Read the generated slot back with the actual C++ parser.
        result = self.check_slot(args)
        self.assertEqual(result, '1 1 rife_v4.26 5 2')
        self.assertEqual(self.check_slot(args, '0 640 360 24/1 1000'), '2 1 rife_v4.26 5 2')

    def check_slot(self, args, probe='0 1920 1080 24/1 1000'):
        return subprocess.check_output([self.profile, 'check', self.value(args, '--conf'),
                                        self.value(args, '--slot'), self.models,
                                        self.models / 'rife', probe], text=True).strip()

    def test_custom_slot_preserves_precision_and_enhanced_detection(self):
        self.base.write_text('[global]\nnative=on\n[slot_2002]\nnative_span_precision = fp8\n'
                             'chain_2_model_1_name = 4x_Custom\nchain_2_max_fps = 32\n'
                             'chain_2_rife_scene_detect_enhanced = YES\n'
                             'chain_2_rife_ensemble=yes\nchain_2_rife=no\n')
        args, conf = self.generate('5\ny\n1\n1\n1\n0.1\n')
        for line in ('native_span_precision=fp8', 'chain_2_rife_scene_detect_enhanced=YES',
                     'chain_2_max_fps=32', 'chain_2_rife_before_upscale=yes', 'native=on'):
            self.assertIn(line + '\n', conf)
        self.assertNotIn('rife_ensemble=yes', conf)
        self.assertEqual(self.check_slot(args), '2 1 rife_v4.26 2 1')

    def test_snapshot_survives_regeneration(self):
        first, original = self.generate('3\ny\n1\n2\n2\n0.2\n')
        second, updated = self.generate('3\ny\n1\n3\n1\n0.5\n')
        self.assertNotEqual(self.value(first, '--conf'), self.value(second, '--conf'))
        self.assertNotEqual(original, updated)
        self.assertEqual(Path(self.value(first, '--conf')).read_text(), original)

    def test_no_chain_blocks_the_whole_batch_and_lists_bad_inputs(self):
        videos = [video('ok.mkv', 640, 360), video('fast.mkv', 256, 144, '60/1'),
                  video('toolarge.mkv', 3840, 2160)]
        output, _ = self.generate('3\ny\n', expected=1, videos=videos)
        for name in ('fast.mkv', 'toolarge.mkv'):
            self.assertIn(name, output)
        self.assertFalse((self.directory / 'run_encode.sh').exists())

    def test_checks_only_active_models_and_matches_padded_stream(self):
        (self.models / (self.MODELS[1] + '.onnx')).unlink()
        args, _ = self.generate('3\nn\n', videos=[video('odd.mkv', 1279, 719, '31/1')])
        self.assertEqual(self.check_slot(args, '0 1279 719 31/1 1000'), '1 1 - 1 1')

    def test_unit_rife_needs_no_model_but_invalid_factor_fails(self):
        base = '[slot_2002]\nchain_1_model_1_name = 4x_Custom\nchain_1_rife = YES\n'
        self.base.write_text(base)
        args, _ = self.generate('5\nn\n')
        self.assertEqual(self.check_slot(args), '1 1 - 1 1')
        self.base.write_text(base + 'chain_1_rife_factor_denominator=0\n')
        output, _ = self.generate('5\n', expected=1)
        self.assertIn('invalid RIFE factor', output)

    def test_disabled_upscaler_and_rife_only(self):
        self.base.write_text('[slot_2026]\nchain_1_model_1_name = absent\n'
                             'chain_1_upscale = No\nchain_1_rife = yes\n'
                             'chain_1_rife_model = 426\nchain_1_rife_factor_numerator = 2\n')
        args, _ = self.generate('11\n')
        self.assertEqual(self.check_slot(args), '1 0 rife_v4.26 2 1')
        args, _ = self.generate('15\n1\n2\n0.2\n')
        self.assertEqual(self.check_slot(args), '1 0 rife_v4.26 5 2')

    def test_no_effect_chain_is_rejected(self):
        self.base.write_text('[slot_2026]\nchain_1_rife=yes\nchain_1_upscale=no\n')
        output, _ = self.generate('11\n', expected=1)
        self.assertIn('no active model', output)

    def test_packaged_wizard_from_another_directory_with_only_runtime_files(self):
        # Package exactly the modules used in CI, then use a synthetic input
        # and a recording encoder to exercise the public shell entry point.
        stage = self.directory / 'runtime [test]'
        (stage / 'build').mkdir(parents=True)
        (stage / 'bin').mkdir()
        (stage / 'lib').mkdir()
        (stage / 'bin/trtexec.real').symlink_to('/bin/false')
        (stage / 'bin/ffmpeg.real').symlink_to(shutil.which('ffmpeg'))
        (stage / 'build/aji_profile').symlink_to(self.profile)
        (stage / 'build/aji_encode').symlink_to(self.encoder)
        (stage / 'onnx').symlink_to(self.models)
        env = {'HOME': str(self.directory), 'PATH': os.environ['PATH'],
               'PROJECT_ROOT': str(ROOT), 'SCRIPT_DIR': str(ROOT / 'scripts'),
               'STAGE_ROOT': str(stage), 'PYTHONNOUSERSITE': '1'}
        subprocess.run(['bash', '-eu', '-c', 'source "$SCRIPT_DIR/runtime-inputs.sh"; stage_launchers'],
                       env=env, check=True)
        source = self.directory / 'sample $1.mkv'
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=size=128x96:rate=5',
                        '-frames:v', '2', '-c:v', 'ffv1', source], check=True, timeout=15)
        # Slot 1003, no RIFE, full video, default path, FFV1, CPU decode.
        answers = ['3', 'n', '1', '', '', '6', '1', '3', '1', '', '', '', '', '']
        result = subprocess.run([stage / 'generate_cmd.sh', source], cwd=self.directory, env=env,
                                input='\n'.join(answers) + '\n', capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse(self.argv_file.exists())
        script = stage / 'run_encode.sh'
        subprocess.run(['bash', script], cwd=self.directory, env=env, check=True, capture_output=True)
        args = json.loads(self.argv_file.read_text())
        self.assertEqual(self.value(args, '--model-dir'), str(stage / 'onnx'))
        self.assertEqual(self.value(args, '--input'), str(source))
        self.assertEqual(self.value(args, '--vquality'), '-level 3')
        self.assertEqual(self.value(args, '--trtexec'), str(stage / 'bin/trtexec.real'))
        self.assertFalse(list(stage.rglob('__pycache__')))

    def test_clip_preserves_track_selection_languages_and_attachments(self):
        sub = self.directory / 'test.srt'
        sub.write_text('1\n00:00:00,050 --> 00:00:00,500\nSubtitle\n')
        font = self.directory / 'font.ttf'
        font.write_bytes(b'font attachment')
        video = self.directory / 'in.mkv'
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
                        'testsrc2=size=128x96:rate=5:duration=1', '-f', 'lavfi',
                        '-i', 'sine=duration=1', '-i', sub, '-map', '1:a', '-map', '0:v',
                        '-map', '1:a', '-map', '2:s', '-map', '2:s', '-c:v', 'ffv1',
                        '-c:a', 'pcm_s16le', '-c:s', 'srt', '-metadata:s:a:0', 'language=jpn',
                        '-metadata:s:a:1', 'language=eng', '-metadata:s:s:0', 'language=chi',
                        '-metadata:s:s:1', 'language=fra', '-attach', font, '-metadata:s:t',
                        'mimetype=application/x-truetype-font', video], check=True, timeout=15)
        # Save the file that the generated script actually hands off to aji_encode.
        clip = self.directory / 'clip.mkv'
        with self.encoder.open('a') as f:
            f.write(f'import shutil\nshutil.copyfile(sys.argv[2], {str(clip)!r})\n')
        info = self.tool.probe(video)
        self.assertEqual(info.stream, 1)
        for audio, subs in [(True, True), (True, False), (False, True), (False, False)]:
            with self.subTest(audio=audio, subs=subs):
                self.generate('3\nn\n', videos=[info], clip=Clip('0', '1'), audio=audio, subs=subs)
                tracks = json.loads(subprocess.check_output(
                    ['ffprobe', '-v', 'error', '-show_streams', '-of', 'json', clip]))['streams']
                self.assertEqual([t['codec_type'] for t in tracks],
                                 ['video'] + ['audio'] * (2 * audio) +
                                 ['subtitle', 'subtitle', 'attachment'] * subs)
                self.assertEqual([t['tags']['language'] for t in tracks
                                  if t['codec_type'] in ('audio', 'subtitle')],
                                 ['jpn', 'eng'] * audio + ['chi', 'fra'] * subs)
                if subs:
                    self.assertEqual(tracks[-1]['tags']['filename'], font.name)

    def test_software_encode_skips_patch_and_cleans_library_path(self):
        patch = self.directory / 'dummy.so'
        patch.touch()
        env_file = self.directory / 'encoder-env'
        with self.encoder.open('a') as f:
            f.write(f'import os\nopen({str(env_file)!r}, "w").write(json.dumps(dict(os.environ)))\n')
        env = {**os.environ, 'LD_LIBRARY_PATH': ':/tmp::/tmp:'}
        env.pop('LD_PRELOAD', None)
        self.generate('3\nn\n', env=env, preload=patch)
        env = json.loads(env_file.read_text())
        self.assertNotIn('LD_PRELOAD', env)
        self.assertNotIn('', env['LD_LIBRARY_PATH'].split(':'))
        self.assertEqual(env['LD_LIBRARY_PATH'].split(':').count('/tmp'), 1)
        self.assertNotIn('check_nvenc_and_patch', (self.directory / 'run_encode.sh').read_text())

    def test_rife_model_codes_round_trip(self):
        cases = [
            ('426', 'no', 'rife_v4.26'),
            ('426', 'yes', 'rife_v4.26_ensemble'),
            ('4261', 'no', 'rife_v4.26_lite'),
            ('4121', 'yes', 'rife_v4.12_lite_ensemble'),
            ('4262', 'no', 'rife_v4.26_heavy'),
            ('46', 'no', 'rife_v4.6'),
        ]
        invalid = ('rife_v4.26_heavy_ensemble', 'rife_v4.25_heavy', 'rife_v4.6_lite', 'rife_vx')
        for name in [*(row[2] for row in cases), *invalid]:
            (self.models / 'rife' / (name + '.onnx')).touch()
        actual = {(str(m.code), 'yes' if m.ensemble else 'no', m.name) for m in self.tool.rife_models()}
        self.assertEqual(actual, set(cases))

    def test_user_text_round_trips_as_one_argument(self):
        name = self.directory / """quoted ' $HOME $(exit 1) [01].mkv"""
        quality = "-cq 20 'a b' $(exit 1)"
        args, _ = self.generate('3\nn\n', videos=[video(name)], quality=quality)
        self.assertEqual(self.value(args, '--input'), str(name))
        self.assertEqual(self.value(args, '--vquality'), quality)

    def test_failed_script_publish_leaves_previous_job_intact(self):
        script = self.directory / 'run_encode.sh'
        script.write_text('existing')
        with patch.object(Path, 'replace', side_effect=PermissionError('denied')):
            with self.assertRaises(PermissionError):
                self.generate('3\nn\n')
        self.assertEqual(script.read_text(), 'existing')
        self.assertEqual(list(self.directory.glob('run_encode.*.conf')), [])

    def test_encoder_choices_do_not_offer_unsupported_nvenc_444(self):
        for codec in ('h264_nvenc', 'hevc_nvenc', 'ffv1'):
            with self.subTest(codec=codec), \
                    patch.object(wizard, 'select_encoder', return_value=(codec, '')), \
                    patch.object(wizard, 'NVENC_FIX', self.directory / 'absent'), \
                    patch('builtins.input', return_value=''), contextlib.redirect_stdout(io.StringIO()) as out:
                options, _ = wizard.select_options(self.layout, None, False, None)
                self.assertEqual('yuv444p10' in out.getvalue(), codec == 'ffv1')
                self.assertEqual(options.pixel_format, 'yuv420p' if codec == 'h264_nvenc' else 'yuv420p10')

    def test_explicit_tool_missing_is_an_error(self):
        with self.assertRaises(ToolError):
            Layout.discover(self.directory, trtexec=self.directory / 'missing-tool')

    def test_split_count_uses_gpu_or_runtime_fallback(self):
        with patch.object(shutil, 'which', return_value='nvidia-smi'):
            for model, split in [('RTX 5090, 12.0', 3), ('RTX 4070, 8.9', 2)]:
                with patch.object(wizard, 'text', return_value=model):
                    self.assertEqual(wizard.nvenc_split(self.directory), split)
        (self.directory / 'lib').mkdir()
        (self.directory / 'lib/libnvinfer_builder_resource_sm120.so.11').touch()
        with patch.object(shutil, 'which', return_value=None):
            self.assertEqual(wizard.nvenc_split(self.directory), 3)


class RuntimeLauncherTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='aji-runtime-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / 'build').mkdir()
        self.launcher = self.root / 'aji_encode'
        shutil.copyfile(ROOT / 'packaging/ubuntu24/runtime/aji_encode', self.launcher)
        binary = self.root / 'build/aji_encode'
        binary.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
        binary.chmod(0o755)

    def launch(self, *args, slot=''):
        result = subprocess.check_output(['bash', self.launcher, *args], text=True,
                                         env={**os.environ, 'AJI_SLOT': slot})
        return result.splitlines()

    def test_defaults_are_per_argument(self):
        args = self.launch('--model-dir', '/custom models', '--rife-model-dir', '/rife',
                           '--trtexec', '/manual')
        for key, value in [('--conf', str(self.root / 'animejanai.conf')), ('--slot', '1003'),
                           ('--model-dir', '/custom models'), ('--rife-model-dir', '/rife'),
                           ('--trtexec', '/manual')]:
            self.assertEqual(args.count(key), 1)
            self.assertEqual(args[args.index(key) + 1], value)

    def test_custom_conf_and_slot_precedence(self):
        for default, explicit, expected in [('', [], '1003'), ('3026', [], '3026'),
                                            ('3026', ['--slot', '2005'], '2005')]:
            args = self.launch('--conf', '/custom', *explicit, slot=default)
            self.assertEqual(args.count('--conf'), 1)
            self.assertEqual(args.count('--slot'), 1)
            self.assertEqual(args[args.index('--slot') + 1], expected)

    def test_engine_mode_has_no_conf_mode_defaults(self):
        args = ['--engine', 'manual.engine', '--max-width', '256', '--max-height', '144']
        self.assertEqual(self.launch(*args, slot='3026'), args)


if __name__ == '__main__':
    unittest.main()
