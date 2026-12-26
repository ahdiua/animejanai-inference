"""Bridge to aji_profile. C++ owns INI semantics, model names and chain selection."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from .common import ToolError, text


CUSTOM_SLOT = 9001


@dataclass(frozen=True)
class Video:
    path: Path
    stream: int
    width: int
    height: int
    fps: str
    time_base_den: int
    codec: str
    seconds: float

    def probe_fields(self):
        return f'{self.stream} {self.width} {self.height} {self.fps} {self.time_base_den}'


@dataclass(frozen=True)
class Chain:
    index: int
    upscale: bool
    rife: str
    num: int
    den: int

    @property
    def suffix(self):
        factor = str(self.num) if self.den == 1 else f'{self.num}-{self.den}'
        return (f'_rife{factor}x' if self.rife else '') + ('_upscaled' if self.upscale else '')


@dataclass(frozen=True)
class RifeModel:
    name: str
    code: int
    ensemble: bool


@dataclass
class Profile:
    slot: int
    global_settings: dict[str, str]
    settings: dict[str, str]

    def as_ini(self):
        def lines(section):
            return ''.join(f'{key}={value}\n' for key, value in section.items())

        return f'[global]\n{lines(self.global_settings)}\n[slot_{self.slot}]\n{lines(self.settings)}'

    def add_rife(self, model, factor, before, threshold):
        self.slot = CUSTOM_SLOT
        # Change only options displayed by the wizard. Keep enhanced scene
        # detection, model precision, and other settings in every chain.
        prefixes = {m[0] for key in self.settings if (m := re.match(r'chain_[0-9]+_', key))}
        for prefix in sorted(prefixes):
            self.settings.update({
                prefix + 'rife': 'yes',
                prefix + 'rife_model': str(model.code),
                prefix + 'rife_ensemble': 'yes' if model.ensemble else 'no',
                prefix + 'rife_factor_numerator': str(factor[0]),
                prefix + 'rife_factor_denominator': str(factor[1]),
                prefix + 'rife_before_upscale': 'yes' if before else 'no',
                prefix + 'rife_scene_detect_threshold': threshold,
            })


class ProfileTool:
    def __init__(self, binary, conf, models, env):
        self.binary = binary
        self.conf = conf
        self.models = models
        self.env = env

    def call(self, *args, stdin=None):
        return text([self.binary, *args], env=self.env, stdin=stdin)

    def probe(self, path):
        try:
            index, w, h, fps, tb, codec, seconds = self.call('probe', path).split()
            return Video(path, int(index), int(w), int(h), fps, int(tb), codec, float(seconds))
        except (ToolError, ValueError) as error:
            raise ToolError(f'无法读取视频 {path}，{error}') from error

    def snapshot(self, slot):
        # aji_conf_load exports exactly two normalized sections, or just
        # [global] for a custom model. No parsing of the user's INI in Python.
        globals_, settings = {}, {}
        current = globals_
        for line in self.call('snapshot', self.conf, str(slot)).splitlines():
            if line == '[global]':
                continue
            if line == f'[slot_{slot}]':
                current = settings
                continue
            key, separator, value = line.partition('=')
            if not separator:
                raise ToolError(f'aji_profile 返回了无效的配置行 {line!r}')
            current[key] = value
        return Profile(slot or CUSTOM_SLOT, globals_, settings)

    def custom_models(self):
        known = set(self.call('models', self.conf).splitlines())
        return sorted(p.stem for p in self.models.glob('*.onnx') if p.is_file()
                      and p.stem not in known and not any(c in p.name for c in '\n\r'))

    def rife_models(self):
        result = []
        for line in self.call('rife-models', self.models / 'rife').splitlines():
            code, ensemble, name = line.split()
            result.append(RifeModel(name, int(code), ensemble == '1'))
        return result

    def check(self, profile, videos):
        chains, failures = [], []
        conf = profile.as_ini()
        for video in videos:
            try:
                result = self.call('check', '/dev/stdin', str(profile.slot), self.models,
                                   self.models / 'rife', video.probe_fields(), stdin=conf)
                index, upscale, rife, num, den = result.split()
                chains.append(Chain(int(index), upscale == '1', '' if rife == '-' else rife,
                                    int(num), int(den)))
            except (ToolError, ValueError) as error:
                failures.append(f'{video.path}（{video.width}×{video.height}，{video.fps} fps）{error}')
        if failures:
            raise ToolError(f'Slot {profile.slot} 无法处理以下输入，未生成任务。\n' + '\n'.join(failures))
        return chains
