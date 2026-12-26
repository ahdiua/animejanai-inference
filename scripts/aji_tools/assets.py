"""Validate the shared model manifest and extract its RIFE files.

The packager runs this module directly. Reading or checking the manifest never
requires the model converter environment.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
from typing import NamedTuple


class Model(NamedTuple):
    group: str
    kind: str
    file: str
    sha: str
    url: str
    mirror: str


def digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            checksum.update(chunk)
    return checksum.hexdigest()


def matches(path, expected):
    try:
        return (path.is_file() and path.stat().st_size > 0 and
                digest(path) == expected)
    except OSError:
        return False


def load_manifest(path, groups=()):
    """Return no rows at all on malformed input, including unselected groups."""
    models = []
    names = set()
    for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        fields = line.split('\t')
        if len(fields) != 6:
            raise ValueError(f'{path}:{number} expected 6 columns')
        row = Model(*fields)
        if (not re.fullmatch(r'[a-z0-9_-]+', row.group)
                or row.kind not in ('onnx', 'apisr', 'rife')
                or not re.fullmatch(r'(?:rife/)?[A-Za-z0-9][A-Za-z0-9._+-]*[.]onnx', row.file)
                or (row.kind == 'rife') != row.file.startswith('rife/')
                or row.file in names
                or not re.fullmatch('[a-f0-9]{64}', row.sha)
                or (row.url != '-' if row.kind == 'apisr' else not re.fullmatch(r'https://\S+', row.url))
                or (row.mirror != '-' and not re.fullmatch(r'https://\S+', row.mirror))):
            raise ValueError(f'{path}:{number} invalid or duplicate model {row.file}')
        names.add(row.file)
        models.append(row)
    missing = set(groups) - {row.group for row in models}
    if not models or missing:
        raise ValueError(f'{path} empty manifest or missing groups {sorted(missing)}')
    return [row for row in models if not groups or row.group in groups]


def extract_rife(archive, filename, directory):
    name = Path(filename).name
    if shutil.which('7z'):
        subprocess.run(['7z', 'e', '-y', f'-o{directory}', archive, name],
                       stdout=subprocess.DEVNULL, check=True)
    else:
        import py7zr
        with py7zr.SevenZipFile(archive) as packed:
            packed.extract(path=directory, targets=[name])
    if not (directory / name).is_file() or (directory / name).is_symlink():
        raise ValueError(f'{archive} missing regular file {name}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--extract', nargs=3, metavar=('ARCHIVE', 'FILE', 'DIR'))
    args = parser.parse_args()
    try:
        rows = load_manifest(args.manifest)
        if args.extract:
            archive, name, directory = args.extract
            if not any(row.kind == 'rife' and row.file == name for row in rows):
                parser.error('unknown RIFE model')
            extract_rife(Path(archive), name, Path(directory))
        else:
            for row in rows:
                print('\t'.join(row))
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        parser.error(str(error))
