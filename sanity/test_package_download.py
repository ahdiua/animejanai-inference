#!/usr/bin/env python3
"""Exercise the packager's download function without network or system changes."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
import urllib.parse


ROOT = Path(__file__).resolve().parents[1]
HELPERS = r"""
SCRIPT_DIR="$AJI_TEST_ROOT/scripts"
source "$SCRIPT_DIR/runtime-versions.sh"
source "$SCRIPT_DIR/runtime-inputs.sh"
"""


class PackageDownloadTests(unittest.TestCase):
    def run_download(self, url, failures=0, empty=False):
        with tempfile.TemporaryDirectory(prefix='aji-package-test-') as directory:
            root = Path(directory)
            destination = root / 'model archive.7z'
            destination.write_bytes(b'existing archive')
            script = HELPERS + r'''
sleep() { printf '%s\n' "$1" >> "$TEST_DIR/delays"; }
curl() {
    local output='' previous='' arg
    for arg; do
        if [[ "$previous" == --output ]]; then output="$arg"; fi
        previous="$arg"
    done
    printf '%s\n' "${@: -1}" >> "$TEST_DIR/urls"
    calls=$((calls + 1))
    if ((calls <= FAILURES)); then
        printf partial > "$output"
        return 22
    fi
    if [[ "$EMPTY" == 1 ]]; then
        : > "$output"
    else
        printf complete > "$output"
    fi
}
calls=0
download "$URL" "$TEST_DIR/model archive.7z"
'''
            result = subprocess.run(
                ['bash', '--noprofile', '--norc', '-euo', 'pipefail', '-c', script],
                env={**os.environ, 'AJI_TEST_ROOT': str(ROOT), 'TEST_DIR': directory, 'URL': url,
                     'FAILURES': str(failures), 'EMPTY': str(int(empty))},
                capture_output=True, text=True, timeout=10,
            )
            urls = (root / 'urls').read_text().splitlines()
            delays = (root / 'delays').read_text().splitlines() if (root / 'delays').exists() else []
            self.assertFalse(Path(str(destination) + '.part').exists())
            return result, urls, delays, destination.read_bytes()

    def test_success_needs_no_retry(self):
        url = 'https://example.test/model.7z'
        result, urls, delays, data = self.run_download(url)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(urls, [url])
        self.assertEqual(delays, [])
        self.assertEqual(data, b'complete')

    def test_gateway_failures_refresh_github_url_and_back_off(self):
        url = 'https://github.com/owner/repo/releases/download/models/rife.7z?download=1'
        result, urls, delays, data = self.run_download(url, failures=2)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(urls[0], url)
        self.assertEqual(len(set(urls)), 3)
        for retry in urls[1:]:
            query = urllib.parse.parse_qs(urllib.parse.urlsplit(retry).query)
            self.assertEqual(query['download'], ['1'])
            self.assertIn('aji_retry', query)
        self.assertEqual(delays, ['5', '10'])
        self.assertEqual(data, b'complete')

    def test_exhausted_retries_preserve_existing_archive(self):
        url = 'https://example.test/model.7z?signature=unchanged'
        result, urls, delays, data = self.run_download(url, failures=5)
        self.assertEqual(result.returncode, 22)
        self.assertEqual(urls, [url] * 5)
        self.assertEqual(delays, ['5', '10', '20', '40'])
        self.assertEqual(data, b'existing archive')
        self.assertIn(url, result.stderr)

    def test_empty_response_cannot_replace_existing_archive(self):
        result, urls, _, data = self.run_download('https://example.test/model.7z', empty=True)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(len(urls), 5)
        self.assertEqual(data, b'existing archive')


class PackageInputTests(unittest.TestCase):
    def run_script(self, command, expected=0, **env):
        with tempfile.TemporaryDirectory() as temp:
            result = subprocess.run(
                ['bash', '-euo', 'pipefail', '-c', HELPERS + command],
                env={**os.environ, 'AJI_TEST_ROOT': str(ROOT), 'TEST_DIR': temp,
                     'CHECK_ONLY': '0', 'GPU_ARCH': '89', **env},
                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        return result

    def test_release_targets_share_versions_and_set_both_architectures(self):
        script = """
runtime_inputs
printf '%s\\n' "${arch_options[@]}" "${build_packages[@]}" "$FFMPEG_TAR_N81_URL" "$FFMPEG_N81_SHA256"
"""
        pins = []
        for arch in ('89', '120'):
            args = self.run_script(script, GPU_ARCH=arch).stdout.splitlines()
            self.assertEqual(args[:2], [f'-DCMAKE_CUDA_ARCHITECTURES={arch}-real',
                                       f'-DAJI_NATIVE_CUDA_ARCHITECTURES={arch}-real'])
            self.assertTrue(all('=' in spec for spec in args[2:-2]))
            self.assertNotIn('latest', args[-2])
            self.assertRegex(args[-1], r'^[0-9a-f]{64}$')
            pins.append(args[2:])
        self.assertEqual(pins[0], pins[1])

    def test_missing_or_wrong_package_version_is_fatal(self):
        for result in ('return 1', 'echo wrong'):
            with self.subTest(result=result):
                response = self.run_script(f"""
runtime_inputs
dpkg-query() {{ {result}; }}
installed_packages
""", 1)
                self.assertIn('Expected cuda-nvcc', response.stderr)

    def test_wrong_archive_digest_is_fatal(self):
        result = self.run_script("""
download() { echo broken > "$2"; }
download_pinned "$FFMPEG_TAR_N81_URL" "$TEST_DIR/ffmpeg" "$FFMPEG_N81_SHA256"
""", 1)
        self.assertIn('SHA256 mismatch', result.stderr)

    def test_corrupt_local_apisr_is_fatal(self):
        result = self.run_script(r"""
MODEL_ROWS=$(python3 -B "$SCRIPT_DIR/aji_tools/assets.py" "$SCRIPT_DIR/runtime-models.tsv")
LOCAL_MODELS_DIR="$TEST_DIR"
STAGE_ROOT="$TEST_DIR/stage"
download() { exit 99; }
while IFS=$'\t' read -r group kind file sha url mirror; do
    if [[ "$kind" == apisr ]]; then
        printf corrupt > "$TEST_DIR/$file"
        stage_model "$kind" "$file" "$sha" "$url" "$mirror"
    fi
done <<< "$MODEL_ROWS"
""", 1)
        self.assertIn('Checksum mismatch', result.stderr)

    def test_manifest_cli_fails_without_partial_output(self):
        for setup in ('', 'cp "$SCRIPT_DIR/runtime-models.tsv" "$TEST_DIR/bad"; echo missing >> "$TEST_DIR/bad"'):
            result = self.run_script(setup + """
python3 -B "$SCRIPT_DIR/aji_tools/assets.py" "$TEST_DIR/bad"
""", 2)
            self.assertFalse(result.stdout)
            self.assertIn('bad', result.stderr)


if __name__ == '__main__':
    unittest.main()
