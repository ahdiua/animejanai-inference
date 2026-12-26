"""Offline checks for the destructive prerelease retention policy."""

import contextlib
import importlib.util
import io
import os
import subprocess
import tempfile
from pathlib import Path
import unittest
from urllib.error import HTTPError

spec = importlib.util.spec_from_file_location(
    "prune_prereleases", Path(__file__).resolve().parents[1] / "scripts/prune-prereleases.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def release(number, prerelease=True, draft=False):
    tag = f"runtime-r{number}.1-abcdef0"
    return dict(id=number, tag_name=tag, name=f"Ubuntu 24.04 runtime {tag}", prerelease=prerelease,
                draft=draft, published_at=f"2026-09-{number:02d}T00:00:00Z")


class FakeAPI:
    def __init__(self, releases, changed=None, missing_tag=False):
        self.releases = releases
        self.changed = changed
        self.missing_tag = missing_tag
        self.deleted = []

    def __call__(self, method, path):
        if method == "DELETE":
            self.deleted.append(path)
            if self.missing_tag and "/git/refs/" in path:
                raise HTTPError(path, 404, "Not Found", None, None)
            return
        if "?per_page=" in path:
            page = int(path.rsplit("=", 1)[1])
            return self.releases[(page - 1) * 100:page * 100]
        number = int(path.rsplit("/", 1)[1])
        return self.changed or next(r for r in self.releases if r["id"] == number)


class PruneTests(unittest.TestCase):
    def prune(self, api, apply=True):
        with contextlib.redirect_stdout(io.StringIO()):
            module.prune(api, "owner/repo", apply)

    def test_preserves_latest_stable_and_draft(self):
        api = FakeAPI([release(3, False), release(1), release(4, draft=True), release(2)])
        self.prune(api)
        self.assertEqual(api.deleted, ["/repos/owner/repo/releases/1",
                                       "/repos/owner/repo/git/refs/tags/runtime-r1.1-abcdef0"])

    def test_ignores_other_components_and_manually_named_prereleases(self):
        api = FakeAPI([release(2), release(1), dict(release(3), name="Other plugin"),
                       dict(release(4), tag_name="custom", name="Ubuntu 24.04 runtime custom"),
                       dict(release(5), tag_name="v1.0", name="Ubuntu 24.04 runtime v1.0")])
        self.prune(api)
        self.assertEqual(api.deleted, ["/repos/owner/repo/releases/1",
                                       "/repos/owner/repo/git/refs/tags/runtime-r1.1-abcdef0"])

    def test_renamed_release_is_preserved(self):
        api = FakeAPI([release(1), release(2)], changed=dict(release(1), name="Archived by hand"))
        with self.assertRaises(RuntimeError):
            self.prune(api)
        self.assertEqual(api.deleted, [])

    def test_preview_does_not_delete(self):
        api = FakeAPI([release(1), release(2)])
        self.prune(api, apply=False)
        self.assertEqual(api.deleted, [])

    def test_promoted_release_is_not_deleted(self):
        api = FakeAPI([release(1), release(2)], changed=release(1, False))
        with self.assertRaises(RuntimeError):
            self.prune(api)
        self.assertEqual(api.deleted, [])

    def test_pagination_finds_latest_after_first_page(self):
        api = FakeAPI([dict(release(1, False), id=100 + i, tag_name=f"stable-{i}")
                       for i in range(100)]
                      + [release(2), release(1)])
        self.prune(api)
        self.assertEqual(len(api.deleted), 2)
        self.assertTrue(api.deleted[0].endswith("/1"))

    def test_no_old_prereleases(self):
        for releases in ([], [release(1, False)], [release(1)]):
            api = FakeAPI(releases)
            self.prune(api)
            self.assertEqual(api.deleted, [])

    def test_already_missing_tag(self):
        api = FakeAPI([release(1), release(2)], missing_tag=True)
        self.prune(api)
        self.assertEqual(len(api.deleted), 2)

    def test_shared_tag_is_preserved(self):
        api = FakeAPI([release(1), release(2), dict(release(3, False), tag_name=release(1)["tag_name"])])
        with self.assertRaises(RuntimeError):
            self.prune(api)
        self.assertEqual(api.deleted, [])


class ReleaseTagTests(unittest.TestCase):
    def resolve(self, requested='', event='workflow_dispatch', expected=0, fail=False):
        script = Path(__file__).resolve().parents[1] / 'scripts/runtime-release-tag.sh'
        with tempfile.TemporaryDirectory() as directory:
            fake = Path(directory) / 'gh'
            fake.write_text("""#!/bin/bash
[[ $1 == api && $2 == --paginate ]] || exit 1
[[ $FAIL_API == no ]] || exit 9
case "$3" in
    repos/test/repo/releases*) echo v1.0 ;;
    repos/test/repo/tags*) echo v2.0 ;;
    *) exit 1 ;;
esac
""")
            fake.chmod(0o755)
            result = subprocess.run(['bash', script], capture_output=True, text=True,
                                    env={'PATH': directory + ':' + os.environ['PATH'],
                                         'GITHUB_REPOSITORY': 'test/repo',
                                         'GITHUB_EVENT_NAME': event,
                                         'GITHUB_REF_TYPE': 'tag', 'GITHUB_REF_NAME': 'v2.0',
                                         'GITHUB_RUN_NUMBER': '29', 'GITHUB_RUN_ATTEMPT': '1',
                                         'GITHUB_SHA': 'abcdef01234', 'REQUESTED_TAG': requested,
                                         'FAIL_API': 'yes' if fail else 'no'})
        self.assertEqual(result.returncode, expected, result.stderr)
        return result.stdout.strip()

    def test_existing_release_or_tag_is_never_reused_by_dispatch(self):
        for tag in ('v1.0', 'v2.0'):
            self.assertEqual(self.resolve(tag, expected=1), '')

    def test_manual_run_from_tag_remains_a_prerelease(self):
        self.assertEqual(self.resolve(), 'runtime-r29.1-abcdef0')
        self.assertEqual(self.resolve('trial/name'), 'trial/name')
        self.assertEqual(self.resolve(event='push'), 'v2.0')

    def test_invalid_tag_or_api_error_aborts(self):
        for tag in ('x\nprerelease=false', 'a..b', '--help', 'runtime-r29.1-abcdef0'):
            self.assertEqual(self.resolve(tag, expected=1), '')
        self.assertEqual(self.resolve('test', expected=9, fail=True), '')


if __name__ == "__main__":
    unittest.main()
