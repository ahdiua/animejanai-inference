# Ubuntu 24.04 runtime packaging

From Ubuntu 24.04, run the packager directly:

```bash
./scripts/package-ubuntu24-runtime.sh --install-deps --gpu-arch 89
```

From Arch, WSL, or another Linux distribution, use the local wrapper. It runs
the same packager in an Ubuntu 24.04 Docker/Podman container:

```bash
./scripts/package-ubuntu24-runtime-local.sh --gpu-arch 89
```

The process installs build-only packages, compiles a single-SM release,
downloads a BtbN FFmpeg shared build, stages the minimal full TensorRT runtime,
and creates `dist/*.tar.zst` plus its SHA-256 file. A GPU and GPU passthrough
are not required for packaging. In container mode, custom output/model paths
should remain inside the repository mount.

Both release architectures use [runtime-versions.sh](../../scripts/runtime-versions.sh).
The installer requests exact CUDA compiler and runtime package versions and
the CUDA 13 build of TensorRT. APT checks its signed package metadata. The
installer also checks the NVIDIA keyring and FFmpeg archive SHA-256 before
use. Without `--install-deps`, the same Ubuntu packages must already be present.
Each archive records the installed versions in `BUILD-DEPENDENCIES.txt`.
For sm89 and sm120, both CUDA architecture settings target the selected SM.
The packager checks the ELF targets and the conversion and convolution kernel
symbols with `cuobjdump`.

The interactive wizard needs Python 3.10+ on the host and uses the bundled
`build/aji_profile`. No Python packages are required to run it.

By default, models already present below `onnx/` are reused. Missing models are
downloaded. Override the source directory with `--models-dir`.

Archive downloads retry up to five times with 5/10/20/40-second backoff.
GitHub release retries add a fresh query parameter to avoid reusing cached
gateway errors or expired redirects. Logs identify the failing URL, and only
successful, nonempty downloads replace the destination file.

Supported `--gpu-arch` values:

| Value | Typical generation |
|---:|---|
| 75 | Turing / RTX 20 |
| 80 | Ampere data center |
| 86 | Ampere / RTX 30 |
| 89 | Ada / RTX 40 (default) |
| 90 | Hopper |
| 100 | Blackwell data center |
| 120 | Blackwell / RTX 50 |

Only the selected TensorRT builder resource is included. Build one archive per
target architecture rather than putting every multi-hundred-MB builder resource
in a universal archive.

The `Package Ubuntu 24.04 runtime` workflow runs the fork tests first.
It builds the two archives in parallel, verifies their checksums and compares
their dependency records before creating a release. A `v*` tag push publishes a
stable release. A manual run always creates a prerelease, even when launched
from a tag. Manual tags must be new. Leaving the field blank generates
`runtime-r<run>.<attempt>-<short-sha>`. Branch pushes and pull requests do not schedule
Actions in this fork. Run `Fork Linux CI`, `CI` or `Prune old prereleases` manually
from the Actions tab when needed.

Cleanup keeps the newest automatically named runtime prerelease. It only
removes older published prereleases with both the generated tag format and the
matching Ubuntu runtime title. Custom tags, drafts, stable releases and other
components are excluded. Both cleanup paths run the offline retention tests
before `--apply`. Publishing and cleanup share a concurrency group.

Preview deletions locally with
`GITHUB_REPOSITORY=ahdiua/animejanai-inference python3 scripts/prune-prereleases.py`.
The destructive mode requires `--apply` and `GH_TOKEN` with repository write access.

Models come from `scripts/runtime-models.tsv`, the manifest `deploy.sh
--models` also installs from, and each staged file is checked against its
pinned SHA-256. A model already in `--models-dir` (default `./onnx`, same
relative paths) is used instead of downloading it. RIFE v4.25/v4.26 are
extracted from the upstream archive pinned in the [manifest](../../scripts/runtime-models.tsv).
APISR 2x RRDB GAN (Slot 2005) is taken from `--models-dir`, then the
repository `models/` directory, or else prepared by `tools/prepare_apisr.py`
in an isolated Python environment. Real-ESRGAN x4plus Anime 6B (Slot 2006) is
the deepghs ONNX export; its license and the other model sources are listed
in `runtime/THIRD_PARTY_NOTICES.txt`.

Every packaged model runs on libaji's native CUDA kernels, so none needs an
engine. A model that falls back to TensorRT gets an engine built with the
bundled `trtexec` on first use at each resolution and cached in `onnx/`.
