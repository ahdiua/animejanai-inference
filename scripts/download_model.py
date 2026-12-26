#!/usr/bin/env python3
"""Download and validate an ONNX model before replacing its destination.

The receipt detects local corruption and URL changes; it is not an upstream
signature. Use --sha256 when a trusted publisher digest is available.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request

from aji_tools.assets import digest


# The model CDN rejects urllib's default Python-urllib User-Agent (HTTP 403).
DOWNLOAD_HEADERS = {"User-Agent": "Mozilla/5.0"}


class HTTPSRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        require_https(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def require_https(url):
    if urllib.parse.urlsplit(url).scheme != "https":
        raise ValueError("model URLs and redirects must use HTTPS")


def validate_onnx(path):
    import onnx

    # Only one file is installed, for both local imports and downloads.
    def check_embedded(message):
        if message.DESCRIPTOR.full_name == "onnx.TensorProto":
            if message.external_data or message.data_location == onnx.TensorProto.EXTERNAL:
                raise ValueError("ONNX must embed all tensor data")
        for field, value in message.ListFields():
            if field.message_type is not None:
                if field.is_repeated:
                    for child in value:
                        check_embedded(child)
                else:
                    check_embedded(value)

    try:
        model = onnx.load(str(path), load_external_data=False)
        check_embedded(model)
        onnx.checker.check_model(model)
    except Exception as error:
        raise ValueError(f"invalid ONNX: {error}") from error


def import_local(source, destination):
    """Validate the exact bytes to install, then publish without overwriting."""
    destination = Path(destination)
    with tempfile.TemporaryDirectory(prefix=".aji-import-", dir=destination.parent) as directory:
        staged = Path(directory) / "model.onnx"
        shutil.copyfile(source, staged)
        validate_onnx(staged)
        os.link(staged, destination)


def fetch_model(source, temporary, opener, aria2):
    if aria2:
        print(f"Downloading with aria2: {source}", flush=True)
        try:
            subprocess.run([
                aria2, "--no-conf=true", "--no-netrc=true",
                "--check-certificate=true", "--follow-metalink=false",
                "--follow-torrent=false",
                "--max-connection-per-server=4", "--split=4", "--min-split-size=1M",
                "--max-tries=3", "--retry-wait=2", "--connect-timeout=15", "--timeout=30",
                "--file-allocation=none", "--auto-file-renaming=false",
                "--allow-overwrite=true", "--remove-control-file=true",
                "--summary-interval=0", "--console-log-level=warn",
                f"--user-agent={DOWNLOAD_HEADERS['User-Agent']}",
                f"--dir={temporary.parent}", f"--out={temporary.name}", "--", source,
            ], check=True)
            if not temporary.is_file() or temporary.stat().st_size == 0:
                raise ValueError("empty model download")
            return
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            print(f"aria2 failed, retrying with Python: {error}", file=sys.stderr)

    request = urllib.request.Request(source, headers=DOWNLOAD_HEADERS)
    with opener.open(request, timeout=30) as response, temporary.open("wb") as output:
        require_https(response.url)
        size = 0
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
            size += len(chunk)
        length = response.headers.get("Content-Length")
        if size == 0 or (length is not None and size != int(length)):
            raise ValueError("empty or incomplete model download")


def download(url, destination, mirror="", expected="", *, new=False):
    require_https(url)
    if mirror:
        require_https(mirror)
    destination = Path(destination)
    if new and (destination.exists() or destination.is_symlink()):
        raise FileExistsError(destination)
    receipt = destination.with_name(destination.name + ".download.json")
    try:
        saved = json.loads(receipt.read_text())
        if (isinstance(saved, dict) and destination.is_file()
                and saved.get("url") == url
                and saved.get("sha256") == digest(destination)
                and (not expected or saved["sha256"] == expected)):
            print(f"Verified existing model: {destination}")
            return
    except (OSError, ValueError):
        pass

    destination.parent.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(HTTPSRedirect())
    aria2 = shutil.which("aria2c")
    # A private directory on the destination filesystem enables atomic replace.
    with tempfile.TemporaryDirectory(prefix=".aji-download-", dir=destination.parent) as directory:
        temporary = Path(directory) / "model.onnx"
        last_error = None
        for source in (url, mirror):
            if not source:
                continue
            try:
                fetch_model(source, temporary, opener, aria2)
                actual = digest(temporary)
                if expected and actual != expected:
                    raise ValueError("model SHA256 mismatch")
                validate_onnx(temporary)
                metadata = Path(directory) / "receipt.json"
                metadata.write_text(json.dumps({"url": url, "sha256": actual}) + "\n")
                if new:
                    os.link(temporary, destination)
                else:
                    os.replace(temporary, destination)
                os.replace(metadata, receipt)
                print(f"Downloaded and checked: {destination}")
                return
            except (OSError, ValueError, urllib.error.URLError) as error:
                last_error = error
                print(f"Model download failed ({source}): {error}", file=sys.stderr)
                if isinstance(error, urllib.error.HTTPError):
                    error.close()
        raise RuntimeError(f"model download failed: {last_error}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--local", action="store_true", help="import a local single-file model")
    parser.add_argument("--new", action="store_true", help="refuse to overwrite a custom model")
    parser.add_argument("--mirror", default="")
    parser.add_argument("--sha256", default="")
    args = parser.parse_args()
    if args.sha256 and (len(args.sha256) != 64 or any(c not in "0123456789abcdef" for c in args.sha256)):
        parser.error("--sha256 must contain 64 lowercase hexadecimal digits")
    if args.local:
        if args.mirror or args.sha256:
            parser.error("--local does not take download options")
        import_local(args.source, args.destination)
    else:
        download(args.source, args.destination, args.mirror, args.sha256, new=args.new)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError, ImportError) as error:
        sys.exit(str(error))
