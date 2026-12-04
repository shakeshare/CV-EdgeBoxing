"""Download and unpack the official QMUL-OpenLogo closed-set detection dataset."""

import argparse
from contextlib import contextmanager
import hashlib
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory


# https://hangsu0730.github.io/qmul-openlogo/
ARCHIVES = (
    ('openlogo.tar', 'openlogo', '1p1BWofDJOKXqCtO0JPT5VyuIPOsuxOuj', 4_714_932_224,
     '878d7512eaf5ab6fc97a9cb4bccd9023f8f61fd4ad9f9a49762ee9aa573323c0'),
    ('supervised_imageset.tar', 'supervised_imageset', '1KBiq8Xi6jBkGKwfP10mO54BgjYlpij_n', 756_736,
     '822f3635c9257d36767cafad4e64903e3e3c7effe49342ed4f56639e439519b0'),
)
SPLIT_COUNTS = {'train': 15_975, 'val': 2_777, 'test': 8_331}
DEFAULT_OUTPUT = Path(__file__).resolve().parent


@contextmanager
def destination_lock(output):
    lock_path = output / '.qmul-download.lock'
    try:
        lock = lock_path.open('x')
    except FileExistsError:
        raise RuntimeError(
            f'Download already locked: {lock_path}. If no downloader is running, remove this file and retry.'
        ) from None
    try:
        lock.close()
        yield
    finally:
        lock_path.unlink(missing_ok=True)


def verify_archive(path, expected_size, expected_sha256):
    if path.stat().st_size != expected_size:
        raise RuntimeError(f'Unexpected size: {path}. Move this file aside before retrying.')
    sha256 = hashlib.sha256()
    with path.open('rb') as source:
        while chunk := source.read(8 * 1024 * 1024):
            sha256.update(chunk)
    if sha256.hexdigest() != expected_sha256:
        raise RuntimeError(f'SHA-256 mismatch: {path}. Move this file aside before retrying.')


def download_archive(output, filename, file_id, expected_size, expected_sha256):
    archive = output / filename
    if archive.is_file():
        verify_archive(archive, expected_size, expected_sha256)
        print(f'Verified existing {filename}', flush=True)
        return archive

    partial = archive.with_suffix('.tar.part')
    for attempt in range(1, 5):
        size = partial.stat().st_size if partial.exists() else 0
        if size >= expected_size:
            break

        curl = shutil.which('curl.exe') or shutil.which('curl')
        if not curl:
            raise RuntimeError('Install curl and make sure it is available on PATH.')
        address = f'https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t'
        print(f'Downloading {filename} ({size:,}/{expected_size:,} bytes, attempt {attempt}/4)', flush=True)
        result = subprocess.run([
            curl, '-q', '--fail', '--location', '--show-error', '--progress-bar',
            '--connect-timeout', '20', '--speed-limit', '1024', '--speed-time', '120',
            '--continue-at', '-', '--output', str(partial), address,
        ])
        if result.returncode == 0:
            break
        if result.returncode in {33, 36}:
            raise RuntimeError(f'The server rejected resuming {partial}. Move it aside to start over.')
    else:
        if not partial.exists() or partial.stat().st_size != expected_size:
            raise RuntimeError(f'Download interrupted for {filename}. Run the same command to resume.')

    if not partial.exists() or partial.stat().st_size < expected_size:
        raise RuntimeError(f'Download incomplete for {filename}. Run the same command to resume.')
    verify_archive(partial, expected_size, expected_sha256)
    partial.replace(archive)
    print(f'Verified {filename}', flush=True)
    return archive


def extract_archive(archive, output, folder):
    destination = output / folder
    if destination.is_dir():
        print(f'Using existing {destination}', flush=True)
        return

    if not hasattr(tarfile, 'data_filter'):
        raise RuntimeError('Update Python to a release with tar extraction filters, such as Python 3.12 or newer.')

    def filter_member(member, path):
        parts = PurePosixPath(member.name).parts
        if not parts or parts[0] != folder or '..' in parts or not (member.isfile() or member.isdir()):
            raise ValueError(f'Unexpected archive entry: {member.name}')
        return tarfile.data_filter(member, path)

    print(f'Extracting {archive.name}', flush=True)
    with TemporaryDirectory(prefix='.qmul-extract-', dir=output) as staging:
        with tarfile.open(archive, 'r:') as tar:
            tar.extractall(staging, filter=filter_member)
        (Path(staging) / folder).rename(destination)


def verify_splits(output):
    image_dir = output / 'openlogo' / 'JPEGImages'
    label_dir = output / 'openlogo' / 'Annotations'
    split_dir = output / 'supervised_imageset'
    images = {path.name for path in image_dir.iterdir()}
    annotations = {path.name for path in label_dir.iterdir()}
    seen = set()
    for split, expected_count in SPLIT_COUNTS.items():
        ids = (split_dir / f'{split}.txt').read_text(encoding='utf-8').split()
        unique_ids = set(ids)
        if len(ids) != expected_count or len(unique_ids) != expected_count or seen & unique_ids:
            raise RuntimeError(f'Unexpected contents in {split_dir / (split + ".txt")}')
        seen.update(unique_ids)
        missing = [image_id for image_id in ids
                   if f'{image_id}.jpg' not in images or f'{image_id}.xml' not in annotations]
        if missing:
            raise RuntimeError(f'{split} has {len(missing):,} missing image/annotation pairs, e.g. {missing[0]}')
        print(f'{split}: {len(ids):,} image/annotation pairs', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '-o', '--output', type=Path, default=DEFAULT_OUTPUT,
        help='destination directory (defaults to this QMUL-OpenLogo directory)',
    )
    parser.add_argument('--download-only', action='store_true', help='keep verified archives without extracting')
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    try:
        output.mkdir(parents=True, exist_ok=True)
        with destination_lock(output):
            for filename, folder, file_id, size, checksum in ARCHIVES:
                archive = download_archive(output, filename, file_id, size, checksum)
                if not args.download_only:
                    extract_archive(archive, output, folder)
            if not args.download_only:
                verify_splits(output)
        print(f'Ready at {output}', flush=True)
    except KeyboardInterrupt:
        print('\nInterrupted. Run the same command to resume.', file=sys.stderr)
        return 130
    except (OSError, RuntimeError, ValueError, tarfile.TarError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
